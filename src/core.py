# -*- coding: utf-8 -*-
"""核心构件：数据 → 规则 → 分箱 → 评分卡 / LightGBM。

所有下游分析（账龄、额度、压力测试、监控…）都通过 build() 拿同一套对象，
保证口径一致，也避免重复训练。
"""
import numpy as np
import pandas as pd

import config as C
import data as D
import metrics as M
import rules as R
from binning import Binner
from model import Scorecard, fit_lgbm, fit_lr, predict_lgbm, scorecard_table

_CACHE = {}


def build(force=False):
    if _CACHE and not force:
        return _CACHE

    raw = D.load_raw()                      # 原始（含未成熟样本，账龄分析要用）
    df, meta = D.clean(raw)
    tr, va, te = D.split(df)

    # --- 规则层
    hits = {k: R.apply_rules(d) for k, d in (("tr", tr), ("va", va), ("te", te))}
    rule_summary, rule_per = R.evaluate_rules(te, hits["te"])

    # --- 分箱 + 评分卡
    num_cols = [c for c in D.NUM_COLS if c in tr.columns]
    cat_cols = [c for c in D.CAT_COLS if c in tr.columns]
    bn = Binner(num_cols, cat_cols, max_bins=5, min_share=0.05,
                min_iv=0.02, max_iv=0.6).fit(tr, tr["bad"])
    Xtr, Xva, Xte = bn.transform(tr), bn.transform(va), bn.transform(te)
    lr = fit_lr(Xtr, tr["bad"].values)
    sc_tbl, sc = scorecard_table(bn, lr)
    pd_lr = {k: lr.predict_proba(X)[:, 1]
             for k, X in (("tr", Xtr), ("va", Xva), ("te", Xte))}

    def lr_score(X):
        logit = lr.intercept_[0] + X.values @ lr.coef_[0]
        return sc.score(logit)

    s = {"tr": lr_score(Xtr), "va": lr_score(Xva), "te": lr_score(Xte)}

    # --- LightGBM（验证集早停）
    lgbm, cats = fit_lgbm(tr, tr["bad"].values, num_cols, cat_cols,
                          valid=(va, va["bad"].values))
    p = {k: predict_lgbm(lgbm, d, num_cols, cat_cols, cats)
         for k, d in (("tr", tr), ("va", va), ("te", te))}

    # --- 统一加上打分与期限列
    for k, d in (("tr", tr), ("va", va), ("te", te)):
        d["score"] = s[k]
        d["p_lgbm"] = p[k]
        d["pd_lr"] = pd_lr[k]
        d["term_m"] = d["term"].str.extract(r"(\d+)").astype(float).fillna(36)
        d["grade_letter"] = pd.cut(d["pd_lr"],
                                   bins=[0] + [b for _, b in C.GRADE_BANDS[:-1]] + [1.0],
                                   labels=[n for n, _ in C.GRADE_BANDS])

    _CACHE.update(dict(
        raw=raw, meta=meta, df=df, tr=tr, va=va, te=te,
        num_cols=num_cols, cat_cols=cat_cols, hits=hits,
        rule_summary=rule_summary, rule_per=rule_per,
        bn=bn, lr=lr, sc=sc, sc_tbl=sc_tbl, iv_df=bn.iv_summary(),
        lgbm=lgbm, cats=cats, Xtr=Xtr, Xva=Xva, Xte=Xte,
        s=s, p=p, pd_lr=pd_lr,
    ))
    return _CACHE


# ---------------------------------------------------------------- 经济性口径
def _paths(P, rate, n, k_frac):
    """一次性算出每笔贷款的月度余额、利息路径（等额本息）。

    返回 (interest[N, M], bal[N, M])，bal[:, m] 为第 m 月末剩余本金。
    """
    P = np.asarray(P, dtype=float)
    i = np.clip(np.asarray(rate, dtype=float) / 1200.0, 1e-6, None)
    n = np.asarray(n, dtype=float).astype(int)
    M = int(n.max())

    pmt = P * i / (1 - (1 + i) ** (-n))
    # 余额递推：bal_m = bal_{m-1}(1+i) - pmt
    steps = np.arange(1, M + 1)[None, :]
    grow = (1 + i)[:, None] ** steps
    bal = P[:, None] * grow - pmt[:, None] * (grow - 1) / i[:, None]
    bal = np.clip(bal, 0, None)
    bal = np.where(steps > n[:, None], 0.0, bal)          # 到期后清零
    prev = np.concatenate([P[:, None], bal[:, :-1]], axis=1)
    interest = np.where(steps <= n[:, None], prev * i[:, None], 0.0)
    return interest, bal, n


def econ(d, k_frac=None, prepay=None, lgd=None):
    """组合经济性：预期利息 − 资金成本 − 违约损失。

    - 等额本息真实摊还（不是本金×利率×期限）
    - 好客户按生存曲线计入提前还款（提前还款会让利息收入大幅缩水）
    - 坏客户按 k_frac 时点违约，损失基于该时点剩余本金（EAD），而不是原始本金
    """
    k_frac = C.DEFAULT_DEFAULT_MONTH_FRAC if k_frac is None else k_frac
    prepay = C.PREPAY_ANNUAL if prepay is None else prepay
    lgd = C.LGD if lgd is None else lgd

    d = d.copy()
    if "term_m" not in d:
        d["term_m"] = d["term"].str.extract(r"(\d+)").astype(float).fillna(36)
    if len(d) == 0:
        return dict(笔数=0, 坏账率=np.nan, 放款金额万元=0.0, 总净收益万元=0.0,
                    每笔净收益元=0.0, 放款收益率=np.nan, 户均额度元=0.0)

    P = d["loan_amnt"].values.astype(float)
    rate = pd.to_numeric(d["int_rate"], errors="coerce").fillna(12.0).values
    n = d["term_m"].values.astype(float)
    bad = d["bad"].values.astype(bool)

    interest, bal, nm = _paths(P, rate, n, k_frac)
    M = interest.shape[1]
    steps = np.arange(1, M + 1)[None, :]

    lam = 1 - (1 - prepay) ** (1 / 12)                     # 月度提前还款概率
    surv = (1 - lam) ** np.arange(0, M)[None, :]           # 期初存活概率

    idx = np.arange(len(d))[:, None]
    alive_good = steps <= nm[:, None]
    k = np.maximum(1, np.round(nm * k_frac)).astype(int)
    alive_bad = steps <= k[:, None]

    # 预期利息：好客户全周期（含提前还款衰减），坏客户只到违约时点
    exp_int = np.where(bad[:, None],
                       interest * surv * alive_bad,
                       interest * surv * alive_good).sum(1)

    # 资金成本：按未偿余额×存活概率逐月计提
    prev_bal = np.concatenate([P[:, None], bal[:, :-1]], axis=1)
    hold = np.where(bad[:, None], alive_bad, alive_good)
    exp_fund = (prev_bal * surv * hold).sum(1) * C.FUNDING_RATE / 12

    # 违约损失：违约时点余额 × 存活到该时点的概率 × LGD
    ead = np.take_along_axis(bal, (k - 1)[:, None], axis=1).ravel()
    surv_k = (1 - lam) ** (k - 1)
    exp_loss = np.where(bad, lgd * ead * surv_k, 0.0)

    profit = exp_int - exp_fund - exp_loss
    total_p = float(profit.sum())
    total_amt = float(P.sum())
    return dict(
        笔数=int(len(d)),
        坏账率=round(float(d["bad"].mean()), 4),
        放款金额万元=round(total_amt / 1e4, 1),
        总净收益万元=round(total_p / 1e4, 1),
        每笔净收益元=round(total_p / len(d)),
        放款收益率=round(total_p / total_amt, 4),
        户均额度元=round(float(P.mean())),
    )


def sweep(d, min_pass_rate=0.60, total=None):
    """在给定人群内扫 Cut-off，返回曲线与"每笔净收益最优"的点。"""
    n_total = total if total is not None else len(d)
    cuts = np.percentile(d["score"], np.arange(1, 70, 1))
    rows = []
    for c in np.unique(np.round(cuts, 1)):
        m = d["score"] >= c
        if m.sum() < 100:
            continue
        e = econ(d[m])
        e.update(cutoff=float(c), 通过率=round(float(m.sum()) / n_total, 4))
        rows.append(e)
    cur = pd.DataFrame(rows).sort_values("cutoff")
    if cur.empty:
        return cur, None
    ok = cur[cur["通过率"] >= min_pass_rate]
    best = ok.loc[ok["每笔净收益元"].idxmax()] if len(ok) else cur.iloc[-1]
    return cur, best


def gini(auc):
    return 2 * auc - 1


def expected_econ(d, pd_scale=1.0, lgd=None, funding=None, prepay=None):
    """事前（ex-ante）期望收益：用模型 PD 而不是事后标签。

    用来回答"如果模型是对的，这单值不值"，和 econ() 的事后实际收益形成对照。
    """
    lgd = C.LGD if lgd is None else lgd
    funding_ = C.FUNDING_RATE if funding is None else funding
    prepay = C.PREPAY_ANNUAL if prepay is None else prepay

    d = d.copy()
    if "term_m" not in d:
        d["term_m"] = d["term"].str.extract(r"(\d+)").astype(float).fillna(36)
    p = np.clip(pd.to_numeric(d["pd_lr"], errors="coerce").fillna(0.15) * pd_scale, 0, 0.999)

    good = econ(d.assign(bad=0), lgd=lgd, prepay=prepay)["每笔净收益元"]
    bad = econ(d.assign(bad=1), lgd=lgd, prepay=prepay)["每笔净收益元"]

    # 逐笔期望
    P = d["loan_amnt"].values.astype(float)
    rate = pd.to_numeric(d["int_rate"], errors="coerce").fillna(12.0).values
    n = d["term_m"].values.astype(float)

    interest, bal, nm = _paths(P, rate, n, C.DEFAULT_DEFAULT_MONTH_FRAC)
    M = interest.shape[1]
    steps = np.arange(1, M + 1)[None, :]
    lam = 1 - (1 - prepay) ** (1 / 12)
    surv = (1 - lam) ** np.arange(0, M)[None, :]
    k = np.maximum(1, np.round(nm * C.DEFAULT_DEFAULT_MONTH_FRAC)).astype(int)

    int_good = (interest * surv * (steps <= nm[:, None])).sum(1)
    int_bad = (interest * surv * (steps <= k[:, None])).sum(1)
    prev_bal = np.concatenate([P[:, None], bal[:, :-1]], axis=1)
    fund_good = (prev_bal * surv * (steps <= nm[:, None])).sum(1) * funding_ / 12
    fund_bad = (prev_bal * surv * (steps <= k[:, None])).sum(1) * funding_ / 12
    ead = np.take_along_axis(bal, (k - 1)[:, None], axis=1).ravel()
    loss = lgd * ead * (1 - lam) ** (k - 1)

    exp = (1 - p) * (int_good - fund_good) + p * (int_bad - fund_bad - loss)
    return dict(
        笔数=int(len(d)),
        平均PD=round(float(p.mean()), 4),
        期望每笔净收益元=round(float(exp.mean())),
        期望收益率=round(float(exp.sum() / P.sum()), 4),
        期望总收益万元=round(float(exp.sum()) / 1e4, 1),
    )
