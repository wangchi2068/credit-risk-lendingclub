# -*- coding: utf-8 -*-
"""策略层：授信额度、风险定价、Swap-set 置换分析。

准入解决"放不放"，额度与定价解决"放多少、按什么价放"——三件事才构成完整策略闭环。
所有收益都基于等额本息摊还的真实现金流（core._cashflows），不是简单的"本金 × 利率 × 期限"。
"""
import numpy as np
import pandas as pd

import config as C
import core


# ------------------------------------------------------------------ 1. 授信额度
def assign_limit(d):
    """风险分层授信：额度 = 收入基数 × 分数系数，上下限钳制。"""
    base = np.minimum(d["annual_inc"] * 0.30, C.LIMIT_MAX * 0.80)
    s = d["score"]
    lo, hi = s.quantile(0.05), s.quantile(0.95)
    k = 0.6 + 0.6 * ((s - lo) / (hi - lo)).clip(0, 1)
    lim = (base * k).clip(C.LIMIT_MIN, C.LIMIT_MAX)
    return pd.Series(np.round(lim / 100) * 100, index=d.index)


def run_limit(d, keep=("score", "bad", "term_m")):
    d = d.copy()
    d["limit"] = assign_limit(d)
    d["draw"] = np.minimum(d["loan_amnt"], d["limit"])
    cap_hit = float((d["loan_amnt"] > d["limit"]).mean())

    rows = []
    for name, col in [("现状：按申请额全额放款", "loan_amnt"), ("授信上限控制", "draw")]:
        x = d.copy()
        x["loan_amnt"] = x[col]
        e = core.econ(x)
        rows.append(dict(方案=name, 放款笔数=e["笔数"], 放款金额万元=e["放款金额万元"],
                         户均额度元=e["户均额度元"], 坏账率=e["坏账率"],
                         总净收益万元=e["总净收益万元"], 每笔净收益元=e["每笔净收益元"],
                         放款收益率=e["放款收益率"]))
    tbl = pd.DataFrame(rows)
    tbl["风险敞口变化"] = (tbl["放款金额万元"] / tbl["放款金额万元"].iloc[0] - 1).round(4)

    d["score_band"] = pd.qcut(d["score"], 5, labels=["E(最低)", "D", "C", "B", "A(最高)"])
    d["cap_hit"] = (d["loan_amnt"] > d["limit"]).astype(float)
    band = d.groupby("score_band", observed=True).agg(
        人数=("score", "size"),
        平均申请额=("loan_amnt", "mean"),
        平均授信额=("limit", "mean"),
        触顶比例=("cap_hit", "mean"),
        平均放款额=("draw", "mean"),
        坏账率=("bad", "mean"),
    ).reset_index()
    for c in ["平均申请额", "平均授信额", "平均放款额"]:
        band[c] = band[c].round(0).astype(int)
    band["触顶比例"] = band["触顶比例"].round(4)
    band["坏账率"] = band["坏账率"].round(4)
    band["每笔净收益元"] = [
        core.econ(d[d["score_band"] == b])["每笔净收益元"] for b in band["score_band"]
    ]
    return tbl, band, cap_hit


# ------------------------------------------------------------------ 2. 风险定价
_RATE_GRID = np.arange(1.0, 61.0, 0.5)


def breakeven_rate(prob, term_m, lgd=None, prepay=None):
    """给定 PD 与期限，求使预期利润为 0 的年化利率（用同一套现金流模型求解）。"""
    P = 10000.0
    base = dict(loan_amnt=[P] * len(_RATE_GRID), int_rate=list(_RATE_GRID),
                term=[f"{int(term_m)} months"] * len(_RATE_GRID),
                term_m=[float(term_m)] * len(_RATE_GRID), bad=[1] * len(_RATE_GRID))
    d = pd.DataFrame(base)
    d["bad"] = 1
    prof_bad = []
    for r in _RATE_GRID:
        x = d[d["int_rate"] == r]
        prof_bad.append(core.econ(x.assign(bad=1), lgd=lgd, prepay=prepay)["每笔净收益元"])

    d2 = d.copy()
    prof_good = []
    for r in _RATE_GRID:
        x = d2[d2["int_rate"] == r]
        prof_good.append(core.econ(x.assign(bad=0), lgd=lgd, prepay=prepay)["每笔净收益元"])

    prof = (1 - prob) * np.array(prof_good) + prob * np.array(prof_bad)
    ok = np.where(prof >= 0)[0]
    return float(_RATE_GRID[ok[0]]) if len(ok) else np.nan


def run_pricing(d):
    """评级 → 盈亏平衡利率 → 实际利率 → 净息差。"""
    d = d.copy()
    rows = []
    for g, x in d.groupby("grade_letter", observed=True):
        be = breakeven_rate(float(x["pd_lr"].mean()), float(x["term_m"].mean()))
        rows.append(dict(
            评级=g,
            人数=len(x),
            占比=round(len(x) / len(d), 4),
            预期PD=round(float(x["pd_lr"].mean()), 4),
            实际坏账率=round(float(x["bad"].mean()), 4),
            平均期限=round(float(x["term_m"].mean())),
            盈亏平衡利率=be,
            实际平均利率=round(float(x["int_rate"].mean()), 2),
        ))
    tbl = pd.DataFrame(rows)
    tbl["净息差"] = (tbl["实际平均利率"] - tbl["盈亏平衡利率"]).round(2)
    tbl["是否覆盖风险"] = np.where(tbl["净息差"] >= 0, "是", "否")
    tbl = tbl.sort_values("评级").reset_index(drop=True)

    mp = {str(k): float(v) for k, v in zip(tbl["评级"], tbl["盈亏平衡利率"])}
    d["breakeven_rate"] = d["grade_letter"].astype(str).map(mp).astype(float)
    d["margin"] = pd.to_numeric(d["int_rate"], errors="coerce") - d["breakeven_rate"]
    portfolio = dict(
        实际加权利率=round(float(np.average(d["int_rate"], weights=d["loan_amnt"])), 2),
        盈亏平衡加权利率=round(float(np.average(d["breakeven_rate"].fillna(0),
                                          weights=d["loan_amnt"])), 2),
        负息差笔数占比=round(float((d["margin"] < 0).mean()), 4),
        负息差金额占比=round(float(d.loc[d["margin"] < 0, "loan_amnt"].sum()
                              / d["loan_amnt"].sum()), 4),
    )
    return tbl, portfolio, d


# ------------------------------------------------------------------ 3. Swap-set
def run_swap(d, cutoff, rules_mask):
    """老策略=只看评分卡；新策略=规则 + 评分卡。量化规则挡掉了多少"模型认为的好人"。"""
    d = d.copy()
    old = d["score"] >= cutoff
    new = old & (~rules_mask)
    swap_out = old & (~new)

    def stat(m, label):
        if m.sum() == 0:
            return dict(类别=label, 笔数=0, 占比=0.0, 坏账数=0, 坏账率=np.nan,
                        占全量坏账比=np.nan)
        return dict(类别=label, 笔数=int(m.sum()), 占比=round(float(m.mean()), 4),
                    坏账数=int(d.loc[m, "bad"].sum()),
                    坏账率=round(float(d.loc[m, "bad"].mean()), 4),
                    占全量坏账比=round(float(d.loc[m, "bad"].sum() / d["bad"].sum()), 4))

    tbl = pd.DataFrame([
        stat(new, "保留（新老都放）"),
        stat(swap_out, "Swap-out（规则挡掉的模型好人）"),
        stat(~old, "评分卡直接拒绝"),
        stat(~new & old & ~swap_out, "（空）"),
    ]).query("笔数 > 0")

    so = d[swap_out]
    cost = dict(
        swap_out_笔数=int(len(so)),
        swap_out_占比=round(float(swap_out.mean()), 4),
        swap_out_坏账率=round(float(so["bad"].mean()), 4) if len(so) else None,
        swap_out_若放款净收益万元=round(float(core.econ(so)["总净收益万元"]), 1) if len(so) else 0.0,
        swap_out_占坏账比=round(float(so["bad"].sum() / d["bad"].sum()), 4) if len(so) else 0.0,
    )
    return tbl, cost


# ------------------------------------------------------------------ 4. 风险偏好菜单
def risk_menu(d, targets=(0.09, 0.11, 0.13, 0.15), min_pass=0.25):
    """不是给一个"最优阈值"，而是给管理层一张"目标坏账率 → 代价"的菜单。

    真实策略会上一句话永远是"坏账率要压到多少"，而不是"收益最大化"。
    """
    rows = []
    for t in targets:
        cuts = np.percentile(d["score"], np.arange(1, 80, 0.5))
        pick = None
        for c in np.unique(np.round(cuts, 2)):
            m = d["score"] >= c
            if m.mean() < min_pass:
                continue
            if float(d.loc[m, "bad"].mean()) <= t:
                pick = c
                break
        if pick is None:
            continue
        m = d["score"] >= pick
        e = core.econ(d[m])
        rows.append(dict(
            目标坏账率=t,
            分数线=round(float(pick), 1),
            通过率=round(float(m.mean()), 4),
            实际坏账率=e["坏账率"],
            放款金额万元=e["放款金额万元"],
            每笔净收益元=e["每笔净收益元"],
            总净收益万元=e["总净收益万元"],
            放款收益率=e["放款收益率"],
        ))
    base = core.econ(d)
    rows.append(dict(目标坏账率=base["坏账率"], 分数线=float("-inf"), 通过率=1.0,
                     实际坏账率=base["坏账率"], 放款金额万元=base["放款金额万元"],
                     每笔净收益元=base["每笔净收益元"], 总净收益万元=base["总净收益万元"],
                     放款收益率=base["放款收益率"]))
    return pd.DataFrame(rows).sort_values("目标坏账率").reset_index(drop=True)
