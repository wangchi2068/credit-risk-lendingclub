# -*- coding: utf-8 -*-
"""端到端流水线：清洗 → 规则 → 分箱/IV → 评分卡 + LightGBM → 阈值与收益。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import data as D
import metrics as M
import plots as P
import rules as R
from binning import Binner
from model import Scorecard, fit_lgbm, fit_lr, predict_lgbm, scorecard_table

t0 = time.time()
log = lambda *a: print(*a, flush=True)

log("[1/7] 读取原始数据 ...")
raw = D.load_raw()
df, meta = D.clean(raw)
log(f"      原始 {meta['n_raw']} 条 → 剔除未成熟/其他状态 {meta['n_unmatured_or_other']} 条 "
    f"→ 建模样本 {meta['n_labeled']} 条，坏账率 {meta['bad_rate']:.2%}")

tr, va, te = D.split(df)
log(f"      时间切分  训练(≤2010-12)={len(tr)}  验证(2011H1)={len(va)}  测试(2011H2)={len(te)}")

# ---------------- 规则层
log("[2/7] 规则层 ...")
hits_te = R.apply_rules(te)
rule_summary, rule_per = R.evaluate_rules(te, hits_te)
log(f"      拒绝率 {rule_summary['规则拒绝率']:.2%}  坏账捕获 {rule_summary['坏账捕获率']:.2%}  "
    f"误杀 {rule_summary['好客户误杀率']:.2%}  Lift {rule_summary['Lift']}")

# ---------------- 分箱 + IV
log("[3/7] 卡方分箱 + WOE/IV ...")
num_cols = [c for c in D.NUM_COLS if c in tr.columns]
cat_cols = [c for c in D.CAT_COLS if c in tr.columns]
bn = Binner(num_cols, cat_cols, max_bins=5, min_share=0.05,
            min_iv=0.02, max_iv=0.6).fit(tr, tr["bad"])
iv_df = bn.iv_summary()
log(f"      入模变量 {len(bn.selected_)} 个；剔除 {bn.dropped_}")

Xtr, Xva, Xte = bn.transform(tr), bn.transform(va), bn.transform(te)

# ---------------- LR 评分卡
log("[4/7] 逻辑回归评分卡 ...")
lr = fit_lr(Xtr, tr["bad"].values)
sc_tbl, sc = scorecard_table(bn, lr)

def lr_score(X):
    logit = lr.intercept_[0] + X.values @ lr.coef_[0]
    return sc.score(logit)

s_tr, s_va, s_te = lr_score(Xtr), lr_score(Xva), lr_score(Xte)

# ---------------- LightGBM
log("[5/7] LightGBM ...")
Xva_raw = va[num_cols + cat_cols].copy()
lgbm, cats = fit_lgbm(tr, tr["bad"].values, num_cols, cat_cols,
                      valid=(va, va["bad"].values))
p_tr = predict_lgbm(lgbm, tr, num_cols, cat_cols, cats)
p_va = predict_lgbm(lgbm, va, num_cols, cat_cols, cats)
p_te = predict_lgbm(lgbm, te, num_cols, cat_cols, cats)

def mk(name, ytr, ptr, yte, pte):
    return dict(模型=name,
                训练集AUC=round(M.auc(ytr, ptr), 4), 训练集KS=round(M.ks_stat(ytr, ptr), 4),
                测试集AUC=round(M.auc(yte, pte), 4), 测试集KS=round(M.ks_stat(yte, pte), 4))

# 评分卡分数越高越"好"，算 AUC/KS 时取负向，统一成"分数越高风险越高"
perf = pd.DataFrame([
    mk("评分卡 LR+WOE", tr["bad"], -s_tr, te["bad"], -s_te),
    mk("LightGBM", tr["bad"], p_tr, te["bad"], p_te),
])
log(perf.to_string(index=False))

# ---------------- 稳定性 / 排序能力
log("[6/7] 跨时间 PSI ...")
psi_by_year = [0.0, round(M.psi(s_tr, s_va), 4), round(M.psi(s_tr, s_te), 4)]
year_labels = ["训练期", "2011H1", "2011H2"]  # 以训练期为基准

ks_tbl = M.ks_table(te["bad"], s_te, 10)

# ---------------- 阈值与收益（策略漏斗：全量 → 规则 → 规则+评分卡）
log("[7/7] 阈值-收益测算 ...")
te2 = te.copy()
te2["score"] = s_te
te2["p_lgbm"] = p_te
te2["term_m"] = te2["term"].str.extract(r"(\d+)").astype(float).fillna(36)
te2["rej_rule"] = hits_te["REJECT"].values
te2["amt"] = te2["loan_amnt"]


def econ(d):
    """组合层面的经济性：利息收入 - 资金成本 - 违约损失。"""
    if len(d) == 0:
        return dict(笔数=0, 坏账率=np.nan, 放款金额万元=0, 总净收益万元=0,
                    每笔净收益元=0, 放款收益率=np.nan)
    interest = d["amt"] * d["int_rate"] / 100 * d["term_m"] / 12
    funding = d["amt"] * C.FUNDING_RATE * d["term_m"] / 12
    gain = interest[d["bad"] == 0].sum() - funding.sum()
    loss = (d["amt"] * C.LGD)[d["bad"] == 1].sum()
    profit = gain - loss
    return dict(笔数=int(len(d)),
                坏账率=round(float(d["bad"].mean()), 4),
                放款金额万元=round(float(d["amt"].sum()) / 1e4, 1),
                总净收益万元=round(float(profit) / 1e4, 1),
                每笔净收益元=round(float(profit) / len(d), 0),
                放款收益率=round(float(profit) / float(d["amt"].sum()), 4))


def sweep(d, min_pass_rate=0.60):
    cuts = np.percentile(d["score"], np.arange(1, 70, 1))
    rows = []
    for c in np.unique(np.round(cuts, 1)):
        m = d["score"] >= c
        if m.sum() < 100:
            continue
        e = econ(d[m])
        e.update(cutoff=float(c), 通过率=round(float(m.sum()) / len(te2), 4))
        rows.append(e)
    cur = pd.DataFrame(rows).sort_values("cutoff")
    ok = cur[cur["通过率"] >= min_pass_rate]
    best = ok.loc[ok["每笔净收益元"].idxmax()] if len(ok) else cur.iloc[0]
    return cur, best


# 策略 1：全量放款；策略 2：仅硬规则；策略 3：规则 + 评分卡
pool_rules = te2[~te2["rej_rule"]]
curve, chosen = sweep(pool_rules)

strategy = pd.DataFrame([
    dict(策略="① 全量放款（现状）", **econ(te2)),
    dict(策略="② 仅硬规则拦截", **econ(pool_rules)),
    dict(策略="③ 规则 + 评分卡阈值", **econ(pool_rules[pool_rules["score"] >= chosen["cutoff"]])),
])
strategy["每笔净收益元"] = strategy["每笔净收益元"].astype(int)

# ---------------- 图
log("[+] 出图 ...")
P.iv_bar(iv_df)
P.ks_curve(te["bad"], {"评分卡(LR+WOE)": -s_te, "LightGBM": p_te})
P.score_dist(te["bad"].values, s_te)
P.cutoff_curve(curve, float(chosen["cutoff"]))
P.psi_year(year_labels, psi_by_year)

try:
    import shap
    samp = te2.sample(min(3000, len(te2)), random_state=C.RANDOM_STATE)
    Xs = samp[num_cols + cat_cols].copy()
    for c in cat_cols:
        Xs[c] = pd.Categorical(Xs[c].astype(str), categories=cats[c])
    expl = shap.TreeExplainer(lgbm)
    sv = expl.shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else sv
    shap_top = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
    P.shap_bar(sv, Xs)
    shap_rows = [{"特征": k, "平均|SHAP|": round(float(v), 4)} for k, v in shap_top.head(8).items()]
except Exception as e:  # noqa
    log("      SHAP 跳过:", e)
    shap_rows = []

# ---------------- 落盘
summary = {
    "数据": meta,
    "切分": {"train": len(tr), "valid": len(va), "test": len(te)},
    "规则层": rule_summary,
    "模型表现": perf.to_dict(orient="records"),
    "PSI": {"2011H1": psi_by_year[1], "2011H2": psi_by_year[2],
            "2011H1等级": M.psi_level(psi_by_year[1]), "2011H2等级": M.psi_level(psi_by_year[2])},
    "阈值策略": {
        "选定cutoff": float(chosen["cutoff"]),
        "规则后通过率": round(len(pool_rules) / len(te2), 4),
        "最终通过率": round(float(chosen["通过率"]), 4),
        "最终坏账率": float(chosen["坏账率"]),
        "全量每笔净收益元": int(strategy.loc[0, "每笔净收益元"]),
        "最终每笔净收益元": int(strategy.loc[2, "每笔净收益元"]),
        "每笔收益提升元": int(strategy.loc[2, "每笔净收益元"] - strategy.loc[0, "每笔净收益元"]),
        "每笔收益提升pct": round(float(strategy.loc[2, "每笔净收益元"] / strategy.loc[0, "每笔净收益元"] - 1), 4),
    },
    "策略对比": strategy.to_dict(orient="records"),
    "入模变量": bn.selected_,
    "剔除变量": bn.dropped_,
    "SHAP": shap_rows,
    "耗时秒": round(time.time() - t0, 1),
}
(C.REP_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
sc_tbl.to_csv(C.REP_DIR / "scorecard.csv", index=False, encoding="utf-8-sig")
iv_df.to_csv(C.REP_DIR / "iv_table.csv", index=False, encoding="utf-8-sig")
curve.to_csv(C.REP_DIR / "cutoff_curve.csv", index=False, encoding="utf-8-sig")
rule_per.to_csv(C.REP_DIR / "rules.csv", index=False, encoding="utf-8-sig")
strategy.to_csv(C.REP_DIR / "strategy_compare.csv", index=False, encoding="utf-8-sig")
ks_tbl.to_csv(C.REP_DIR / "ks_table.csv", index=False, encoding="utf-8-sig")

log("\n===== 汇总 =====")
log(json.dumps(summary, ensure_ascii=False, indent=2))
log(f"\n完成，用时 {time.time()-t0:.1f}s")
