# -*- coding: utf-8 -*-
"""主线：数据 → 分箱 → 评分卡 → 阈值策略（四步）。

    python src/main.py

只跑这一个文件，就能拿到"这个人会不会违约、该不该放、放到多严"的完整答案。
额度、定价、压力测试、拒绝推断等延伸分析在 advanced_run.py。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import core
import metrics as M
import plots as P
import policy

t0 = time.time()
log = lambda *a: print(*a, flush=True)
R = {}


def save(df, name):
    df.to_csv(C.REP_DIR / name, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 1. 样本
log("[1/4] 数据：清洗、打标、时间切分 ...")
c = core.build()
tr, va, te, meta = c["tr"], c["va"], c["te"], c["meta"]
R["数据"] = meta
R["切分"] = {"train": len(tr), "valid": len(va), "test": len(te)}
log(f"      原始 {meta['n_raw']:,} → 建模样本 {meta['n_labeled']:,}，坏账率 {meta['bad_rate']:.2%}")
log(f"      训练 {len(tr):,}(≤2010-12) / 验证 {len(va):,}(2011H1) / 测试 {len(te):,}(2011H2)")

# ---------------------------------------------------------------- 2. 规则
log("[2/4] 规则：硬红线与拦截效果 ...")
R["规则层"] = c["rule_summary"]
save(c["rule_per"], "rules.csv")
rs = c["rule_summary"]
log(f"      拒绝 {rs['规则拒绝率']:.2%} → 捕获坏样本 {rs['坏账捕获率']:.2%}，"
    f"误杀好客户 {rs['好客户误杀率']:.2%}，剩余池坏账率 {rs['剩余池坏账率']:.2%}")

# ---------------------------------------------------------------- 3. 评分卡
log("[3/4] 分箱与评分卡 ...")
R["入模变量"] = c["bn"].selected_
R["剔除变量"] = c["bn"].dropped_
save(c["iv_df"], "iv_table.csv")
save(c["sc_tbl"], "scorecard.csv")

perf = pd.DataFrame([
    dict(模型="评分卡 LR+WOE", 训练AUC=round(M.auc(tr["bad"], -tr["score"]), 4),
         训练KS=round(M.ks_stat(tr["bad"], -tr["score"]), 4),
         测试AUC=round(M.auc(te["bad"], -te["score"]), 4),
         测试KS=round(M.ks_stat(te["bad"], -te["score"]), 4)),
    dict(模型="LightGBM", 训练AUC=round(M.auc(tr["bad"], tr["p_lgbm"]), 4),
         训练KS=round(M.ks_stat(tr["bad"], tr["p_lgbm"]), 4),
         测试AUC=round(M.auc(te["bad"], te["p_lgbm"]), 4),
         测试KS=round(M.ks_stat(te["bad"], te["p_lgbm"]), 4)),
])
R["模型表现"] = perf.to_dict(orient="records")
R["PSI"] = {"2011H1": round(M.psi(tr["score"], va["score"]), 4),
            "2011H2": round(M.psi(tr["score"], te["score"]), 4)}
log(perf.to_string(index=False))

# ---------------------------------------------------------------- 4. 阈值与收益
log("[4/4] 阈值菜单与经济性 ...")
menu = policy.risk_menu(te)
save(menu, "strategy_menu.csv")
_ops = menu[menu["目标坏账率"].round(2) == 0.11]
OP_CUT = float(_ops["分数线"].iloc[0]) if len(_ops) else float(te["score"].quantile(0.30))
R["运营阈值"] = {"cutoff": OP_CUT,
                 **{k: float(v) for k, v in _ops.iloc[0].items() if k != "分数线"}}
log(menu.to_string(index=False))

# 存量模型基线（对照用）
R["全量基线"] = core.econ(te)

# ---------------------------------------------------------------- 图与落盘
curve, _ = core.sweep(te)
P.iv_bar(c["iv_df"])
P.ks_curve(te["bad"], {"评分卡(LR+WOE)": -te["score"], "LightGBM": te["p_lgbm"]})
P.score_dist(te["bad"].values, te["score"])
P.psi_year(["训练期", "2011H1", "2011H2"], [0.0, R["PSI"]["2011H1"], R["PSI"]["2011H2"]])
P.cutoff_curve(curve, OP_CUT)
try:
    import shap
    samp = te.sample(min(2000, len(te)), random_state=C.RANDOM_STATE)
    Xs = samp[c["num_cols"] + c["cat_cols"]].copy()
    for col in c["cat_cols"]:
        Xs[col] = pd.Categorical(Xs[col].astype(str), categories=c["cats"][col])
    sv = shap.TreeExplainer(c["lgbm"]).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else sv
    P.shap_bar(sv, Xs)
except Exception as e:  # noqa
    log("      SHAP 跳过:", e)

(C.REP_DIR / "core.json").write_text(
    json.dumps(R, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

log(f"\n主线完成，用时 {time.time() - t0:.1f}s。结果在 {C.REP_DIR}")
log("想看额度 / 定价 / 压力测试 / 拒绝推断：python src/advanced_run.py")
