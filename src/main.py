# -*- coding: utf-8 -*-
"""端到端流水线：数据 → 规则 → 评分卡 → 策略 → 验证 → 压力测试 → 监控。

运行：python src/main.py
输出：reports/*.csv、reports/metrics.json、figures/*.png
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
import monitor
import plots as P
import reason_codes
import reject_inference
import strategy
import stress
import validation

t0 = time.time()
log = lambda *a: print(*a, flush=True)
R = {}          # 汇总容器


def save(df, name):
    df.to_csv(C.REP_DIR / name, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 1. 样本
log("[1/9] 读取数据 ...")
c = core.build()
tr, va, te, meta = c["tr"], c["va"], c["te"], c["meta"]
R["数据"] = meta
R["切分"] = {"train": len(tr), "valid": len(va), "test": len(te)}
log(f"      {meta['n_raw']:,} → 建模样本 {meta['n_labeled']:,}，坏账率 {meta['bad_rate']:.2%}")
log(f"      训练 {len(tr):,}(≤2010-12) / 验证 {len(va):,}(2011H1) / 测试 {len(te):,}(2011H2)")

# ---------------------------------------------------------------- 2. 规则
log("[2/9] 规则层 ...")
R["规则层"] = c["rule_summary"]
save(c["rule_per"], "rules.csv")
log(f"      拒绝 {c['rule_summary']['规则拒绝率']:.2%}，捕获坏样本 "
    f"{c['rule_summary']['坏账捕获率']:.2%}，剩余池坏账率 {c['rule_summary']['剩余池坏账率']:.2%}")

# ---------------------------------------------------------------- 3. 分箱 / 评分卡
log("[3/9] 分箱与模型 ...")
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

# ---------------------------------------------------------------- 4. 验证
log("[4/9] 模型验证 ...")
V = validation.run()
R["区分度"] = V["区分度"]
R["校准检验"] = V["校准检验"]
R["VIF最大"] = float(V["VIF"]["VIF"].max())
R["CSI超阈变量"] = V["CSI"][V["CSI"]["CSI"] >= 0.1].to_dict(orient="records")
save(V["Lift表"], "lift_table.csv")
save(V["校准表"], "calibration.csv")
save(V["VIF"], "vif.csv")
save(V["CSI"], "csi.csv")
log(f"      评分卡 Gini {V['区分度']['评分卡']['Gini']} / KS {V['区分度']['评分卡']['KS']} "
    f"{V['区分度']['评分卡']['KS_CI']}；HL p={V['校准检验']['p值']}")

# ---------------------------------------------------------------- 5. 策略
log("[5/9] 策略层：阈值菜单 / 额度 / 定价 / 置换 ...")
menu = strategy.risk_menu(te)
save(menu, "strategy_menu.csv")
# 运营阈值：取"坏账率目标 11%"这一档（把 15.6% 压到 11%），作为后续分析的统一口径
_ops = menu[menu["目标坏账率"].round(2) == 0.11]
OP_CUT = float(_ops["分数线"].iloc[0]) if len(_ops) else float(te["score"].quantile(0.30))
R["运营阈值"] = {"cutoff": OP_CUT,
                 **{k: float(v) for k, v in _ops.iloc[0].items() if k != "分数线"}}
lim_tbl, lim_band, cap_rate = strategy.run_limit(te)
save(lim_tbl, "limit_compare.csv")
save(lim_band, "limit_band.csv")
price_tbl, price_port, _ = strategy.run_pricing(te)
save(price_tbl, "pricing_grade.csv")
swap_tbl, swap_cost = strategy.run_swap(te, cutoff=OP_CUT, rules_mask=c["hits"]["te"]["REJECT"].values)
save(swap_tbl, "swap_set.csv")
R["策略菜单"] = menu.to_dict(orient="records")
R["额度"] = {"对比": lim_tbl.to_dict(orient="records"), "触顶比例": round(cap_rate, 4)}
R["定价"] = {"评级表": price_tbl.to_dict(orient="records"), "组合": price_port}
R["置换分析"] = swap_cost
log(f"      额度：触顶 {cap_rate:.1%}，敞口 {lim_tbl['风险敞口变化'].iloc[1]:.1%}")
log(f"      定价：负息差笔数占比 {price_port['负息差笔数占比']:.1%}")

# ---------------------------------------------------------------- 6. 压力测试
log("[6/9] 压力测试 ...")
S = stress.run()
save(S["网格"], "stress_grid.csv")
save(S["分档压力"], "stress_bands.csv")
save(S["组合压力"], "stress_portfolio.csv")
R["压力测试"] = S["组合压力"].to_dict(orient="records")
log(S["组合压力"][["情景", "期望收益率", "期望每笔净收益元"]].to_string(index=False))

# ---------------------------------------------------------------- 7. 拒绝推断
log("[7/9] 拒绝推断 ...")
RI = reject_inference.run()
save(RI["分档表"], "reject_bands.csv")
save(RI["系数对比"], "reject_coef.csv")
R["拒绝推断"] = {"汇总": RI["汇总"], "训练效果": RI["训练效果"]}
log(f"      被拒人群实际坏账率 {RI['汇总']['被拒样本实际坏账率']:.2%}，"
    f"模型给的平均 PD {RI['汇总']['模型给被拒人群的平均PD']:.2%}")

# ---------------------------------------------------------------- 8. 原因码 + 监控
log("[8/9] 原因码与监控 ...")
RC = reason_codes.run(cutoff=OP_CUT)
save(RC["原因分布"], "reason_dist.csv")
save(RC["明细"], "reason_codes_sample.csv")
R["原因码"] = RC["汇总"]
MO = monitor.run()
save(MO["月度"], "monitor_monthly.csv")
save(MO["CSI"], "monitor_csi.csv")
R["监控"] = {"月度": MO["月度"].to_dict(orient="records"),
             "CSI": MO["CSI"].to_dict(orient="records")}

# ---------------------------------------------------------------- 9. 图
log("[9/9] 出图 ...")
P.iv_bar(c["iv_df"])
P.ks_curve(te["bad"], {"评分卡(LR+WOE)": -te["score"], "LightGBM": te["p_lgbm"]})
P.score_dist(te["bad"].values, te["score"])
P.psi_year(["训练期", "2011H1", "2011H2"], [0.0, R["PSI"]["2011H1"], R["PSI"]["2011H2"]])
curve, _ = core.sweep(te)
P.cutoff_curve(curve, OP_CUT)
try:
    import shap
    samp = te.sample(min(2000, len(te)), random_state=C.RANDOM_STATE)
    Xs = samp[c["num_cols"] + c["cat_cols"]].copy()
    for col in c["cat_cols"]:
        Xs[col] = pd.Categorical(Xs[col].astype(str), categories=c["cats"][col])
    expl = shap.TreeExplainer(c["lgbm"])
    sv = expl.shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else sv
    P.shap_bar(sv, Xs)
except Exception as e:  # noqa
    log("      SHAP 跳过:", e)

VQ, _, _ = __import__("vintage").run()
save(VQ["quarter"], "vintage.csv")
P.vintage_chart(VQ["quarter"])
P.calibration_chart(V["校准表"])
P.stress_heatmap(S["网格"], pd_scale=1.0)
P.band_stress_bar(S["分档压力"])
P.reject_dist(c["te"]["score"], RI["pr"]["score"], cutoff=OP_CUT)
P.reason_bar(RC["原因分布"])
P.monitor_chart(MO["月度"])
P.limit_chart(lim_band)

(C.REP_DIR / "metrics.json").write_text(
    json.dumps(R, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

log(f"\n完成，用时 {time.time()-t0:.1f}s")
log(f"报告目录：{C.REP_DIR}")
log(f"图片目录：{C.FIG_DIR}")
