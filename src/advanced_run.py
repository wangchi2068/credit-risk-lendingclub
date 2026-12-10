# -*- coding: utf-8 -*-
"""进阶分析：验证、额度、定价、置换、压力测试、拒绝推断、原因码、监控。

    python src/advanced_run.py

这些不是主线，但每一项都能单独撑起一个面试话题。默认基于 main.py 的结果运行。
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
import plots as P
from advanced import (monitor, reason_codes, reject_inference, strategy,
                      stress, validation, vintage)

t0 = time.time()
log = lambda *a: print(*a, flush=True)


def save(df, name):
    df.to_csv(C.REP_DIR / name, index=False, encoding="utf-8-sig")


c = core.build()
tr, va, te = c["tr"], c["va"], c["te"]
core_json = C.REP_DIR / "core.json"
R = json.loads(core_json.read_text(encoding="utf-8")) if core_json.exists() else {}
OP_CUT = float(R.get("运营阈值", {}).get("cutoff", te["score"].quantile(0.30)))

# ---------------------------------------------------------------- 1. 模型验证
log("[1/6] 验证：区分度 / 校准 / 共线性 / 稳定性 ...")
V = validation.run()
R["区分度"] = V["区分度"]
R["校准检验"] = V["校准检验"]
R["VIF最大"] = float(V["VIF"]["VIF"].max())
R["CSI超阈变量"] = V["CSI"][V["CSI"]["CSI"] >= 0.1].to_dict(orient="records")
save(V["Lift表"], "lift_table.csv")
save(V["校准表"], "calibration.csv")
save(V["VIF"], "vif.csv")
save(V["CSI"], "csi.csv")
log(f"      Gini {V['区分度']['评分卡']['Gini']} / KS {V['区分度']['评分卡']['KS']} "
    f"{V['区分度']['评分卡']['KS_CI']} / HL p={V['校准检验']['p值']}")

# ---------------------------------------------------------------- 2. 额度与定价
log("[2/6] 额度 / 定价 / 置换 ...")
lim_tbl, lim_band, cap_rate = strategy.run_limit(te)
save(lim_tbl, "limit_compare.csv")
save(lim_band, "limit_band.csv")
price_tbl, price_port, _ = strategy.run_pricing(te)
save(price_tbl, "pricing_grade.csv")
swap_tbl, swap_cost = strategy.run_swap(
    te, cutoff=OP_CUT, rules_mask=c["hits"]["te"]["REJECT"].values)
save(swap_tbl, "swap_set.csv")
R["额度"] = {"对比": lim_tbl.to_dict(orient="records"), "触顶比例": round(cap_rate, 4)}
R["定价"] = {"评级表": price_tbl.to_dict(orient="records"), "组合": price_port}
R["置换分析"] = swap_cost
log(f"      额度触顶 {cap_rate:.1%}；负息差笔数占比 {price_port['负息差笔数占比']:.1%}；"
    f"规则挡掉 {swap_cost['swap_out_笔数']:,} 人")

# ---------------------------------------------------------------- 3. 压力测试
log("[3/6] 压力测试 ...")
S = stress.run()
save(S["网格"], "stress_grid.csv")
save(S["分档压力"], "stress_bands.csv")
save(S["组合压力"], "stress_portfolio.csv")
R["压力测试"] = S["组合压力"].to_dict(orient="records")
log(S["组合压力"][["情景", "期望收益率", "期望每笔净收益元"]].to_string(index=False))

# ---------------------------------------------------------------- 4. 拒绝推断
log("[4/6] 拒绝推断 ...")
RI = reject_inference.run()
save(RI["分档表"], "reject_bands.csv")
save(RI["系数对比"], "reject_coef.csv")
R["拒绝推断"] = {"汇总": RI["汇总"], "训练效果": RI["训练效果"]}
log(f"      被拒人群实际坏账率 {RI['汇总']['被拒样本实际坏账率']:.2%}，"
    f"模型给的平均 PD {RI['汇总']['模型给被拒人群的平均PD']:.2%}")

# ---------------------------------------------------------------- 5. 原因码与监控
log("[5/6] 原因码与监控 ...")
RC = reason_codes.run(cutoff=OP_CUT)
save(RC["原因分布"], "reason_dist.csv")
save(RC["明细"], "reason_codes_sample.csv")
R["原因码"] = RC["汇总"]

MO = monitor.run()
save(MO["月度"], "monitor_monthly.csv")
save(MO["CSI"], "monitor_csi.csv")
R["监控"] = {"月度": MO["月度"].to_dict(orient="records"),
             "CSI": MO["CSI"].to_dict(orient="records")}

# ---------------------------------------------------------------- 6. 进阶图
log("[6/6] 进阶图表 ...")
VQ, _, _ = vintage.run()
save(VQ["quarter"], "vintage.csv")
P.vintage_chart(VQ["quarter"])
P.calibration_chart(V["校准表"])
P.stress_heatmap(S["网格"], pd_scale=1.0)
P.band_stress_bar(S["分档压力"])
P.reject_dist(te["score"], RI["pr"]["score"], cutoff=OP_CUT)
P.reason_bar(RC["原因分布"])
P.monitor_chart(MO["月度"])
P.limit_chart(lim_band)

(C.REP_DIR / "metrics.json").write_text(
    json.dumps(R, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

log(f"\n进阶分析完成，用时 {time.time() - t0:.1f}s")
