# -*- coding: utf-8 -*-
"""压力测试：损失假设、资金成本、提前还款、PD 上浮。

基准情景下"全放款最赚钱"这件事高度依赖几个假设，把它们逐个拧紧，
看哪些客户群先由盈转亏——这才是额度与阈值策略真正的依据。
"""
import itertools

import numpy as np
import pandas as pd

import config as C
import core
from advanced import strategy


def lgd_funding_grid(d, scales=(1.0, 1.3)):
    """LGD × 资金成本 × PD 上浮 的三维敏感性，输出每档的收益率。"""
    d = d.copy()
    d["band"] = pd.qcut(d["score"], 5, labels=["E(最低)", "D", "C", "B", "A(最高)"])
    rows = []
    for lgd, fund, pd_s in itertools.product([0.70, 0.80, 0.90], [0.04, 0.05, 0.07], list(scales)):
        e = core.expected_econ(d, pd_scale=pd_s, lgd=lgd, funding=fund)
        rows.append(dict(LGD=lgd, 资金成本=fund, PD倍数=pd_s,
                         期望收益率=e["期望收益率"], 期望每笔净收益元=e["期望每笔净收益元"]))
    return pd.DataFrame(rows)


def band_stress(d, scenarios):
    """各评分档在不同情景下的期望收益率，找出"由盈转亏"的分界。"""
    d = d.copy()
    d["band"] = pd.qcut(d["score"], 5, labels=["E(最低)", "D", "C", "B", "A(最高)"])
    out = []
    for name, kw in scenarios.items():
        for b, x in d.groupby("band", observed=True):
            e = core.expected_econ(x, **kw)
            out.append(dict(情景=name, 档位=b, 期望收益率=e["期望收益率"],
                            期望每笔净收益元=e["期望每笔净收益元"]))
    return pd.DataFrame(out)


def stress_cutoff(d, scenarios, bad_target=None):
    """压力情景下的最优阈值如何移动。"""
    rows = []
    for name, kw in scenarios.items():
        # 用期望收益替代实现收益重扫一遍
        cuts = np.percentile(d["score"], np.arange(5, 70, 3))
        best = None
        for c in np.unique(np.round(cuts, 1)):
            m = d["score"] >= c
            if m.sum() < 200:
                continue
            e = core.expected_econ(d[m], **kw)
            e.update(cutoff=float(c), 通过率=round(float(m.mean()), 4))
            if best is None or e["期望每笔净收益元"] > best["期望每笔净收益元"]:
                best = e
        if best:
            best["情景"] = name
            rows.append(best)
    return pd.DataFrame(rows)


SCENARIOS = {
    "基准": dict(),
    "LGD 升至 90%": dict(lgd=0.90),
    "资金成本 7%": dict(funding=0.07),
    "提前还款率 40%": dict(prepay=0.40),
    "PD 上浮 30%": dict(pd_scale=1.30),
    "组合压力（LGD90% + PD+30% + 资金7%）": dict(lgd=0.90, funding=0.07, pd_scale=1.30),
}


def run():
    c = core.build()
    te = c["te"]
    grid = lgd_funding_grid(te)
    bands = band_stress(te, SCENARIOS)
    port = pd.DataFrame([
        dict(情景=k, **core.expected_econ(te, **v),
             实际收益率=core.econ(te)["放款收益率"] if k == "基准" else np.nan)
        for k, v in SCENARIOS.items()
    ])
    return dict(网格=grid, 分档压力=bands, 组合压力=port)
