# -*- coding: utf-8 -*-
"""拒绝原因码（Adverse Action Reason Codes）。

真实的风控系统不能只说"你被拒了"，必须给出可解释的理由——监管（如美国 ECOA/FCRA）
和客诉都要求这一点。做法：把评分卡分值拆回每个变量，找出低于人群平均最多的那几项。
"""
import numpy as np
import pandas as pd

import core


def build_points_map(sc_tbl):
    """(变量, 分箱) → 分值，以及每个变量的平均分。"""
    t = sc_tbl[sc_tbl["变量"] != "__BASE__"].copy()
    pts = {(r["变量"], r["分箱"]): float(r["分值"]) for _, r in t.iterrows()}
    avg = t.groupby("变量")["分值"].mean().to_dict()
    return pts, avg


def run(cutoff=None, top_k=3):
    c = core.build()
    bn, sc_tbl = c["bn"], c["sc_tbl"]
    te = c["te"]
    if cutoff is None:
        cutoff = float(te["score"].quantile(0.27))   # 默认取约四分之一被拒

    pts, avg = build_points_map(sc_tbl)
    labs = bn.labels(te)

    rejected = te["score"] < cutoff
    r = te[rejected].copy()
    lr_labs = labs.loc[r.index]

    rows = []
    for idx in r.index:
        devs = []
        for v in bn.selected_:
            key = (v, lr_labs.at[idx, v])
            p = pts.get(key, 0.0)
            devs.append((v, p - avg.get(v, 0.0), lr_labs.at[idx, v]))
        devs.sort(key=lambda x: x[1])
        top = devs[:top_k]
        rows.append(dict(
            客户=idx,
            评分=round(float(r.at[idx, "score"]), 1),
            模型PD=round(float(r.at[idx, "pd_lr"]), 4),
            主要原因="；".join(f"{v}={b}" for v, _, b in top),
            原因码=" | ".join(f"{v}({d:+.0f}分)" for v, d, _ in top),
        ))
    detail = pd.DataFrame(rows)

    # 原因分布
    first = detail["主要原因"].str.split("；").str[0].str.split("=").str[0]
    dist = first.value_counts().rename_axis("首要原因").reset_index(name="被拒人数")
    dist["占比"] = (dist["被拒人数"] / len(detail)).round(4)

    summary = dict(
        准入门线=round(float(cutoff), 1),
        被拒人数=int(rejected.sum()),
        被拒占比=round(float(rejected.mean()), 4),
        被拒人群实际坏账率=round(float(r["bad"].mean()), 4),
        被拒人群平均PD=round(float(r["pd_lr"].mean()), 4),
    )
    return dict(汇总=summary, 明细=detail.head(200), 原因分布=dist)
