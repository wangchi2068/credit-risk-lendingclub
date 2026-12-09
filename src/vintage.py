# -*- coding: utf-8 -*-
"""Vintage 分析：放款批次质量、成熟度分布、Wilson 置信区间。"""
import numpy as np
import pandas as pd

import core


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run():
    c = core.build()
    raw = c["raw"].copy()

    # 成熟度：只有 Fully Paid / Charged Off 才算观测完全
    raw["issue_dt"] = pd.to_datetime(raw["issue_d"], format="%b-%Y", errors="coerce")
    raw = raw.dropna(subset=["issue_dt"])
    mature = raw["loan_status"].astype(str).str.strip().isin(["Fully Paid", "Charged Off"])
    raw["mature"] = mature
    raw["bad"] = (raw["loan_status"].astype(str).str.strip() == "Charged Off").astype(int)
    raw["q"] = raw["issue_dt"].dt.to_period("Q").astype(str)
    raw["yr"] = raw["issue_dt"].dt.year

    g = raw.groupby("q").agg(
        放款笔数=("bad", "size"),
        成熟率=("mature", "mean"),
        坏账数=("bad", "sum"),
        平均金额=("loan_amnt", "mean"),
        平均利率=("int_rate", lambda s: pd.to_numeric(
            s.astype(str).str.replace("%", "", regex=False), errors="coerce").mean()),
    )
    g["坏账率(已成熟)"] = g["坏账数"] / g["放款笔数"].where(g["成熟率"] > 0, np.nan)
    ci = [wilson(int(r["坏账数"]), int(r["放款笔数"] * r["成熟率"]))
          for _, r in g.iterrows()]
    g["CI下限"] = [x[0] for x in ci]
    g["CI上限"] = [x[1] for x in ci]
    g["平均利率"] = g["平均利率"].round(2)
    g["平均金额"] = g["平均金额"].round(0)

    # 年度汇总
    y = raw.groupby("yr").agg(放款笔数=("bad", "size"), 成熟率=("mature", "mean"))
    y["坏账率(已成熟)"] = raw[raw["mature"]].groupby("yr")["bad"].mean()
    y["放款金额万元"] = (raw.groupby("yr")["loan_amnt"].sum() / 1e4).round(0)

    return dict(quarter=g.round(4).reset_index(), year=y.round(4).reset_index()), g, y
