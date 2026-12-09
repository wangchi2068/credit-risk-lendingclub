# -*- coding: utf-8 -*-
"""准入规则层：硬拒绝规则 + 拦截效果测算。"""
import numpy as np
import pandas as pd

# (规则名, 业务口径, 判定函数) —— 阈值取自训练期（2007–2010）单变量分档，未使用测试集
RULES = [
    ("R1 公共不良记录", "公共记录 / 破产记录 ≥ 1",
     lambda d: (d["pub_rec"].fillna(0) >= 1) | (d["pub_rec_bankruptcies"].fillna(0) >= 1)),
    ("R2 多头查询", "近 6 个月征信查询 ≥ 3 次",
     lambda d: d["inq_last_6mths"].fillna(0) >= 3),
    ("R3 经营类高风险", "用途为小企业贷款且负债收入比 > 20",
     lambda d: (d["purpose"].astype(str) == "small_business") & (d["dti"] > 20)),
    ("R4 额度收入比过高", "申请金额 / 年收入 > 0.45",
     lambda d: d["lti"] > 0.45),
    ("R5 循环额度占满", "信用卡额度使用率 ≥ 90%",
     lambda d: d["revol_util"] >= 90),
]


def apply_rules(df):
    hits = pd.DataFrame(index=df.index)
    for name, _, fn in RULES:
        hits[name] = fn(df).fillna(False).astype(bool)
    hits["REJECT"] = hits.any(axis=1)
    return hits


def evaluate_rules(df, hits):
    """规则层效果：拦截率、坏账捕获率、好客户误杀率、剩余池坏账率、Lift。"""
    y = df["bad"].values
    rej = hits["REJECT"].values
    base_bad = y.mean()
    n = len(y)
    n_rej = int(rej.sum())
    bad_rej = int(y[rej].sum())
    bad_all = int(y.sum())
    good_rej = n_rej - bad_rej
    good_all = n - bad_all

    out = {
        "样本量": n,
        "全量坏账率": round(float(base_bad), 4),
        "规则拒绝率": round(n_rej / n, 4),
        "拒绝组坏账率": round(float(y[rej].mean()) if n_rej else float("nan"), 4),
        "拒绝组风险倍数": round(float(y[rej].mean() / base_bad) if n_rej else float("nan"), 2),
        "坏账捕获率": round(bad_rej / max(bad_all, 1), 4),
        "好客户误杀率": round(good_rej / max(good_all, 1), 4),
        "剩余池坏账率": round(float(y[~rej].mean()) if (~rej).any() else np.nan, 4),
        "Lift": round(float(base_bad / max(y[~rej].mean(), 1e-9)) if (~rej).any() else np.nan, 3),
    }
    per = []
    for name, desc, _ in RULES:
        m = hits[name].values
        per.append({
            "规则": name, "口径": desc,
            "命中率": round(m.mean(), 4),
            "命中样本坏账率": round(float(y[m].mean()) if m.any() else np.nan, 4),
            "捕获坏样本占比": round(float(y[m].sum() / max(bad_all, 1)), 4),
            "误杀好客户占比": round(float((~y[m].astype(bool)).sum() / max(good_all, 1)), 4),
        })
    return out, pd.DataFrame(per)
