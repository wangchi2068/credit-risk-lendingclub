# -*- coding: utf-8 -*-
"""评价指标：AUC / KS / PSI / Lift。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def ks_stat(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(np.abs(tpr - fpr)))


def auc(y, score):
    return float(roc_auc_score(y, score))


def psi(expected, actual, bins=10):
    e = np.asarray(pd.Series(expected).dropna(), dtype=float)
    a = np.asarray(pd.Series(actual).dropna(), dtype=float)
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, bins=edges)[0] / len(e)
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pe = np.clip(pe, 1e-4, None)
    pa = np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_cat(expected, actual):
    pe = pd.Series(expected).astype(str).value_counts(normalize=True)
    pa = pd.Series(actual).astype(str).value_counts(normalize=True)
    idx = pe.index.union(pa.index)
    pe = pe.reindex(idx).fillna(1e-4).clip(1e-4)
    pa = pa.reindex(idx).fillna(1e-4).clip(1e-4)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_level(v):
    if v < 0.1:
        return "稳定"
    if v < 0.25:
        return "轻微偏移"
    return "显著偏移"


def ks_table(y, score, n=10):
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)})
    df["bucket"] = pd.qcut(df["s"].rank(method="first"), n, labels=False)
    g = df.groupby("bucket").agg(n=("y", "size"), bad=("y", "sum"),
                                 lo=("s", "min"), hi=("s", "max"))
    g["bad_rate"] = g["bad"] / g["n"]
    g["cum_bad"] = g["bad"].cumsum() / g["bad"].sum()
    g["cum_good"] = (g["n"] - g["bad"]).cumsum() / (g["n"] - g["bad"]).sum()
    g["ks"] = (g["cum_bad"] - g["cum_good"]).abs()
    return g.reset_index()


def lift_at(y, score, rate):
    """拒绝底部 rate 比例后，剩余池子的坏账率与全量的比较。"""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)})
    k = int(len(df) * rate)
    if k <= 0:
        return np.nan
    cut = df["s"].nsmallest(k).max()
    kept = df[df["s"] > cut]
    if len(kept) == 0:
        return np.nan
    base = df["y"].mean()
    return float(base / max(kept["y"].mean(), 1e-9))
