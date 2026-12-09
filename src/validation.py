# -*- coding: utf-8 -*-
"""模型验证：区分度、稳定性、校准度、共线性。

一份能被风控委员会接受的评分卡，光有 AUC 不够，还要回答四个问题：
能不能排序（区分度）、会不会漂移（稳定性）、准不准（校准度）、变量之间是否打架（共线性）。
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import config as C
import core

RNG = np.random.default_rng(C.RANDOM_STATE)


# ------------------------------------------------------------------ 区分度
def gini_ks(y, score, n_boot=300):
    """AUC / Gini / KS，并用 bootstrap 给 KS 的 95% 置信区间。"""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    auc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    ks = float(np.max(tpr - fpr))

    boots_auc, boots_ks = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        yy, ss = y[idx], s[idx]
        if len(np.unique(yy)) < 2:
            continue
        f, tt, _ = roc_curve(yy, ss)
        boots_auc.append(roc_auc_score(yy, ss))
        boots_ks.append(float(np.max(tt - f)))
    boots_auc, boots_ks = np.array(boots_auc), np.array(boots_ks)
    return dict(
        AUC=round(float(auc), 4),
        Gini=round(float(2 * auc - 1), 4),
        KS=round(ks, 4),
        AUC_CI=tuple(round(float(x), 4) for x in np.percentile(boots_auc, [2.5, 97.5])),
        KS_CI=tuple(round(float(x), 4) for x in np.percentile(boots_ks, [2.5, 97.5])),
    )


def decile_lift(y, score, n=10):
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)})
    df = df.sort_values("s", ascending=True).reset_index(drop=True)   # 分数最低=风险最高
    df["dec"] = pd.qcut(df.index, n, labels=False) + 1
    g = df.groupby("dec").agg(人数=("y", "size"), 坏账=("y", "sum"),
                              分数下限=("s", "min"), 分数上限=("s", "max"))
    g["坏账率"] = (g["坏账"] / g["人数"]).round(4)
    base = df["y"].mean()
    g["Lift"] = (g["坏账率"] / base).round(2)
    g["累计捕获坏账"] = (g["坏账"].cumsum() / df["y"].sum()).round(4)
    g["累计人数占比"] = (g["人数"].cumsum() / len(df)).round(4)
    return g.reset_index()


# ------------------------------------------------------------------ 共线性
def vif_table(X):
    R = np.corrcoef(X.values, rowvar=False)
    try:
        inv = np.linalg.pinv(R)
    except np.linalg.LinAlgError:
        return pd.DataFrame()
    out = pd.DataFrame({"变量": X.columns, "VIF": np.diag(inv).round(2)})
    out["判定"] = np.where(out["VIF"] < 5, "可接受", np.where(out["VIF"] < 10, "关注", "严重共线"))
    return out.sort_values("VIF", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ 稳定性
def csi_table(df_tr, df_te, cols):
    """特征稳定性指数 CSI：与 PSI 同构，但作用在单个变量的分箱占比上。"""
    rows = []
    for c in cols:
        a = df_tr[c].astype(str).value_counts(normalize=True)
        b = df_te[c].astype(str).value_counts(normalize=True)
        idx = a.index.union(b.index)
        a = a.reindex(idx).fillna(1e-4).clip(1e-4)
        b = b.reindex(idx).fillna(1e-4).clip(1e-4)
        csi = float(((b - a) * np.log(b / a)).sum())
        rows.append(dict(变量=c, CSI=round(csi, 4),
                         判定="稳定" if csi < 0.1 else ("关注" if csi < 0.25 else "漂移")))
    return pd.DataFrame(rows).sort_values("CSI", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ 校准度
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0, c - h), min(1, c + h))


def calibration_table(d, n_bands=10):
    """按模型 PD 分档，比较预期坏账率与实际坏账率（校准度）。"""
    d = d.copy()
    d["band"] = pd.qcut(d["pd_lr"].rank(method="first"), n_bands, labels=False) + 1
    rows = []
    for b, x in d.groupby("band"):
        lo, hi = wilson(int(x["bad"].sum()), len(x))
        rows.append(dict(
            档位=int(b), 人数=len(x),
            PD下限=round(float(x["pd_lr"].min()), 4),
            PD上限=round(float(x["pd_lr"].max()), 4),
            预期坏账率=round(float(x["pd_lr"].mean()), 4),
            实际坏账率=round(float(x["bad"].mean()), 4),
            CI下限=round(lo, 4), CI上限=round(hi, 4),
        ))
    t = pd.DataFrame(rows)
    t["偏差"] = (t["实际坏账率"] - t["预期坏账率"]).round(4)
    t["偏差倍数"] = (t["实际坏账率"] / t["预期坏账率"]).round(2)
    return t


def hosmer_lemeshow(d, n_bands=10):
    t = calibration_table(d, n_bands)
    # HL = Σ (o-e)² / (e(1-e/n))
    obs = t["实际坏账率"] * t["人数"]
    exp = t["预期坏账率"] * t["人数"]
    denom = exp * (1 - exp / t["人数"])
    hl = float((((obs - exp) ** 2) / denom).sum())
    from scipy.stats import chi2
    p = float(chi2.sf(hl, n_bands - 2))
    return dict(HL统计量=round(hl, 3), p值=round(p, 4),
                结论="校准良好" if p > 0.05 else "存在显著偏差")


def run():
    c = core.build()
    te, tr, va = c["te"], c["tr"], c["va"]

    disc = dict(
        评分卡=gini_ks(te["bad"], -te["score"]),
        LightGBM=gini_ks(te["bad"], te["p_lgbm"]),
    )
    lift = decile_lift(te["bad"], te["score"])
    vif = vif_table(c["Xtr"])
    labs_tr, labs_te = c["bn"].labels(c["tr"]), c["bn"].labels(c["te"])
    csi = csi_table(labs_tr, labs_te, list(labs_tr.columns))
    calib = calibration_table(te)
    hl = hosmer_lemeshow(te)

    # 跨期对比
    calib_va = calibration_table(va)
    return dict(区分度=disc, Lift表=lift, VIF=vif, CSI=csi,
                校准表=calib, 校准检验=hl, 验证期校准表=calib_va)
