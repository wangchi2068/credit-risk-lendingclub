# -*- coding: utf-8 -*-
"""上线后的月度监控报表：PSI、CSI、KS、坏账率、通过率。

评分卡上线不是终点。每月要回答三个问题：分布漂了没有（PSI/CSI）、
排序能力还在不在（KS）、资产质量符不符合预期（坏账率）。
"""
import numpy as np
import pandas as pd

import core
import metrics as M
from advanced import validation as V


def run():
    c = core.build()
    tr, va, te = c["tr"], c["va"], c["te"]
    df = pd.concat([va, te], ignore_index=True).copy()
    df["ym"] = df["issue_dt"].dt.to_period("M").astype(str)

    labs_tr, labs_te = c["bn"].labels(tr), c["bn"].labels(te)
    feats = list(labs_te.columns)[:5]
    df_lab = pd.concat([c["bn"].labels(va), labs_te], ignore_index=True)
    rows = []
    for ym, x in df.groupby("ym"):
        rows.append(dict(
            月份=ym,
            放款笔数=len(x),
            PSI分数=round(M.psi(tr["score"], x["score"]), 4),
            KS=round(M.ks_stat(x["bad"], -x["score"]), 4),
            AUC=round(M.auc(x["bad"], -x["score"]), 4),
            坏账率=round(float(x["bad"].mean()), 4),
            平均分=round(float(x["score"].mean()), 1),
            CSI最大=round(float(V.csi_table(labs_tr, labs_te, feats)["CSI"].max()), 4),
        ))
    t = pd.DataFrame(rows)
    t["PSI判定"] = np.where(t["PSI分数"] < 0.1, "稳定", np.where(t["PSI分数"] < 0.25, "关注", "漂移"))
    t["KS判定"] = np.where(t["KS"] >= 0.20, "达标", "预警")

    # 特征级 CSI（训练 vs 全测试期）
    csi = V.csi_table(labs_tr, labs_te, feats)
    return dict(月度=t, CSI=csi)
