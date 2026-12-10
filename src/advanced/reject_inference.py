# -*- coding: utf-8 -*-
"""拒绝推断（Reject Inference）：用 LendingClub 自己拒绝、由外部渠道撮合的 2,749 条贷款。

这批客户有真实结局、却没有进入训练集——正好用来回答两个问题：
1. 模型给"被拒绝人群"打的分，比对已放款人群低多少？低得够不够？
2. 把他们纳入训练后，评分卡的系数和分数分布会怎么移动？

方法：模糊打包法（fuzzy parcelling）——用现有模型给每个被拒客户算 PD，
     同时以 PD 与 1-PD 作为权重并入两个类别重新训练，而不是硬性贴上 0/1 标签。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config as C
import core
import data as D


def run():
    c = core.build()
    bn, lr, te, tr = c["bn"], c["lr"], c["te"], c["tr"]

    raw = D.load_raw()
    df_all, meta = D.clean(raw, keep_policy=True)
    pr = df_all[df_all["policy_reject"] == 1].reset_index(drop=True)
    appr = df_all[df_all["policy_reject"] == 0].reset_index(drop=True)

    # ---- 1. 用现有评分卡给被拒人群打分
    Xpr = bn.transform(pr)
    logit_pr = lr.intercept_[0] + Xpr.values @ lr.coef_[0]
    pd_pr = 1 / (1 + np.exp(-logit_pr))
    sc_pr = c["sc"].score(logit_pr)

    base_pd = float(appr["bad"].mean()) if "bad" in appr else np.nan
    summary = dict(
        被拒样本量=int(len(pr)),
        被拒样本实际坏账率=round(float(pr["bad"].mean()), 4),
        已放款样本坏账率=round(base_pd, 4),
        风险倍数=round(float(pr["bad"].mean() / base_pd), 2),
        模型给被拒人群的平均PD=round(float(pd_pr.mean()), 4),
        模型给被拒人群的平均分=round(float(sc_pr.mean()), 1),
        已放款人群平均分=round(float(te["score"].mean()), 1),
        被拒人群低于准入门线的比例=round(float((sc_pr < 443).mean()), 4),
    )

    # 分档看：模型有没有把被拒人群排到低分区
    pr2 = pr.copy()
    pr2["score"] = sc_pr
    pr2["pd_model"] = pd_pr
    pr2["band"] = pd.cut(pr2["score"],
                         bins=[-np.inf, 450, 480, 510, 540, np.inf],
                         labels=["<450", "450-480", "480-510", "510-540", ">540"])
    tab = pr2.groupby("band", observed=True).agg(
        人数=("bad", "size"),
        实际坏账率=("bad", "mean"),
        模型PD=("pd_model", "mean"),
    ).reset_index()
    tab["人数占比"] = (tab["人数"] / len(pr2)).round(4)
    tab["实际坏账率"] = tab["实际坏账率"].round(4)
    tab["模型PD"] = tab["模型PD"].round(4)

    # ---- 2. 模糊打包法重新训练
    Xa = bn.transform(tr)
    ya = tr["bad"].values
    Xr = Xpr.values

    X1 = np.vstack([Xa, Xr])
    y1 = np.concatenate([ya, np.ones(len(Xr))])
    w1 = np.concatenate([np.ones(len(Xa)), pd_pr])
    X0 = np.vstack([Xa, Xr])
    y0 = np.concatenate([ya, np.zeros(len(Xr))])
    w0 = np.concatenate([np.ones(len(Xa)), 1 - pd_pr])

    X_fit = np.vstack([X1, X0])
    y_fit = np.concatenate([y1, y0])
    w_fit = np.concatenate([w1, w0])

    lr2 = LogisticRegression(max_iter=3000, C=0.8, solver="lbfgs")
    lr2.fit(X_fit, y_fit, sample_weight=w_fit)

    Xte = c["Xte"]
    from sklearn.metrics import roc_auc_score
    auc_old = roc_auc_score(te["bad"], lr.intercept_[0] + Xte.values @ lr.coef_[0])
    auc_new = roc_auc_score(te["bad"], lr2.intercept_[0] + Xte.values @ lr2.coef_[0])

    coef = pd.DataFrame({
        "变量": list(bn.selected_),
        "原系数": lr.coef_[0].round(4),
        "打包后系数": lr2.coef_[0].round(4),
    })
    coef["变化"] = (coef["打包后系数"] - coef["原系数"]).round(4)

    # 对被拒人群重新打分
    logit_pr2 = lr2.intercept_[0] + Xpr.values @ lr2.coef_[0]
    pd_pr2 = 1 / (1 + np.exp(-logit_pr2))

    effect = dict(
        原模型AUC=round(float(auc_old), 4),
        打包后AUC=round(float(auc_new), 4),
        被拒人群平均PD_原=round(float(pd_pr.mean()), 4),
        被拒人群平均PD_打包后=round(float(pd_pr2.mean()), 4),
        已放款人群平均PD_原=round(float(1 / (1 + np.exp(-(lr.intercept_[0] + c["Xtr"].values @ lr.coef_[0]))).mean()), 4),
        已放款人群平均PD_打包后=round(float(1 / (1 + np.exp(-(lr2.intercept_[0] + c["Xtr"].values @ lr2.coef_[0]))).mean()), 4),
    )

    return dict(汇总=summary, 分档表=tab, 系数对比=coef, 训练效果=effect,
                pr=pr2[["score", "pd_model", "bad"]])
