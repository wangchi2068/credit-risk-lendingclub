# -*- coding: utf-8 -*-
"""LR 评分卡 + LightGBM 双模型。"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config as C


# ---------------- 评分卡
class Scorecard:
    def __init__(self):
        self.B = C.PDO / np.log(2)
        self.A = C.BASE_SCORE - self.B * np.log(C.BASE_ODDS)

    def score(self, logit):
        return self.A - self.B * np.asarray(logit, dtype=float)


def fit_lr(X, y, C_reg=0.8):
    m = LogisticRegression(max_iter=3000, C=C_reg, solver="lbfgs")
    m.fit(X.values, y)
    return m


def scorecard_table(binner, lr, name_map=None):
    """把 LR 系数翻译成标准评分卡的分值表。"""
    sc = Scorecard()
    names = list(binner.selected_)
    coefs = dict(zip([f"woe_{n}" for n in names], lr.coef_[0]))
    rows = []
    for var in names:
        beta = coefs[f"woe_{var}"]
        wmap = binner.maps[var]
        t = binner.table_[(binner.table_["var"] == var) & (binner.table_["bin"] != "__IV__")]
        for _, r in t.iterrows():
            woe = wmap.get(r["bin"], 0.0)
            rows.append(dict(
                变量=var, 分箱=r["bin"], 样本数=int(r["cnt"]),
                坏样本=int(r["bad"]), 坏账率=round(float(r["bad_rate"]), 4),
                WOE=round(float(woe), 4), 系数=round(float(beta), 4),
                分值=round(float(-sc.B * beta * woe), 1),
            ))
    tbl = pd.DataFrame(rows)
    base = dict(变量="__BASE__", 分箱="基础分", 样本数=len(binner.table_),
                坏样本=0, 坏账率=np.nan, WOE=np.nan,
                系数=round(float(lr.intercept_[0]), 4),
                分值=round(float(sc.A - sc.B * lr.intercept_[0]), 1))
    tbl = pd.concat([pd.DataFrame([base]), tbl], ignore_index=True)
    return tbl, sc


# ---------------- LightGBM
def fit_lgbm(df, y, num_cols, cat_cols, valid=None, n_estimators=2000):
    """用 2011H1 验证集做早停，避免在 OOT 上出现明显过拟合。"""
    import lightgbm as lgb
    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=0.02, num_leaves=7,
        max_depth=4, min_child_samples=200, subsample=0.85,
        subsample_freq=1, colsample_bytree=0.85, reg_lambda=5.0,
        reg_alpha=0.5, random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    levels = {c: list(X[c].cat.categories) for c in cat_cols}
    if valid is not None:
        Xv, yv = valid
        Xv = Xv[num_cols + cat_cols].copy()
        for c in cat_cols:
            Xv[c] = pd.Categorical(Xv[c].astype(str), categories=levels[c])
        model.fit(X, y, eval_set=[(Xv, yv)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(80, verbose=False),
                             lgb.log_evaluation(0)])
    else:
        model.fit(X, y, categorical_feature=cat_cols)
    model.levels_ = levels
    return model, levels


def predict_lgbm(model, df, num_cols, cat_cols, levels):
    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str), categories=levels[c])
    return model.predict_proba(X)[:, 1]
