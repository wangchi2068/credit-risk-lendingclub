# -*- coding: utf-8 -*-
"""装配线：把数据、分箱、评分卡、规则串成一套可复用的对象。

下游分析都通过 build() 拿同一套结果，保证口径一致、不重复训练。
经济性计算在 economics.py，这里只做再导出。
"""
import numpy as np
import pandas as pd

import config as C
import data as D
import metrics as M
import policy as R
from binning import Binner
from economics import econ, expected_econ, gini, sweep, _paths
from scorecard import Scorecard, fit_lgbm, fit_lr, predict_lgbm, scorecard_table

_CACHE = {}

__all__ = ["build", "econ", "expected_econ", "gini", "sweep", "_paths"]

def build(force=False):
    if _CACHE and not force:
        return _CACHE

    raw = D.load_raw()                      # 原始（含未成熟样本，账龄分析要用）
    df, meta = D.clean(raw)
    tr, va, te = D.split(df)

    # --- 规则层
    hits = {k: R.apply_rules(d) for k, d in (("tr", tr), ("va", va), ("te", te))}
    rule_summary, rule_per = R.evaluate_rules(te, hits["te"])

    # --- 分箱 + 评分卡
    num_cols = [c for c in D.NUM_COLS if c in tr.columns]
    cat_cols = [c for c in D.CAT_COLS if c in tr.columns]
    bn = Binner(num_cols, cat_cols, max_bins=5, min_share=0.05,
                min_iv=0.02, max_iv=0.6).fit(tr, tr["bad"])
    Xtr, Xva, Xte = bn.transform(tr), bn.transform(va), bn.transform(te)
    lr = fit_lr(Xtr, tr["bad"].values)
    sc_tbl, sc = scorecard_table(bn, lr)
    pd_lr = {k: lr.predict_proba(X)[:, 1]
             for k, X in (("tr", Xtr), ("va", Xva), ("te", Xte))}

    def lr_score(X):
        logit = lr.intercept_[0] + X.values @ lr.coef_[0]
        return sc.score(logit)

    s = {"tr": lr_score(Xtr), "va": lr_score(Xva), "te": lr_score(Xte)}

    # --- LightGBM（验证集早停）
    lgbm, cats = fit_lgbm(tr, tr["bad"].values, num_cols, cat_cols,
                          valid=(va, va["bad"].values))
    p = {k: predict_lgbm(lgbm, d, num_cols, cat_cols, cats)
         for k, d in (("tr", tr), ("va", va), ("te", te))}

    # --- 统一加上打分与期限列
    for k, d in (("tr", tr), ("va", va), ("te", te)):
        d["score"] = s[k]
        d["p_lgbm"] = p[k]
        d["pd_lr"] = pd_lr[k]
        d["term_m"] = d["term"].str.extract(r"(\d+)").astype(float).fillna(36)
        d["grade_letter"] = pd.cut(d["pd_lr"],
                                   bins=[0] + [b for _, b in C.GRADE_BANDS[:-1]] + [1.0],
                                   labels=[n for n, _ in C.GRADE_BANDS])

    _CACHE.update(dict(
        raw=raw, meta=meta, df=df, tr=tr, va=va, te=te,
        num_cols=num_cols, cat_cols=cat_cols, hits=hits,
        rule_summary=rule_summary, rule_per=rule_per,
        bn=bn, lr=lr, sc=sc, sc_tbl=sc_tbl, iv_df=bn.iv_summary(),
        lgbm=lgbm, cats=cats, Xtr=Xtr, Xva=Xva, Xte=Xte,
        s=s, p=p, pd_lr=pd_lr,
    ))
    return _CACHE


