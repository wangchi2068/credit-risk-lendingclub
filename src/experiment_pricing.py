# -*- coding: utf-8 -*-
"""对照实验：把 grade / int_rate 这类"定价结果"放回模型，看指标虚高多少。

结论：AUC 从 0.678 抬到 0.72+，但这是循环论证——用平台自己的风险定价去预测风险。
真正可用的模型必须只用"申请时点可知"的字段。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as D
import metrics as M
from binning import Binner
from scorecard import fit_lr

df, _ = D.clean(D.load_raw())
tr, va, te = D.split(df)

num = [c for c in D.NUM_COLS if c in tr.columns]
cat = [c for c in D.CAT_COLS if c in tr.columns]

res = {}
for tag, pricing in [("仅申请字段（主模型）", False), ("加入 grade / int_rate（对照）", True)]:
    n2 = num + ["int_rate"] if pricing else num
    c2 = cat + ["grade"] if pricing else cat
    bn = Binner(n2, c2).fit(tr, tr["bad"])
    lr = fit_lr(bn.transform(tr), tr["bad"].values)
    Xte = bn.transform(te)
    logit = lr.intercept_[0] + Xte.values @ lr.coef_[0]
    res[tag] = dict(入模变量=len(bn.selected_),
                    AUC=round(M.auc(te["bad"], logit), 4),
                    KS=round(M.ks_stat(te["bad"], logit), 4))

for k, v in res.items():
    print(k, v)
