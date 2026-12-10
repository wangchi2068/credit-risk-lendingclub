# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from policy import apply_rules, evaluate_rules


def _frame():
    return pd.DataFrame({
        "pub_rec": [0, 0, 1, 0],
        "pub_rec_bankruptcies": [0, 0, 0, 1],
        "inq_last_6mths": [0, 3, 1, 0],
        "purpose": ["car", "small_business", "car", "car"],
        "dti": [10, 25, 5, 5],
        "lti": [0.1, 0.2, 0.6, 0.1],
        "revol_util": [10, 20, 30, 95],
        "bad": [0, 1, 0, 1],
    })


def test_rules_flag_expected_rows():
    d = _frame()
    hits = apply_rules(d)
    # 行 0 全部合规
    assert not hits.loc[0, "REJECT"]
    # 行 1：多头查询 + 小企业高 DTI
    assert hits.loc[1, "REJECT"] and hits.loc[1, "R2 多头查询"] and hits.loc[1, "R3 经营类高风险"]
    # 行 2：公共记录 + 额度收入比
    assert hits.loc[2, "REJECT"] and hits.loc[2, "R1 公共不良记录"] and hits.loc[2, "R4 额度收入比过高"]
    # 行 3：破产 + 循环额度占满
    assert hits.loc[3, "REJECT"] and hits.loc[3, "R5 循环额度占满"]


def test_evaluate_rules_metrics():
    d = _frame()
    hits = apply_rules(d)
    out, per = evaluate_rules(d, hits)
    assert out["规则拒绝率"] == 0.75
    assert out["坏账捕获率"] == 1.0          # 两个坏样本都被拒
    assert out["好客户误杀率"] == 0.5
    assert len(per) == 5
