# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

import config as C
from core import _paths, econ
from scorecard import Scorecard


def test_scorecard_pdo_property():
    """赔率翻倍，分数应恰好下降 PDO。"""
    sc = Scorecard()
    odds_ratio = 10.0
    logit1 = np.log(1 / odds_ratio)          # 坏:好 = 1:10
    logit2 = np.log(1 / (2 * odds_ratio))    # 赔率翻倍（更好）
    assert sc.score(logit2) - sc.score(logit1) == pytest.approx(C.PDO, abs=1e-6)


def test_scorecard_reference_point():
    """好:坏 = 20:1 时，分数应等于基准分 600。"""
    sc = Scorecard()
    logit = np.log(1 / C.BASE_ODDS)
    assert sc.score(logit) == pytest.approx(C.BASE_SCORE, abs=1e-6)


def test_amortization_paths_end_at_zero():
    intr, bal, n = _paths([10000.0], [12.0], [36], 0.4)
    assert bal[0, -1] == pytest.approx(0, abs=1.0)
    # 3 年 12% 等额本息的利息约为本金的 19%~20%
    assert 0.17 < intr.sum() / 10000 < 0.22


def _mk(n=500, bad=0.15, rate=13.0, term=36, amt=10000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "loan_amnt": np.full(n, float(amt)),
        "int_rate": np.full(n, rate),
        "term_m": np.full(n, float(term)),
        "bad": (rng.random(n) < bad).astype(int),
    })


def test_econ_no_bad_has_no_loss():
    d = _mk(bad=0.0)
    e = econ(d, lgd=0.8)
    assert e["坏账率"] == 0.0
    assert e["每笔净收益元"] > 0


def test_econ_monotone_in_lgd():
    d = _mk(bad=0.3)
    lo = econ(d, lgd=0.6)["放款收益率"]
    hi = econ(d, lgd=0.9)["放款收益率"]
    assert lo > hi


def test_econ_prepayment_reduces_profit():
    d = _mk(bad=0.0)
    no_prepay = econ(d, prepay=0.0)["每笔净收益元"]
    with_prepay = econ(d, prepay=0.40)["每笔净收益元"]
    assert no_prepay > with_prepay


def test_econ_empty_frame():
    e = econ(_mk(bad=0.2).iloc[:0])
    assert e["笔数"] == 0
