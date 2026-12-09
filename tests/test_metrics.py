# -*- coding: utf-8 -*-
import numpy as np
import pytest

from metrics import auc, ks_stat, psi


def test_psi_identical_distributions_is_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    b = rng.normal(1.5, 1, 5000)
    assert psi(a, b) > 0.25


def test_ks_perfect_separation_is_one():
    y = np.array([0] * 100 + [1] * 100)
    score = np.concatenate([np.zeros(100), np.ones(100)])
    assert ks_stat(y, score) == pytest.approx(1.0)
    assert auc(y, score) == pytest.approx(1.0)


def test_auc_random_is_half():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 20000)
    s = rng.normal(size=20000)
    assert abs(auc(y, s) - 0.5) < 0.02
