# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from binning import Binner, chi2_merge, woe_iv


def test_woe_iv_sign_and_value():
    # 10% 好客户落在该箱，20% 坏客户落在该箱 → WOE 应为负、IV 为正
    woe, iv = woe_iv(good=10, bad=20, tot_good=100, tot_bad=100)
    assert woe == pytest.approx(np.log(0.1 / 0.2))
    assert iv > 0
    # 反过来，好客户占比更高 → WOE 为正
    woe2, _ = woe_iv(good=20, bad=10, tot_good=100, tot_bad=100)
    assert woe2 > 0
    assert woe2 == pytest.approx(-woe)


def test_woe_iv_handles_zero_safely():
    woe, iv = woe_iv(0, 0, 100, 100)
    assert np.isfinite(woe) and np.isfinite(iv)


def test_chi2_merge_respects_max_bins():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(x * 1.5)))).astype(int)
    kind, edges = chi2_merge(pd.Series(x), pd.Series(y), max_bins=5, min_share=0.05)
    assert kind == "num"
    assert len(edges) - 1 <= 5
    assert np.all(np.diff(edges) > 0)


def test_chi2_merge_constant_column():
    kind, edges = chi2_merge(pd.Series([1.0] * 500), pd.Series([0] * 500), max_bins=5)
    assert kind == "const" and edges is None


def test_binner_transform_shape_and_no_nan():
    rng = np.random.default_rng(1)
    n = 4000
    x1 = rng.normal(size=n)
    x2 = rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1])
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * x1 + (x2 == "c") * 1.0)))).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2})

    bn = Binner(["x1"], ["x2"]).fit(df, y)
    out = bn.transform(df)
    assert out.shape == (n, len(bn.selected_))
    assert not out.isna().any().any()

    # 训练/预测口径一致：同一份数据两次 transform 必须完全相等
    pd.testing.assert_frame_equal(out, bn.transform(df))


def test_binner_unseen_category_falls_back():
    rng = np.random.default_rng(2)
    n = 2000
    df = pd.DataFrame({"x1": rng.normal(size=n),
                       "x2": rng.choice(["a", "b"], n)})
    y = (rng.random(n) < 0.3).astype(int)
    bn = Binner(["x1"], ["x2"]).fit(df, y)

    new = pd.DataFrame({"x1": [0.0, 1.0], "x2": ["never_seen", "a"]})
    out = bn.transform(new)
    assert not out.isna().any().any()
