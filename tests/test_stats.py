"""Tests for the statistics helpers, using small data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from eurostay.analysis import stats as st


def test_iqr_outliers_finds_the_extreme_value():
    result = st.iqr_outliers(pd.Series([10, 11, 12, 13, 14, 15, 1000]))
    assert result["outliers"] == 1
    assert result["median"] == 13
    assert result["max"] == 1000


def test_weekend_premium_detects_a_real_difference():
    rng = np.random.default_rng(0)
    rows = []
    for city, weekend_boost in [("Expensive", 50), ("Same", 0)]:
        for day, extra in [("weekday", 0), ("weekend", weekend_boost)]:
            prices = rng.normal(200 + extra, 10, size=300)
            rows += [{"city": city, "day_type": day, "price_eur": p} for p in prices]
    result = st.weekend_premium(pd.DataFrame(rows)).set_index("city")

    assert result.loc["Expensive", "premium_pct"] == pytest.approx(25, abs=2)
    assert bool(result.loc["Expensive", "significant"]) is True
    assert bool(result.loc["Same", "significant"]) is False


def test_group_score_gaps():
    df = pd.DataFrame({"group": ["a"] * 3 + ["b"] * 3 + ["tiny"], "score": [8, 8, 8, 10, 10, 10, 9]})
    result = st.group_score_gaps(df, "group", "score", min_n=2).set_index("group")
    assert "tiny" not in result.index           # filtered out by min_n
    assert result.loc["a", "gap"] < 0 < result.loc["b", "gap"]


def test_spearman_perfect_negative():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [50, 40, 30, 20, 10]})
    assert st.spearman(df, "x", "y")["rho"] == -1.0


def test_kruskal_no_difference_gives_tiny_effect():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 500), "v": rng.normal(0, 1, 1500)})
    assert st.kruskal_test(df, "g", "v")["epsilon_squared"] < 0.01


def test_binned_median():
    df = pd.DataFrame({"km": [0.5, 0.7, 1.5, 2.5], "price": [100, 200, 50, 10]})
    result = st.binned_median(df, "km", "price", [0, 1, 2, 3])
    assert result["bin"].tolist() == ["0-1", "1-2", "2-3"]
    assert result["median"].tolist() == [150, 50, 10]
