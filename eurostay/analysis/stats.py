"""Statistics helpers. Each function takes a DataFrame and returns numbers or a table.

Three ideas run through this file:

1. MEDIAN vs MEAN. Prices are "skewed": a few very expensive listings pull the
   mean up. The median (middle value) describes a typical listing better.

2. STATISTICAL SIGNIFICANCE (p-value). "Is this difference real, or could it
   be random noise?" A small p-value (< 0.05) says noise is an unlikely
   explanation. When we run many tests at once (one per city), some will look
   significant by luck, so we also apply the Bonferroni correction:
   divide 0.05 by the number of tests.

3. EFFECT SIZE. With 515k reviews, even a tiny difference becomes
   "significant". Effect size answers the more useful question:
   "Is the difference big enough to matter?"
"""
from __future__ import annotations

import pandas as pd
from scipy import stats


def iqr_outliers(series: pd.Series) -> dict:
    """Count values far above or below the typical range (Tukey's 1.5 x IQR rule).

    IQR = Q3 - Q1 = the range covered by the middle 50% of values.
    Anything above Q3 + 1.5*IQR or below Q1 - 1.5*IQR is called an outlier.
    """
    s = series.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_outlier = (s < low) | (s > high)
    return {
        "q1": float(q1),
        "median": float(s.median()),
        "q3": float(q3),
        "upper_fence": float(high),
        "outliers": int(is_outlier.sum()),
        "outlier_pct": round(100 * float(is_outlier.mean()), 1),
        "max": float(s.max()),
    }


def weekend_premium(airbnb: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Per city: are weekend prices different from weekday prices?

    Uses the Mann-Whitney U test, which compares two groups without assuming
    the values follow a normal (bell-shaped) distribution. Prices don't.
    """
    cities = sorted(airbnb["city"].unique())
    bonferroni_alpha = alpha / len(cities)
    rows = []
    for city in cities:
        g = airbnb[airbnb["city"] == city]
        weekday = g.loc[g["day_type"] == "weekday", "price_eur"]
        weekend = g.loc[g["day_type"] == "weekend", "price_eur"]
        p_value = stats.mannwhitneyu(weekend, weekday, alternative="two-sided").pvalue
        rows.append(
            {
                "city": city,
                "median_weekday": round(weekday.median(), 1),
                "median_weekend": round(weekend.median(), 1),
                "premium_pct": round((weekend.median() / weekday.median() - 1) * 100, 1),
                "p_value": p_value,
                "significant": p_value < bonferroni_alpha,
            }
        )
    return pd.DataFrame(rows).sort_values("premium_pct", ascending=False, ignore_index=True)


def group_score_gaps(df: pd.DataFrame, group_col: str, value_col: str, min_n: int) -> pd.DataFrame:
    """How far each group's average is from the overall average.

    cohens_d = gap / overall standard deviation. Rough guide:
    |d| < 0.2 is a small effect, about 0.5 medium, 0.8 or more large.
    Groups with fewer than min_n rows are left out (too few to trust).
    """
    overall_mean = df[value_col].mean()
    overall_std = df[value_col].std()
    table = (
        df.groupby(group_col)[value_col]
        .agg(n="count", mean="mean")
        .query("n >= @min_n")
        .reset_index()
    )
    table["gap"] = table["mean"] - overall_mean
    table["cohens_d"] = table["gap"] / overall_std
    return table.round({"mean": 2, "gap": 2, "cohens_d": 2}).sort_values("gap", ignore_index=True)


def kruskal_test(df: pd.DataFrame, group_col: str, value_col: str) -> dict:
    """Do 3+ groups differ? (Kruskal-Wallis: Mann-Whitney extended to many groups.)

    epsilon_squared is the effect size: the share of the variation in value_col
    explained by the groups (0 = none, 1 = all). Below ~0.01 is negligible.
    """
    groups = [g[value_col].to_numpy() for _, g in df.groupby(group_col)]
    h, p_value = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return {"groups": len(groups), "H": round(float(h), 1), "p_value": float(p_value),
            "epsilon_squared": round(float(h) / (n - 1), 4)}


def spearman(df: pd.DataFrame, x: str, y: str) -> dict:
    """Spearman correlation: do y values tend to rise/fall when x rises?

    Works on ranks, so it handles skewed data and non-straight relationships.
    rho runs from -1 (perfect opposite) through 0 (no relation) to +1.
    """
    clean = df[[x, y]].dropna()
    rho, p_value = stats.spearmanr(clean[x], clean[y])
    return {"rho": round(float(rho), 3), "p_value": float(p_value), "n": len(clean)}


def binned_median(df: pd.DataFrame, x: str, y: str, edges: list[float]) -> pd.DataFrame:
    """Median of y inside ranges ("bins") of x, e.g. price per distance band."""
    labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:], strict=False)]
    bins = pd.cut(df[x], bins=edges, labels=labels, include_lowest=True)
    return (
        df.groupby(bins, observed=False)[y]
        .agg(median="median", n="count")
        .reset_index()
        .rename(columns={x: "bin"})
    )
