"""The models we compare, from simplest to most powerful.

Always start with a BASELINE. If a complex model can't beat "the median price
of similar listings in the same city", it isn't worth deploying.

1. BaselineMedian   - no learning: median price per (city, room type, day type)
2. Ridge regression - a straight-line model on one-hot-encoded categories
3. Gradient boosting - hundreds of small decision trees, each fixing the
                       previous trees' mistakes; captures non-linear effects
                       (e.g. "distance matters more in London than in Athens")
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eurostay.ml.features import BOOLEAN, CATEGORICAL, NUMERIC


class BaselineMedian(BaseEstimator, RegressorMixin):
    """Predict the median log-price of the most specific matching group.

    Falls back to coarser groups when a combination wasn't seen in training:
    (city, room_type, day_type) -> (city) -> everything.
    """

    def __init__(self, keys: tuple[str, ...] = ("city", "room_type", "day_type")):
        self.keys = keys

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        keys = list(self.keys)
        self.group_median_ = y.groupby([X[k].astype(str) for k in keys]).median().to_dict()
        self.city_median_ = y.groupby(X["city"].astype(str)).median().to_dict()
        self.global_median_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = []
        for row in X[list(self.keys)].astype(str).itertuples(index=False):
            value = self.group_median_.get(tuple(row))
            if value is None:
                value = self.city_median_.get(row[0], self.global_median_)
            out.append(value)
        return np.array(out)


def make_ridge(alpha: float = 1.0) -> Pipeline:
    """Linear model. Needs preprocessing:
    - categories -> one-hot columns (city_Paris = 1/0, ...)
    - numbers -> fill gaps with the median, then scale to mean 0, std 1
      (Ridge penalises big coefficients, so features must be on the same scale)
    """
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("bool", "passthrough", BOOLEAN),
        ]
    )
    return Pipeline([("pre", pre), ("model", Ridge(alpha=alpha))])


def make_gbm(**params) -> HistGradientBoostingRegressor:
    """Gradient-boosted trees. No scaling or one-hot needed:
    trees split on thresholds, handle missing values, and read pandas
    'category' columns directly (categorical_features="from_dtype").

    early_stopping is off on purpose: it would carve a RANDOM validation set out
    of the training data, which would mix weekday/weekend copies of the same
    listing (the leakage we avoid everywhere else).
    """
    defaults = dict(categorical_features="from_dtype", early_stopping=False, random_state=42)
    return HistGradientBoostingRegressor(**{**defaults, **params})


# ---------------------------------------------------------------------------
# Metrics. The model works in log-euros; people care about euros.
# ---------------------------------------------------------------------------

def to_euros(log_values) -> np.ndarray:
    return np.exp(np.asarray(log_values))


def euro_mae(y_true_log, y_pred_log) -> float:
    """Mean absolute error in euros: 'on average we are off by €X'."""
    return float(mean_absolute_error(to_euros(y_true_log), to_euros(y_pred_log)))


def price_metrics(y_true_log, y_pred_log) -> dict:
    true, pred = to_euros(y_true_log), to_euros(y_pred_log)
    pct_error = np.abs(pred - true) / true * 100
    return {
        "mae_eur": round(float(np.mean(np.abs(pred - true))), 1),
        "median_abs_pct_error": round(float(np.median(pct_error)), 1),
        "within_20pct": round(float(np.mean(pct_error <= 20) * 100), 1),
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 3),
    }
