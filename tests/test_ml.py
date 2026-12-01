"""Tests for the ML code, using a small synthetic Airbnb dataset with known structure."""
import json

import numpy as np
import pandas as pd
import pytest

from eurostay.ml.features import build_dataset
from eurostay.ml.models import BaselineMedian, price_metrics
from eurostay.ml.predict import EXAMPLE, predict_prices
from eurostay.ml.train import run_training


@pytest.fixture
def synthetic_airbnb() -> pd.DataFrame:
    """600 rows = 300 flats x (weekday, weekend), like the real data.

    Price rule: city base price, lower further from the centre, higher for whole flats.
    """
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        city = ["Berlin", "Paris", "Athens"][i % 3]
        dist = rng.uniform(0, 10)
        room = rng.choice(["Entire home/apt", "Private room"])
        base = {"Berlin": 200, "Paris": 320, "Athens": 130}[city]
        price = base * (1.5 if room == "Entire home/apt" else 1.0) * np.exp(-0.06 * dist)
        flat = {"city": city, "room_type": room, "person_capacity": 2 + i % 3, "bedrooms": 1,
                "dist_centre_km": dist, "metro_dist_km": dist / 5, "attr_index_norm": 10.0,
                "rest_index_norm": 20.0, "cleanliness_rating": 9.0, "guest_satisfaction": 90.0,
                "lat": 50 + i * 0.001, "lng": 10 + i * 0.001, "host_is_superhost": bool(i % 2),
                "multi": False, "biz": False}
        for day in ("weekday", "weekend"):
            rows.append({**flat, "day_type": day, "price_eur": price * rng.uniform(0.95, 1.05)})
    return pd.DataFrame(rows)


def test_weekday_and_weekend_copies_share_a_group(synthetic_airbnb):
    X, y, groups = build_dataset(synthetic_airbnb)
    assert len(np.unique(groups)) == 300            # 300 flats, 600 rows
    assert np.allclose(np.exp(y), synthetic_airbnb["price_eur"])
    assert str(X["city"].dtype) == "category"


def test_baseline_falls_back_for_unseen_combination():
    X = pd.DataFrame({"city": ["A", "A", "B"], "room_type": ["x", "x", "y"], "day_type": ["d"] * 3})
    model = BaselineMedian().fit(X, [1.0, 3.0, 10.0])
    unseen = pd.DataFrame({"city": ["A", "Z"], "room_type": ["new", "x"], "day_type": ["d", "d"]})
    assert model.predict(unseen).tolist() == [2.0, 3.0]  # city median, then global median


def test_price_metrics_on_perfect_prediction():
    y = np.log([100.0, 200.0])
    m = price_metrics(y, y)
    assert m["mae_eur"] == 0 and m["within_20pct"] == 100 and m["r2_log"] == 1


def test_training_end_to_end(synthetic_airbnb, tmp_path):
    result = run_training(synthetic_airbnb, tmp_path / "models", tmp_path / "reports",
                          n_iter=2, folds=3, leakage_demo=False)  # demo is slow; skip in tests

    # The model learns the price rule much better than the simple baseline.
    assert result["test_metrics"]["mae_eur"] < result["baseline_test_metrics"]["mae_eur"]
    assert result["test_metrics"]["r2_log"] > 0.8

    # Everything is saved.
    for name in ["models/price_model.joblib", "models/price_model.json",
                 "reports/price_model_report.md", "reports/experiments.jsonl",
                 "reports/figures/03_feature_importance.png"]:
        assert (tmp_path / name).exists(), name
    meta = json.loads((tmp_path / "models/price_model.json").read_text())
    assert meta["categories"]["city"] == ["Athens", "Berlin", "Paris"]

    # Predictions through the public function, using the saved files.
    model_path = tmp_path / "models/price_model.joblib"
    near, far = predict_prices([EXAMPLE, {**EXAMPLE, "dist_centre_km": 9.0}], model_path=model_path)
    assert near > far > 0                           # further from the centre = cheaper

    with pytest.raises(ValueError, match="unknown city"):
        predict_prices([{**EXAMPLE, "city": "Atlantis"}], model_path=model_path)
    with pytest.raises(ValueError, match="missing features"):
        predict_prices([{"city": "Berlin"}], model_path=model_path)
