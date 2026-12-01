"""Use the trained model to price listings.

    python -m eurostay.ml.predict

This is the function the API (Step 6) and the chatbot (Step 5) will call.

SECURITY NOTE: joblib/pickle files can run code when they are loaded. Only
ever load model files you created yourself; never one a user uploaded.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from eurostay.config import PROJECT_ROOT
from eurostay.ml.features import BOOLEAN, CATEGORICAL, FEATURES

MODEL_PATH = PROJECT_ROOT / "models" / "price_model.joblib"


@lru_cache(maxsize=2)  # load from disk once, then reuse
def load_model(path: Path = MODEL_PATH) -> tuple[object, dict]:
    """Return (model, metadata). The metadata JSON sits next to the model file."""
    import joblib

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python -m eurostay.ml.train")
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return joblib.load(path), metadata


def to_frame(listings: list[dict], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Check the input and shape it exactly like the training data.

    Rejecting bad input with a clear message is better than silently returning
    a nonsense price (e.g. for a city the model has never seen).
    """
    for i, item in enumerate(listings):
        missing = [f for f in FEATURES if f not in item]
        if missing:
            raise ValueError(f"Listing {i}: missing features {missing}")
        for col in CATEGORICAL:
            if item[col] not in categories[col]:
                raise ValueError(f"Listing {i}: unknown {col} {item[col]!r}; allowed: {categories[col]}")

    X = pd.DataFrame(listings)[FEATURES]
    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=categories[col])  # same categories as training
    for col in BOOLEAN:
        X[col] = X[col].astype(int)
    return X


def predict_prices(listings: list[dict], model_path: Path = MODEL_PATH) -> list[float]:
    """Predicted price in EUR for each listing."""
    model, metadata = load_model(model_path)
    X = to_frame(listings, metadata["categories"])
    return np.round(np.exp(model.predict(X)), 2).tolist()  # model predicts log(price)


EXAMPLE = {
    "city": "Berlin", "day_type": "weekend", "room_type": "Entire home/apt",
    "person_capacity": 4, "bedrooms": 2, "dist_centre_km": 2.0, "metro_dist_km": 0.4,
    "attr_index_norm": 15.0, "rest_index_norm": 30.0, "cleanliness_rating": 10,
    "guest_satisfaction": 95, "lat": 52.52, "lng": 13.40,
    "host_is_superhost": True, "multi": False, "biz": False,
}

if __name__ == "__main__":
    print("Example listing:", EXAMPLE)
    print(f"Predicted price: €{predict_prices([EXAMPLE])[0]:,.2f}")
    # Location features move together: a flat 9 km out also has different
    # coordinates and fewer attractions/restaurants nearby. Changing only
    # dist_centre_km would describe a place that doesn't exist.
    far = {**EXAMPLE, "dist_centre_km": 9.0, "metro_dist_km": 1.5, "lat": 52.52, "lng": 13.53,
           "attr_index_norm": 3.0, "rest_index_norm": 5.0}
    print(f"Same flat 9 km east of the centre: €{predict_prices([far])[0]:,.2f}")
