"""Turn the airbnb_listings table into model inputs (X), target (y) and groups.

Key decisions (each one comes from the Step 2 analysis):

1. TARGET = log(price). Prices are very skewed (skewness 21). On the log scale a
   €50 error on a €100 room and a €500 error on a €1,000 flat count about the
   same (both ~10-50% off), so a few luxury flats don't dominate training.

2. CITY is a feature, because price levels differ 3.6x between cities and the
   distance effect only appears within a city (Simpson's paradox).

3. GROUPS = one id per physical listing. 76% of rows are the same flat listed
   in both the weekday and weekend file. Both copies must always land on the
   same side of a train/test split, otherwise we leak the answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "log_price"

CATEGORICAL = ["city", "day_type", "room_type"]
NUMERIC = [
    "person_capacity",
    "bedrooms",
    "dist_centre_km",
    "metro_dist_km",
    "attr_index_norm",     # attractions nearby (0-100 within each city)
    "rest_index_norm",     # restaurants nearby (0-100 within each city)
    "cleanliness_rating",
    "guest_satisfaction",
    "lat",
    "lng",
]
BOOLEAN = ["host_is_superhost", "multi", "biz"]
FEATURES = CATEGORICAL + NUMERIC + BOOLEAN

# Columns that identify one physical listing (the dataset has no listing id).
LISTING_KEY = ["city", "lat", "lng", "room_type", "person_capacity", "bedrooms"]


def listing_groups(df: pd.DataFrame) -> np.ndarray:
    """Give every physical listing a number; weekday + weekend copies share it."""
    return df.groupby(LISTING_KEY, sort=False, dropna=False).ngroup().to_numpy()


def build_dataset(airbnb: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Return X (features), y (log price) and groups (listing ids)."""
    df = airbnb.dropna(subset=["price_eur"]).reset_index(drop=True)
    X = df[FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = X[col].astype("category")
    for col in BOOLEAN:
        X[col] = X[col].astype(int)
    y = np.log(df["price_eur"]).rename(TARGET)
    return X, y, listing_groups(df)
