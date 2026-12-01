"""Load review text, define the label, and split by time.

LABEL: a review is "bad" when reviewer_score < 5. About 4% of reviews, so
the classes are very IMBALANCED: a model that always says "not bad" is 96%
accurate and completely useless. That's why we never use accuracy here.

SPLIT BY TIME: train on older reviews, test on the newest ones. A deployed
model always predicts the future from the past, so the test should look
the same. A random split would let the model learn from reviews written after
the ones it is tested on.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, text

BAD_SCORE_THRESHOLD = 5.0

# Last ~6 months = test; the 3 months before = validation (for choosing the
# decision threshold); everything earlier = training.
VALID_START = "2016-11-01"
TEST_START = "2017-02-01"


def load_review_text(engine: Engine) -> pd.DataFrame:
    sql = text(
        """
        SELECT r.review_id, r.hotel_id, h.city, r.review_date, r.reviewer_score,
               COALESCE(r.positive_review, '') AS positive_review,
               COALESCE(r.negative_review, '') AS negative_review
        FROM hotel_reviews r JOIN hotels h USING (hotel_id)
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, parse_dates=["review_date"])
    return add_label(df)


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_bad"] = (df["reviewer_score"] < BAD_SCORE_THRESHOLD).astype(int)
    return df


def time_split(df: pd.DataFrame, valid_start: str = VALID_START, test_start: str = TEST_START):
    """Return (train, valid, test), ordered in time and not overlapping."""
    date = df["review_date"]
    train = df[date < valid_start]
    valid = df[(date >= valid_start) & (date < test_start)]
    test = df[date >= test_start]
    return train, valid, test
