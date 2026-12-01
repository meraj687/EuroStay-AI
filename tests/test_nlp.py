"""Tests for the NLP code: time split, aspect patterns and the classifier workflow."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from eurostay.nlp import aspects
from eurostay.nlp.classifier import best_f1_threshold, predict_bad_review, run
from eurostay.nlp.text import add_label, time_split
from eurostay.schema import hotels, metadata


def test_time_split_has_no_overlap_and_keeps_order():
    df = pd.DataFrame({"review_date": pd.to_datetime(["2016-01-01", "2016-12-01", "2017-03-01"])})
    train, valid, test = time_split(df)
    assert (len(train), len(valid), len(test)) == (1, 1, 1)
    assert train["review_date"].max() < valid["review_date"].min() < test["review_date"].min()


def test_label_threshold():
    df = add_label(pd.DataFrame({"reviewer_score": [4.9, 5.0, 9.6]}))
    assert df["is_bad"].tolist() == [1, 0, 0]


@pytest.mark.parametrize(
    "sentence, box, expected",
    [
        ("Yet everything is clean", "neg", False),          # praise inside the complaint box
        ("Room wasn t clean", "neg", True),                 # negated (apostrophes removed in data)
        ("The carpet was dirty and smelly", "neg", True),
        ("Spotlessly clean room", "pos", True),             # praise box keeps the general pattern
    ],
)
def test_cleanliness_patterns(sentence, box, expected):
    assert ("cleanliness" in aspects.find_aspects(sentence, box)) is expected


def test_other_aspects():
    assert set(aspects.find_aspects("Very noisy room and the wifi kept dropping", "neg")) == {"noise", "wifi"}
    assert aspects.find_aspects("Nothing", "neg") == []


def test_best_f1_threshold_separates_perfect_scores():
    t = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert 0.2 < t <= 0.8


def _fake_reviews(n_per_month: int = 60) -> pd.DataFrame:
    """Two years of reviews; bad ones complain about dirt and rude staff."""
    rng = np.random.default_rng(0)
    rows = []
    for month in pd.date_range("2015-09-01", "2017-07-01", freq="MS"):
        for i in range(n_per_month):
            bad = rng.random() < 0.15
            rows.append({
                "review_id": len(rows), "hotel_id": 1 + i % 3, "city": "Paris", "review_date": month,
                "reviewer_score": 3.0 if bad else 9.0,
                "negative_review": rng.choice(["Dirty room and rude staff", "Filthy bathroom awful service"])
                if bad else rng.choice(["Nothing", "Breakfast a bit pricey", ""]),
                "positive_review": rng.choice(["Nothing", "Location"]) if bad
                else rng.choice(["Lovely staff great location", "Clean comfortable room"]),
            })
    return add_label(pd.DataFrame(rows))


def test_classifier_end_to_end(tmp_path):
    result = run(_fake_reviews(), tmp_path / "models", tmp_path / "reports",
                 transformer_sample=0, min_df=1)
    tfidf = result["results"][-1]
    assert tfidf["pr_auc"] > 0.95                     # the fake data is easy to separate
    assert (tmp_path / "reports" / "bad_review_report.md").exists()

    model_path = tmp_path / "models" / "bad_review_classifier.joblib"
    assert predict_bad_review("Nothing", "Dirty room and rude staff", model_path)["is_bad"] is True
    assert predict_bad_review("Lovely staff great location", "Nothing", model_path)["is_bad"] is False


def test_aspects_end_to_end(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    with engine.begin() as conn:
        metadata.create_all(conn, tables=[hotels])
    reviews = _fake_reviews(n_per_month=10)
    result = aspects.run(reviews, engine, tmp_path / "reports")

    overall = result["overall"].set_index("aspect")
    assert overall.loc["cleanliness", "complaint_pct"] > 0
    assert overall.loc["cleanliness", "score_drop"] < 0  # complaints come with lower scores
    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM hotel_aspects")).scalar_one()
    assert n == 3 * len(aspects.ASPECTS)               # 3 hotels x 11 aspects
