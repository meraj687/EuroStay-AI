"""Unit tests: each cleaning rule is checked on its own."""
from pathlib import Path

from eurostay.cleaning import (
    clean_airbnb,
    clean_hotel_reviews,
    extract_city_country,
    parse_airbnb_filename,
    parse_tags,
    to_snake_case,
)
from tests.conftest import TAGS_LEISURE


def test_to_snake_case():
    assert to_snake_case("Reviewer_Score") == "reviewer_score"
    assert to_snake_case("realSum") == "real_sum"
    assert to_snake_case("Unnamed: 0") == "unnamed_0"


def test_extract_city_country():
    assert extract_city_country("Damrak 1 1012 LG Amsterdam Netherlands") == ("Amsterdam", "Netherlands")
    assert extract_city_country("1 Kings Road London SW3 United Kingdom") == ("London", "United Kingdom")
    assert extract_city_country("Unknown place") == (None, None)


def test_parse_tags():
    tags = parse_tags(TAGS_LEISURE)
    assert tags["trip_type"] == "Leisure trip"
    assert tags["traveler_type"] == "Couple"
    assert tags["room_type"] == "Duplex Double Room"
    assert tags["nights"] == 6
    assert tags["from_mobile"] is True


def test_parse_tags_handles_broken_input():
    assert parse_tags("not a list")["tags"] == ""


def test_clean_hotel_reviews(raw_hotel_reviews):
    hotels, reviews, report = clean_hotel_reviews(raw_hotel_reviews)

    assert report["duplicates_removed"] == 1
    assert report["invalid_rows_removed"] == 2      # unknown city + bad date
    assert len(hotels) == 2                         # Arena (Amsterdam) + Vienna
    assert len(reviews) == 3
    assert set(hotels["city"]) == {"Amsterdam", "Vienna"}

    # Every review points to an existing hotel.
    assert reviews["hotel_id"].isin(hotels["hotel_id"]).all()

    # "No Positive" / "No Negative" placeholders become empty (None).
    angry = reviews[reviews["reviewer_score"] == 2.9].iloc[0]
    assert angry["positive_review"] is None
    assert angry["negative_review"] == "I am so angry"

    # Nationality is trimmed; a blank nationality becomes None.
    assert "Germany" in set(reviews["reviewer_nationality"])
    assert reviews["reviewer_nationality"].isna().sum() == 1


def test_parse_airbnb_filename():
    assert parse_airbnb_filename(Path("berlin_weekends.csv")) == ("Berlin", "weekend")
    assert parse_airbnb_filename(Path("Paris_weekdays.csv")) == ("Paris", "weekday")
    assert parse_airbnb_filename(Path("readme.csv")) is None


def test_clean_airbnb(raw_airbnb):
    df, report = clean_airbnb(raw_airbnb, "Berlin", "weekday")

    assert report["invalid_rows_removed"] == 1      # price 0 removed
    assert len(df) == 2
    assert "price_eur" in df.columns and "real_sum" not in df.columns
    assert "unnamed_0" not in df.columns
    assert df["room_private"].tolist() == [True, False]
    assert df["multi"].tolist() == [True, False]
    assert df["person_capacity"].tolist() == [2, 6]
    assert (df["city"] == "Berlin").all()
