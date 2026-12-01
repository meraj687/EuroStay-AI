"""Cleaning functions: raw Kaggle CSV -> tidy tables that match schema.py.

Every function here is "pure": it takes a DataFrame and returns a new one,
without touching files or the database. That makes each step easy to test
(see tests/test_cleaning.py).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def to_snake_case(name: str) -> str:
    """'Reviewer_Score' -> 'reviewer_score', 'realSum' -> 'real_sum'."""
    name = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name.strip())
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column a consistent snake_case name."""
    return df.rename(columns={c: to_snake_case(str(c)) for c in df.columns})


def to_bool(series: pd.Series) -> pd.Series:
    """Turn True/False, 'True'/'False', 1/0 and '1'/'0' into real booleans."""
    mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    return series.astype(str).str.strip().str.lower().map(mapping)


# ---------------------------------------------------------------------------
# Hotel reviews ("515K Hotel Reviews Data in Europe")
# ---------------------------------------------------------------------------

# Every hotel address ends with its country. The dataset covers exactly one
# city per country, so the country tells us the city.
COUNTRY_TO_CITY = {
    "United Kingdom": "London",
    "Netherlands": "Amsterdam",
    "France": "Paris",
    "Spain": "Barcelona",
    "Italy": "Milan",
    "Austria": "Vienna",
}

# Text the dataset uses when a reviewer left a field empty.
EMPTY_REVIEW_MARKERS = {"no negative", "no positive", "n a", "na", "none", ""}

TRIP_TYPES = {"Leisure trip", "Business trip"}
TRAVELER_TYPES = {
    "Couple",
    "Solo traveler",
    "Group",
    "Family with young children",
    "Family with older children",
    "Travelers with friends",
}


def extract_city_country(address: str) -> tuple[str | None, str | None]:
    """'... 1018 BG Amsterdam Netherlands' -> ('Amsterdam', 'Netherlands')."""
    address = (address or "").strip()
    for country, city in COUNTRY_TO_CITY.items():
        if address.endswith(country):
            return city, country
    return None, None


def parse_tags(raw: str) -> dict:
    """Split the Tags column into useful fields.

    Raw value looks like:
      "[' Leisure trip ', ' Couple ', ' Double Room ', ' Stayed 2 nights ',
        ' Submitted from a mobile device ']"
    """
    try:
        tags = [t.strip() for t in ast.literal_eval(raw)]  # safe: only reads Python literals
    except (ValueError, SyntaxError, TypeError):
        tags = []

    result = {
        "trip_type": None,
        "traveler_type": None,
        "room_type": None,
        "nights": None,
        "from_mobile": False,
        "tags": "|".join(tags),
    }
    for tag in tags:
        nights = re.fullmatch(r"Stayed (\d+) nights?", tag)
        if tag in TRIP_TYPES:
            result["trip_type"] = tag
        elif tag in TRAVELER_TYPES:
            result["traveler_type"] = tag
        elif nights:
            result["nights"] = int(nights.group(1))
        elif tag == "Submitted from a mobile device":
            result["from_mobile"] = True
        elif tag.startswith("With a pet"):
            continue
        elif result["room_type"] is None:
            result["room_type"] = tag  # what's left is the room description
    return result


def clean_review_text(series: pd.Series) -> pd.Series:
    """Strip spaces and turn placeholders like 'No Negative' into empty values."""
    text = series.fillna("").astype(str).str.strip()
    is_empty = text.str.lower().isin(EMPTY_REVIEW_MARKERS)
    return text.mask(is_empty, None)


def clean_hotel_reviews(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (hotels, reviews, report).

    report counts what was removed and why, so data quality is visible
    instead of hidden.
    """
    report = {"rows_read": len(raw)}
    df = normalise_columns(raw)

    # 1. Exact duplicate rows: the same review scraped twice.
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # 2. Tidy text columns.
    for col in ["hotel_name", "hotel_address", "reviewer_nationality"]:
        df[col] = df[col].astype(str).str.strip()
    df["reviewer_nationality"] = df["reviewer_nationality"].replace({"": None, "nan": None})
    df["positive_review"] = clean_review_text(df["positive_review"])
    df["negative_review"] = clean_review_text(df["negative_review"])

    # 3. Dates are written month/day/year, e.g. 8/3/2017.
    df["review_date"] = pd.to_datetime(df["review_date"], format="%m/%d/%Y", errors="coerce").dt.date

    # 4. City and country from the address.
    city_country = df["hotel_address"].map(extract_city_country)
    df["city"] = city_country.str[0]
    df["country"] = city_country.str[1]

    # 5. Remove rows that are unusable: bad date, unknown city or a score outside 0-10.
    df["reviewer_score"] = pd.to_numeric(df["reviewer_score"], errors="coerce")
    invalid = (
        df["review_date"].isna()
        | df["city"].isna()
        | ~df["reviewer_score"].between(0, 10)
    )
    report["invalid_rows_removed"] = int(invalid.sum())
    df = df[~invalid].copy()

    # 6. Build the hotels table: one row per (name, address), with a numeric id.
    hotels = (
        df.groupby(["hotel_name", "hotel_address"], as_index=False)
        .agg(
            city=("city", "first"),
            country=("country", "first"),
            lat=("lat", "first"),
            lng=("lng", "first"),
            average_score=("average_score", "first"),
            total_reviews=("total_number_of_reviews", "first"),
            additional_scoring=("additional_number_of_scoring", "first"),
        )
        .rename(columns={"hotel_address": "address"})
    )
    hotels.insert(0, "hotel_id", range(1, len(hotels) + 1))

    # 7. Link every review to its hotel_id instead of repeating hotel details.
    df = df.merge(
        hotels[["hotel_id", "hotel_name", "address"]],
        left_on=["hotel_name", "hotel_address"],
        right_on=["hotel_name", "address"],
        how="left",
    )

    # 8. Expand Tags into separate columns.
    tags = pd.DataFrame(df["tags"].map(parse_tags).tolist(), index=df.index)
    df = df.drop(columns=["tags"]).join(tags)

    reviews = df.rename(
        columns={
            "review_total_positive_word_counts": "positive_word_count",
            "review_total_negative_word_counts": "negative_word_count",
            "total_number_of_reviews_reviewer_has_given": "reviewer_total_reviews",
        }
    )[
        [
            "hotel_id", "review_date", "reviewer_nationality", "reviewer_score",
            "positive_review", "negative_review", "positive_word_count",
            "negative_word_count", "reviewer_total_reviews", "trip_type",
            "traveler_type", "room_type", "nights", "from_mobile", "tags",
        ]
    ]

    report["hotels"] = len(hotels)
    report["reviews_loaded"] = len(reviews)
    return hotels, reviews, report


# ---------------------------------------------------------------------------
# Airbnb ("Airbnb Prices in European Cities")
# ---------------------------------------------------------------------------

AIRBNB_FILE_PATTERN = re.compile(r"^(?P<city>[a-z]+)_(?P<day>weekdays|weekends)\.csv$")


def parse_airbnb_filename(path: Path) -> tuple[str, str] | None:
    """'berlin_weekends.csv' -> ('Berlin', 'weekend'). Other files -> None."""
    match = AIRBNB_FILE_PATTERN.match(path.name.lower())
    if not match:
        return None
    return match["city"].title(), match["day"].rstrip("s")


def clean_airbnb(raw: pd.DataFrame, city: str, day_type: str) -> tuple[pd.DataFrame, dict]:
    """Clean one Airbnb file (one city, weekdays or weekends)."""
    report = {"rows_read": len(raw)}
    df = normalise_columns(raw)

    # The first column in these files is an unnamed row number: drop it.
    df = df.drop(columns=[c for c in df.columns if c.startswith("unnamed") or c == ""], errors="ignore")

    df = df.rename(
        columns={
            "real_sum": "price_eur",
            "guest_satisfaction_overall": "guest_satisfaction",
            "dist": "dist_centre_km",
            "metro_dist": "metro_dist_km",
        }
    )
    df["city"] = city
    df["day_type"] = day_type

    for col in ["room_shared", "room_private", "host_is_superhost", "multi", "biz"]:
        df[col] = to_bool(df[col])

    numeric = [
        "price_eur", "person_capacity", "cleanliness_rating", "guest_satisfaction",
        "bedrooms", "dist_centre_km", "metro_dist_km", "attr_index",
        "attr_index_norm", "rest_index", "rest_index_norm", "lat", "lng",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # A listing without a positive price can't be used for price analysis.
    invalid = df["price_eur"].isna() | (df["price_eur"] <= 0)
    report["invalid_rows_removed"] = int(invalid.sum())
    df = df[~invalid].copy()

    df["person_capacity"] = df["person_capacity"].round().astype("Int64")
    df["bedrooms"] = df["bedrooms"].round().astype("Int64")

    columns = ["city", "day_type", "price_eur", "room_type", "room_shared", "room_private",
               "person_capacity", "host_is_superhost", "multi", "biz"] + [
        c for c in numeric if c not in {"price_eur", "person_capacity"}
    ]
    report["rows_loaded"] = len(df)
    return df[columns], report
