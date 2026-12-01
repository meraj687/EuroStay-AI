"""Small fake datasets in the same format as the Kaggle files.

Tests use these instead of the real 515k-row file, so they run in a second
and work on any machine (including GitHub Actions) without downloading data.
"""
import pandas as pd
import pytest

TAGS_LEISURE = "[' Leisure trip ', ' Couple ', ' Duplex Double Room ', ' Stayed 6 nights ', ' Submitted from a mobile device ']"
TAGS_BUSINESS = "[' Business trip ', ' Solo traveler ', ' Standard Room ', ' Stayed 1 night ']"


def _review(hotel, address, date, score, positive, negative, tags, nationality=" Germany "):
    return {
        "Hotel_Address": address,
        "Additional_Number_of_Scoring": 194,
        "Review_Date": date,
        "Average_Score": 7.7,
        "Hotel_Name": hotel,
        "Reviewer_Nationality": nationality,
        "Negative_Review": negative,
        "Review_Total_Negative_Word_Counts": len(negative.split()),
        "Total_Number_of_Reviews": 1403,
        "Positive_Review": positive,
        "Review_Total_Positive_Word_Counts": len(positive.split()),
        "Total_Number_of_Reviews_Reviewer_Has_Given": 7,
        "Reviewer_Score": score,
        "Tags": tags,
        "days_since_review": "0 days",
        "lat": 52.36,
        "lng": 4.92,
    }


@pytest.fixture
def raw_hotel_reviews() -> pd.DataFrame:
    ams = "s Gravesandestraat 55 Oost 1092 AA Amsterdam Netherlands"
    vie = "Landstrasser Hauptstrasse 1 03 Landstra e 1030 Vienna Austria"
    rows = [
        _review("Hotel Arena", ams, "8/3/2017", 2.9, "No Positive", " I am so angry ", TAGS_LEISURE),
        _review("Hotel Arena", ams, "8/3/2017", 7.5, " Great location ", "No Negative", TAGS_BUSINESS),
        _review("Hotel Arena", ams, "8/3/2017", 7.5, " Great location ", "No Negative", TAGS_BUSINESS),  # duplicate
        _review("Hotel Vienna", vie, "12/24/2016", 9.6, " Lovely staff ", " Small room ", TAGS_LEISURE, " "),
        _review("Hotel Nowhere", "Some Street 1 Atlantis", "1/1/2017", 8.0, "ok", "ok", TAGS_LEISURE),  # unknown city
        _review("Hotel Vienna", vie, "not a date", 8.0, "ok", "ok", TAGS_LEISURE),  # bad date
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def raw_airbnb() -> pd.DataFrame:
    """Same columns as e.g. berlin_weekdays.csv, including the unnamed index column."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "realSum": [185.5, 0.0, 412.1],  # second row has an invalid price
            "room_type": ["Private room", "Entire home/apt", "Entire home/apt"],
            "room_shared": ["False", "False", "False"],
            "room_private": ["True", "False", "False"],
            "person_capacity": [2.0, 4.0, 6.0],
            "host_is_superhost": [False, True, False],
            "multi": [1, 0, 0],
            "biz": [0, 0, 1],
            "cleanliness_rating": [10.0, 9.0, 8.0],
            "guest_satisfaction_overall": [93.0, 85.0, 77.0],
            "bedrooms": [1, 2, 3],
            "dist": [5.02, 0.48, 3.1],
            "metro_dist": [2.53, 0.24, 0.9],
            "attr_index": [78.7, 631.2, 120.0],
            "attr_index_norm": [4.17, 33.4, 6.3],
            "rest_index": [98.3, 837.3, 150.0],
            "rest_index_norm": [6.8, 58.3, 10.4],
            "lng": [13.40, 13.38, 13.45],
            "lat": [52.52, 52.51, 52.49],
        }
    )
