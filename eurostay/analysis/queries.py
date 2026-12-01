"""SQL queries that pull data out of the database for analysis.

Rule of thumb used here:
- Let the DATABASE do counting, grouping and averaging (GROUP BY): it is fast
  and only sends back a small result.
- Load rows into pandas only when we need the full distribution
  (e.g. for statistical tests), and only the columns we need.
  We never load the review TEXT here: it's large and not needed for EDA.
"""
import pandas as pd
from sqlalchemy import Engine, text


def city_review_summary(engine: Engine) -> pd.DataFrame:
    """One row per city: number of hotels, reviews and score statistics."""
    sql = text(
        """
        SELECT h.city,
               COUNT(DISTINCT h.hotel_id)        AS hotels,
               COUNT(*)                          AS reviews,
               ROUND(AVG(r.reviewer_score), 2)   AS avg_score,
               ROUND(AVG(CASE WHEN r.reviewer_score < 5 THEN 1.0 ELSE 0 END) * 100, 1)
                                                 AS pct_bad_reviews
        FROM hotel_reviews r
        JOIN hotels h USING (hotel_id)
        GROUP BY h.city
        ORDER BY reviews DESC
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(sql, conn)


def hotel_reviews_frame(engine: Engine) -> pd.DataFrame:
    """Every review with the columns needed for EDA (no review text)."""
    sql = text(
        """
        SELECT r.reviewer_score, r.reviewer_nationality, r.trip_type,
               r.traveler_type, r.nights, r.positive_word_count,
               r.negative_word_count, r.review_date, r.from_mobile, h.city
        FROM hotel_reviews r
        JOIN hotels h USING (hotel_id)
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, parse_dates=["review_date"])
    return df


def hotels_frame(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text("SELECT * FROM hotels"), conn)


def airbnb_frame(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text("SELECT * FROM airbnb_listings"), conn)
