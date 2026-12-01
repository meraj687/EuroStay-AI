"""Database tables, defined once in Python.

Why define tables in code instead of letting pandas guess them?
- We choose the exact column types (Date, Boolean, Text...).
- We add primary keys, foreign keys and indexes, which pandas never creates.
- The same definitions work on SQLite (laptop) and PostgreSQL (Docker).

Design: 3 tables
    hotels (1) ────< hotel_reviews (many)      airbnb_listings (separate)
Hotel details (name, address, score) repeat on every one of the 515k review rows
in the original CSV. Storing each hotel once and linking reviews by hotel_id is
called "normalisation": it removes repetition and avoids inconsistencies.
"""
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()

hotels = Table(
    "hotels",
    metadata,
    Column("hotel_id", Integer, primary_key=True, autoincrement=False),
    Column("hotel_name", String(255), nullable=False),
    Column("address", String(500), nullable=False),
    Column("city", String(100), nullable=False),
    Column("country", String(100), nullable=False),
    Column("lat", Float),  # some hotels have no coordinates in the source data
    Column("lng", Float),
    Column("average_score", Float),
    Column("total_reviews", Integer),
    Column("additional_scoring", Integer),  # ratings given without a written review
    UniqueConstraint("hotel_name", "address", name="uq_hotel_name_address"),
)

hotel_reviews = Table(
    "hotel_reviews",
    metadata,
    Column("review_id", Integer, primary_key=True, autoincrement=True),
    Column("hotel_id", Integer, ForeignKey("hotels.hotel_id"), nullable=False),
    Column("review_date", Date, nullable=False),
    Column("reviewer_nationality", String(100)),
    Column("reviewer_score", Float, nullable=False),
    Column("positive_review", Text),
    Column("negative_review", Text),
    Column("positive_word_count", Integer),
    Column("negative_word_count", Integer),
    Column("reviewer_total_reviews", Integer),
    # Extracted from the "Tags" column:
    Column("trip_type", String(50)),       # Leisure trip / Business trip
    Column("traveler_type", String(50)),   # Couple, Solo traveler, Group...
    Column("room_type", String(200)),
    Column("nights", Integer),
    Column("from_mobile", Boolean),
    Column("tags", Text),                  # all original tags, joined with "|"
)
# Indexes make common filters fast ("all reviews of hotel X", "reviews in 2017").
Index("ix_hotel_reviews_hotel_id", hotel_reviews.c.hotel_id)
Index("ix_hotel_reviews_review_date", hotel_reviews.c.review_date)

# Step 4: what guests praise / complain about, per hotel (built by eurostay.nlp.aspects).
hotel_aspects = Table(
    "hotel_aspects",
    metadata,
    Column("hotel_id", Integer, ForeignKey("hotels.hotel_id"), primary_key=True),
    Column("aspect", String(50), primary_key=True),
    Column("reviews", Integer, nullable=False),
    Column("complaint_pct", Float, nullable=False),  # % of reviews mentioning it in the negative text
    Column("praise_pct", Float, nullable=False),     # % mentioning it in the positive text
)

airbnb_listings = Table(
    "airbnb_listings",
    metadata,
    Column("listing_id", Integer, primary_key=True, autoincrement=True),
    Column("city", String(100), nullable=False),
    Column("day_type", String(10), nullable=False),  # weekday / weekend
    Column("price_eur", Float, nullable=False),
    Column("room_type", String(50)),
    Column("room_shared", Boolean),
    Column("room_private", Boolean),
    Column("person_capacity", Integer),
    Column("host_is_superhost", Boolean),
    Column("multi", Boolean),  # host has 2-4 listings
    Column("biz", Boolean),    # host has more than 4 listings (business host)
    Column("cleanliness_rating", Float),
    Column("guest_satisfaction", Float),
    Column("bedrooms", Integer),
    Column("dist_centre_km", Float),
    Column("metro_dist_km", Float),
    Column("attr_index", Float),        # nearby tourist attractions score
    Column("attr_index_norm", Float),
    Column("rest_index", Float),        # nearby restaurants score
    Column("rest_index_norm", Float),
    Column("lat", Float),
    Column("lng", Float),
)
Index("ix_airbnb_listings_city", airbnb_listings.c.city)
