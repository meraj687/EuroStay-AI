"""Integration test: run the whole ETL job against a temporary SQLite database."""
import pandas as pd
from sqlalchemy import create_engine, text

from eurostay.load_data import load_airbnb, load_hotels


def test_full_load_into_database(tmp_path, raw_hotel_reviews, raw_airbnb):
    # Write the fake data to disk in the same layout as the real Kaggle files.
    hotels_csv = tmp_path / "Hotel_Reviews.csv"
    raw_hotel_reviews.to_csv(hotels_csv, index=False)
    airbnb_dir = tmp_path / "airbnb"
    airbnb_dir.mkdir()
    raw_airbnb.to_csv(airbnb_dir / "berlin_weekdays.csv", index=False)
    raw_airbnb.to_csv(airbnb_dir / "berlin_weekends.csv", index=False)

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")

    # Run twice: a full refresh must not create duplicates.
    for _ in range(2):
        load_hotels(engine, hotels_csv, sample=None)
        load_airbnb(engine, airbnb_dir)

    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM hotels")).scalar_one() == 2
        assert conn.execute(text("SELECT COUNT(*) FROM hotel_reviews")).scalar_one() == 3
        assert conn.execute(text("SELECT COUNT(*) FROM airbnb_listings")).scalar_one() == 4

        # A join across tables works, so the foreign key links are correct.
        rows = pd.read_sql(
            text(
                "SELECT h.city, AVG(r.reviewer_score) AS avg_score "
                "FROM hotel_reviews r JOIN hotels h USING (hotel_id) GROUP BY h.city"
            ),
            conn,
        )
        assert set(rows["city"]) == {"Amsterdam", "Vienna"}

        day_types = conn.execute(text("SELECT DISTINCT day_type FROM airbnb_listings")).scalars().all()
        assert set(day_types) == {"weekday", "weekend"}
