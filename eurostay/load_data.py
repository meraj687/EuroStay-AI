"""ETL job: Extract the Kaggle CSVs, Transform (clean) them, Load them into the database.

Run it with:
    python -m eurostay.load_data                 # everything
    python -m eurostay.load_data --only hotels   # just the hotel reviews
    python -m eurostay.load_data --sample 20000  # quick test with the first 20,000 reviews

Each run is a "full refresh": the tables are dropped and rebuilt, so running it
twice gives the same result instead of duplicate rows. Loading happens inside
one transaction: if anything fails, the database is left unchanged.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, create_engine, func, select

from eurostay.cleaning import clean_airbnb, clean_hotel_reviews, parse_airbnb_filename
from eurostay.config import settings
from eurostay.schema import airbnb_listings, hotel_aspects, hotel_reviews, hotels, metadata

log = logging.getLogger("eurostay.etl")

# Databases limit how many values one INSERT may contain
# (SQLite: 32,766, PostgreSQL: 65,535). Stay safely below both.
MAX_VALUES_PER_INSERT = 30_000


def insert_dataframe(df: pd.DataFrame, table_name: str, conn) -> None:
    """Append a DataFrame to an existing table, in batches."""
    # Databases understand None as NULL, but not pandas' NaN / NaT / <NA>.
    df = df.astype(object).where(df.notna(), None)
    chunksize = max(1, MAX_VALUES_PER_INSERT // len(df.columns))
    df.to_sql(table_name, conn, if_exists="append", index=False, chunksize=chunksize, method="multi")


def load_hotels(engine: Engine, csv_path: Path, sample: int | None) -> dict:
    log.info("Reading %s", csv_path)
    raw = pd.read_csv(csv_path, nrows=sample)
    hotels_df, reviews_df, report = clean_hotel_reviews(raw)

    with engine.begin() as conn:      # begin() = one transaction, auto-commit/rollback
        # hotel_aspects (Step 4) depends on hotels, so it must be dropped too;
        # rebuild it afterwards with `python -m eurostay.nlp.aspects`.
        metadata.drop_all(conn, tables=[hotel_aspects, hotel_reviews, hotels])
        metadata.create_all(conn, tables=[hotels, hotel_reviews])
        insert_dataframe(hotels_df, "hotels", conn)
        insert_dataframe(reviews_df, "hotel_reviews", conn)
    return report


def load_airbnb(engine: Engine, folder: Path) -> dict:
    files = sorted(p for p in folder.glob("*.csv") if parse_airbnb_filename(p))
    if not files:
        raise FileNotFoundError(f"No files like 'berlin_weekdays.csv' found in {folder}")

    frames, report = [], {"files": len(files), "rows_read": 0, "invalid_rows_removed": 0}
    for path in files:
        city, day_type = parse_airbnb_filename(path)
        df, file_report = clean_airbnb(pd.read_csv(path), city, day_type)
        frames.append(df)
        report["rows_read"] += file_report["rows_read"]
        report["invalid_rows_removed"] += file_report["invalid_rows_removed"]
        log.info("  %-28s %6d rows", path.name, len(df))

    listings = pd.concat(frames, ignore_index=True)
    with engine.begin() as conn:
        metadata.drop_all(conn, tables=[airbnb_listings])
        metadata.create_all(conn, tables=[airbnb_listings])
        insert_dataframe(listings, "airbnb_listings", conn)
    report["rows_loaded"] = len(listings)
    return report


def print_summary(engine: Engine) -> None:
    """Count rows actually stored in the database, as a final check."""
    with engine.connect() as conn:
        for table in (hotels, hotel_reviews, airbnb_listings):
            if engine.dialect.has_table(conn, table.name):
                count = conn.execute(select(func.count()).select_from(table)).scalar_one()
                log.info("  %-16s %8d rows", table.name, count)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load Kaggle data into the EuroStay database.")
    parser.add_argument("--only", choices=["hotels", "airbnb"], help="load only one dataset")
    parser.add_argument("--sample", type=int, help="read only the first N hotel reviews")
    parser.add_argument("--hotels-csv", type=Path, default=settings.hotels_csv)
    parser.add_argument("--airbnb-dir", type=Path, default=settings.airbnb_dir)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    url = settings.database_url.get_secret_value()
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url)
    # Log only the database type, never the full URL (it contains the password).
    log.info("Database: %s", engine.dialect.name)

    if args.only in (None, "hotels"):
        log.info("Hotel reviews: %s", load_hotels(engine, args.hotels_csv, args.sample))
    if args.only in (None, "airbnb"):
        log.info("Airbnb: %s", load_airbnb(engine, args.airbnb_dir))

    log.info("Rows now in the database:")
    print_summary(engine)


if __name__ == "__main__":
    main()
