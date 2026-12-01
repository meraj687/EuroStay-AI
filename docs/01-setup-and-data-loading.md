# Step 1: Project setup and data loading

This guide explains **every file** created in Step 1, **why** it exists, and the
concepts behind it. Read it alongside the code.

---

## 1. The big picture

```
Kaggle CSV files  ──►  Clean (Python/pandas)  ──►  Database (SQLite or PostgreSQL)
  (data/raw/)           eurostay/cleaning.py         3 tables: hotels,
                                                      hotel_reviews, airbnb_listings
```

This is an **ETL pipeline**:

| Letter | Meaning | In our project |
|---|---|---|
| **E**xtract | Read raw data | `pd.read_csv(...)` on the Kaggle files |
| **T**ransform | Clean and reshape it | `cleaning.py`: fix dates, remove duplicates, split tags... |
| **L**oad | Store it somewhere useful | `load_data.py`: write into database tables |

**Why a database instead of just CSV files?** All later steps read from it:
the analysis runs SQL queries, the ML models read training data, and the RAG
chatbot reads review text. A database gives one clean, trusted copy of the data
that every part of the project shares, and SQL lets you filter 515k rows in
milliseconds.

---

## 2. Folder structure

```
eurostay-ai/
├── eurostay/              <- the Python package (all project code lives here)
│   ├── __init__.py        <- marks the folder as a package
│   ├── config.py          <- settings (database URL, file paths)
│   ├── schema.py          <- database table definitions
│   ├── cleaning.py        <- data cleaning rules
│   └── load_data.py       <- the ETL job you run
├── tests/                 <- automatic tests
│   ├── conftest.py        <- small fake datasets for testing
│   ├── test_cleaning.py   <- tests for each cleaning rule
│   └── test_load_data.py  <- tests the whole pipeline end to end
├── docker/
│   └── etl.Dockerfile     <- recipe for the ETL container image
├── data/raw/              <- you put the Kaggle downloads here (not in Git)
├── docs/                  <- explanations like this one
├── docker-compose.yml     <- starts PostgreSQL + the ETL job together
├── requirements.txt       <- libraries needed to run the project
├── requirements-dev.txt   <- extra libraries for development (pytest)
├── pytest.ini             <- pytest settings
├── .env.example           <- template for your secret settings
├── .gitignore             <- files Git must ignore
└── .dockerignore          <- files Docker must ignore
```

**Why a package (`eurostay/`) instead of loose scripts or notebooks?**
Later steps (API, ML, RAG) will `import` the same code:
`from eurostay.schema import hotels`. Notebooks are fine for exploring, but
companies expect reusable, tested code in modules.

---

## 3. The datasets and their problems

### 515K Hotel Reviews (`Hotel_Reviews.csv`)
One row = one review. 17 columns, e.g. `Hotel_Name`, `Hotel_Address`,
`Review_Date`, `Reviewer_Nationality`, `Positive_Review`, `Negative_Review`,
`Reviewer_Score`, `Tags`, `lat`, `lng`.

Problems we fix:

| Problem in the raw data | Example | Fix (in `clean_hotel_reviews`) |
|---|---|---|
| Duplicate rows | Same review appears twice | `drop_duplicates()` |
| Placeholder text instead of empty | `"No Negative"`, `"No Positive"` | turned into `None` (NULL) |
| Extra spaces | `" Germany "` | `.str.strip()` |
| Dates stored as text, US format | `"8/3/2017"` = 3 Aug 2017 | `pd.to_datetime(format="%m/%d/%Y")` |
| No city column | `"... 1018 BG Amsterdam Netherlands"` | `extract_city_country()` reads the country at the end |
| Many facts packed in one text column | `Tags = "[' Leisure trip ', ' Couple ', ' Stayed 6 nights ', ...]"` | `parse_tags()` splits it into `trip_type`, `traveler_type`, `room_type`, `nights`, `from_mobile` |
| Hotel details repeated on all 515k rows | Hotel name/address/score copied on every review | separate `hotels` table (see section 4) |

### Airbnb Prices in European Cities (20 CSV files)
One file per city and per weekdays/weekends, e.g. `berlin_weekends.csv`.

| Problem | Fix (in `clean_airbnb`) |
|---|---|
| City and weekday/weekend are only in the **file name** | `parse_airbnb_filename()` reads them and adds `city` and `day_type` columns |
| Unnamed row-number column | dropped |
| Unclear names (`realSum`, `dist`) | renamed to `price_eur`, `dist_centre_km` |
| True/False stored inconsistently (`"True"`, `1`, `0`) | `to_bool()` turns them all into real booleans |
| Prices of 0 or missing | rows removed (can't use them for price prediction) |

**Data quality report:** both cleaning functions return a `report` dictionary
(rows read, duplicates removed, invalid rows removed, rows loaded). The ETL job
prints it. In an interview you can say exactly how much bad data you found and
what you did with it, which is exactly what data teams care about.

---

## 4. Database design (`schema.py`)

```
┌─────────────┐  1        many  ┌─────────────────┐     ┌──────────────────┐
│   hotels    │────────────────<│  hotel_reviews  │     │ airbnb_listings  │
│ hotel_id PK │                 │ review_id PK    │     │ listing_id PK    │
│ hotel_name  │                 │ hotel_id FK     │     │ city, day_type   │
│ city, ...   │                 │ review_date ... │     │ price_eur ...    │
└─────────────┘                 └─────────────────┘     └──────────────────┘
```

Key terms:

- **Primary key (PK):** a column that uniquely identifies each row (`hotel_id`).
- **Foreign key (FK):** `hotel_reviews.hotel_id` must match a real `hotels.hotel_id`.
  The database refuses reviews for hotels that don't exist.
- **Normalisation:** store each fact once. ~1,500 hotel rows instead of
  515k copies of the same hotel details. Saves space and avoids
  contradictions (e.g. one copy saying score 7.7 and another 7.8).
- **Index:** like a book index; makes queries such as "all reviews of hotel 42"
  fast without scanning every row.
- **Unique constraint:** `(hotel_name, address)` can't appear twice.

**Why SQLAlchemy?** It lets one piece of code create the same tables on
SQLite (your laptop) and PostgreSQL (Docker/production). Only the
`DATABASE_URL` changes.

---

## 5. Settings and secrets (`config.py`, `.env.example`, `.gitignore`)

- Passwords must **never** be written in code, because code goes to GitHub.
- `config.py` reads settings from **environment variables** or a local **`.env` file**.
- `.env` is listed in `.gitignore`, so Git never uploads it.
- `.env.example` is the safe template you *do* commit: same keys, no real values.
- `SecretStr` hides the database URL (which contains the password) if it's
  printed. The ETL job only logs the database *type* (`sqlite` / `postgresql`).

Default: if there is no `.env`, the project uses a SQLite file
`data/eurostay.db`, so it works immediately with no setup.

---

## 6. The ETL job (`load_data.py`)

What happens when you run `python -m eurostay.load_data`:

1. Read settings, connect to the database.
2. **Hotels:** read the CSV → `clean_hotel_reviews()` → drop and recreate the two
   hotel tables → insert hotels, then reviews.
3. **Airbnb:** find every `city_weekdays.csv` / `city_weekends.csv` →
   clean each → combine → recreate the table → insert.
4. Print row counts from the database as a final check.

Important engineering ideas:

| Idea | What it means here | Why it matters |
|---|---|---|
| **Idempotent** | Running the job twice gives the same result (tables are rebuilt, not appended to twice) | Safe to re-run after a failure or when data changes |
| **Transaction** | `with engine.begin()`: all inserts succeed together or none are kept | No half-loaded database if something crashes |
| **Batching** | Inserts in chunks (`chunksize`) | Databases limit values per INSERT; also uses less memory |
| **NaN → NULL** | `df.where(df.notna(), None)` | Databases understand `None`, not pandas' `NaN` |
| **CLI options** | `--only hotels`, `--sample 20000` | Quick test runs during development |

---

## 7. Tests (`tests/`)

- `conftest.py` builds **tiny fake datasets in the real Kaggle format**,
  including deliberately bad rows (a duplicate, a bad date, an unknown city,
  a price of 0).
- `test_cleaning.py` checks **each rule separately** (unit tests).
- `test_load_data.py` runs the **whole pipeline** into a temporary SQLite
  database, runs it **twice** to prove there are no duplicates, and checks a SQL
  join works (integration test).

Why tests matter for your portfolio: they prove the code works without anyone
downloading 500 MB of data, and later GitHub Actions will run them on every push.

Run them:
```
python -m pytest -v
```

---

## 8. Docker (`docker/etl.Dockerfile`, `docker-compose.yml`, `.dockerignore`)

**Docker** packages code + Python + libraries into an **image**, so it runs the
same way on every computer. A running image is a **container**.
**Docker Compose** starts several containers together from one file.

Step 1 has two services:

| Service | What it is |
|---|---|
| `db` | Official PostgreSQL 16 image. Data stored in the `pgdata` volume so it survives restarts. A health check reports when it's ready. |
| `etl` | Our image from `etl.Dockerfile`. Runs `load_data.py` once, then exits. |

Dockerfile explained:

| Line(s) | Purpose |
|---|---|
| `FROM python:3.12-slim AS builder` | Stage 1: install libraries |
| `FROM python:3.12-slim` (second time) | Stage 2: a clean, small final image without build leftovers (**multi-stage build**) |
| `useradd ... appuser` + `USER appuser` | The container doesn't run as root, so a bug can do less damage |
| `COPY eurostay/` | Only the code is copied: no data, no `.env` (see `.dockerignore`) |

Security settings in `docker-compose.yml`:

| Setting | Meaning |
|---|---|
| `127.0.0.1:5432:5432` | PostgreSQL is reachable only from your own computer, not your Wi-Fi network |
| `./data/raw:/app/data/raw:ro` | The container can read the CSVs but not change them |
| `read_only: true` + `tmpfs` | The container's own files can't be modified |
| `cap_drop: [ALL]` | Removes Linux privileges the job doesn't need |
| `no-new-privileges` | Stops processes from gaining more rights |
| `depends_on: condition: service_healthy` | The ETL waits until the database is ready |
| `profiles: ["etl"]` | `docker compose up` doesn't start the ETL by accident |

---

## 9. What you can say in an interview

> "I built an idempotent ETL pipeline that loads 515k European hotel reviews and
> Airbnb listings from 10 cities into a normalised PostgreSQL schema. The
> cleaning step removes duplicates and invalid rows and reports how many, parses
> semi-structured tags into features, and is covered by unit and integration
> tests. It runs in Docker as a non-root, read-only container."

---

## 10. Next step

**Step 2: Exploratory data analysis (EDA).** We'll query the database and answer
questions such as: which city is best value, how scores differ by reviewer
nationality, and how much more Airbnb costs at weekends.
