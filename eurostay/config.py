"""Project settings, read from environment variables or the .env file.

Why this file exists:
- Passwords and connection strings must never be written inside the code.
- pydantic-settings reads them from the environment (Docker, GitHub Actions)
  or from a local .env file, and checks they have the right type.
- SecretStr hides the value if it is ever printed or logged.
"""
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Folder that contains this project (one level above the "eurostay" package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",  # .env also holds POSTGRES_* values meant for Docker
    )

    # Default: a SQLite file inside data/, so the project works with no setup.
    database_url: SecretStr = SecretStr(f"sqlite:///{(PROJECT_ROOT / 'data' / 'eurostay.db').as_posix()}")

    # Where the downloaded Kaggle files live.
    hotels_csv: Path = PROJECT_ROOT / "data" / "raw" / "hotel_reviews" / "Hotel_Reviews.csv"
    airbnb_dir: Path = PROJECT_ROOT / "data" / "raw" / "airbnb"

    # Where the vector index (Step 5) is stored. On Windows, keep this path short:
    # ChromaDB adds ~60 characters of sub-folders, and Windows paths longer than
    # 260 characters fail with "Error loading hnsw index".
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"


settings = Settings()
