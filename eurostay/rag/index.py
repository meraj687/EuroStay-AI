"""Build the vector index: review text -> embeddings -> ChromaDB.

    python -m eurostay.rag.index                    # 30 reviews per hotel (~10 min on a CPU)
    python -m eurostay.rag.index --per-hotel 10     # quicker, smaller index

EMBEDDING = a list of numbers (here 384) that represents the MEANING of a
text. Texts with similar meaning get similar vectors, even with different
words: "very quiet room" is close to "we slept well, no street noise".

Design choices:
1. A SAMPLE of reviews per hotel, not all 515k. Embedding runs at ~120 texts
   per second on this laptop's CPU, so everything would take over an hour.
   Every review is still counted in the per-hotel statistics (hotel_aspects).
2. LIKED and DISLIKED text are SEPARATE documents. Embeddings capture topic,
   not opinion: "the room was very noisy" is close to "a quiet room" because
   both are about noise. Keeping the boxes apart lets us search praise for
   recommendations and complaints for warnings.
3. Vectors are normalised, so cosine similarity = dot product.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from eurostay.config import settings

log = logging.getLogger("eurostay.rag")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Exact model version (commit hash). The index must be searched with the SAME
# model that built it, and pinning also protects against a changed upstream model.
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHROMA_DIR = settings.chroma_dir
MAX_SAFE_WINDOWS_PATH = 190  # 260-character limit minus what ChromaDB appends
COLLECTION = "review_snippets"
MIN_WORDS = 5          # skip boxes like "Nothing" or "All good"
BATCH = 4000           # ChromaDB accepts at most ~5,400 records per add() call


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")


@lru_cache(maxsize=1)
def _onnx_embedder():
    """The same MiniLM model as an ONNX file, run by onnxruntime (shipped with ChromaDB).

    No PyTorch needed (~1 GB less), which lets the demo run on small free hosts.
    Verified equivalent: max difference 1.5e-7 per value and identical top-10 search
    results vs. the sentence-transformers model. ChromaDB downloads the file once
    and checks its SHA-256 checksum.
    """
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    return ONNXMiniLM_L6_V2()


def embed(texts: list[str], batch_size: int = 128, show_progress: bool = False) -> np.ndarray:
    if os.getenv("EMBEDDING_BACKEND", "sentence-transformers") == "onnx":
        vectors = np.asarray(_onnx_embedder()(texts), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return get_embedder().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=show_progress)


def get_collection(path: Path = CHROMA_DIR, reset: bool = False):
    import os

    import chromadb

    if os.name == "nt" and len(str(Path(path).resolve())) > MAX_SAFE_WINDOWS_PATH:
        raise ValueError(
            f"Index path is {len(str(Path(path).resolve()))} characters long; on Windows ChromaDB fails above "
            f"~{MAX_SAFE_WINDOWS_PATH}. Set a shorter CHROMA_DIR in .env, e.g. "
            r"CHROMA_DIR=C:\Users\<you>\AppData\Local\eurostay\chroma")
    client = chromadb.PersistentClient(path=str(path))
    existing = {getattr(c, "name", c) for c in client.list_collections()}  # names or objects, by version
    if reset and COLLECTION in existing:
        client.delete_collection(COLLECTION)
    # "cosine" distance = 1 - cosine similarity
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def select_snippets(reviews: pd.DataFrame, per_hotel: int, seed: int = 42) -> pd.DataFrame:
    """Random sample of reviews per hotel, split into liked/disliked snippets."""
    # Shuffle everything once, then keep the first `per_hotel` rows of each hotel.
    sample = reviews.sample(frac=1, random_state=seed).groupby("hotel_id").head(per_hotel)
    rows = []
    for box, col in [("liked", "positive_review"), ("disliked", "negative_review")]:
        part = sample[sample[col].str.split().str.len().fillna(0) >= MIN_WORDS]
        rows.append(pd.DataFrame({
            "id": part["review_id"].astype(str) + "-" + box,
            "text": part[col].str.strip(),
            "review_id": part["review_id"].astype(int),
            "hotel_id": part["hotel_id"].astype(int),
            "city": part["city"],
            "box": box,
            "score": part["reviewer_score"].astype(float),
            "date": part["review_date"].dt.strftime("%Y-%m-%d"),
        }))
    return pd.concat(rows, ignore_index=True)


def build_index(snippets: pd.DataFrame, path: Path = CHROMA_DIR) -> int:
    collection = get_collection(path, reset=True)  # full rebuild, like the ETL job
    started = time.time()
    for start in range(0, len(snippets), BATCH):
        part = snippets.iloc[start:start + BATCH]
        collection.add(
            ids=part["id"].tolist(),
            embeddings=embed(part["text"].tolist()).tolist(),
            documents=part["text"].tolist(),
            metadatas=part[["review_id", "hotel_id", "city", "box", "score", "date"]].to_dict("records"),
        )
        done = start + len(part)
        rate = done / (time.time() - started)
        log.info("  %6d / %d snippets embedded (%.0f/s, ~%.0f min left)", done, len(snippets), rate,
                 (len(snippets) - done) / rate / 60)
    return collection.count()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the review vector index.")
    parser.add_argument("--per-hotel", type=int, default=30)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from sqlalchemy import create_engine

    from eurostay.nlp.text import load_review_text

    reviews = load_review_text(create_engine(settings.database_url.get_secret_value()))
    snippets = select_snippets(reviews, args.per_hotel)
    log.info("Indexing %d snippets from %d reviews of %d hotels with %s",
             len(snippets), snippets["review_id"].nunique(), snippets["hotel_id"].nunique(), EMBEDDING_MODEL)
    log.info("Index contains %d snippets at %s", build_index(snippets), CHROMA_DIR)


if __name__ == "__main__":
    main()
