"""Build (and optionally upload) the Hugging Face Space for the live demo.

    python deploy/build_space.py                          # build into build/space/
    python deploy/build_space.py --upload USER/SPACE      # build, then upload (needs `hf auth login`)

What goes into the Space (one Docker container, one public port 7860):
    - the code (eurostay/ package + Streamlit app)
    - the two trained models
    - a SLIM database: only the `hotels` and `hotel_aspects` tables the chatbot needs
      (the full 215 MB database with all raw reviews and listings stays private)
    - the vector index (review snippets + embeddings)
Inside the container, the Streamlit app (public) calls the FastAPI service
(internal, 127.0.0.1 only).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from sqlalchemy import create_engine, insert, select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere
from eurostay.schema import hotel_aspects, hotels, metadata  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "space"
OUT = ROOT / "build" / "space"


def build(chroma_dir: Path) -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    shutil.copytree(ROOT / "eurostay", OUT / "eurostay", ignore=shutil.ignore_patterns("__pycache__"))
    (OUT / "frontend").mkdir()
    shutil.copy2(ROOT / "frontend" / "app.py", OUT / "frontend" / "app.py")
    for name in ("Dockerfile", "start.sh", "README.md", "requirements.txt", ".gitattributes"):
        shutil.copy2(TEMPLATE / name, OUT / name)
    shutil.copy2(ROOT / "LICENSE", OUT / "LICENSE")

    (OUT / "models").mkdir()
    for f in (ROOT / "models").glob("*"):
        if f.suffix in {".joblib", ".json"}:
            shutil.copy2(f, OUT / "models" / f.name)

    # Slim database: copy only the two tables the chatbot reads, using the
    # project's own table definitions (no SQL built from strings).
    (OUT / "data").mkdir()
    slim = OUT / "data" / "eurostay_demo.db"
    src = create_engine(f"sqlite:///{(ROOT / 'data' / 'eurostay.db').as_posix()}")
    dst = create_engine(f"sqlite:///{slim.as_posix()}")
    tables = [hotels, hotel_aspects]
    metadata.create_all(dst, tables=tables)
    with src.connect() as read, dst.begin() as write:
        for table in tables:
            rows = [dict(r._mapping) for r in read.execute(select(table))]
            write.execute(insert(table), rows)
    src.dispose()
    dst.dispose()

    shutil.copytree(chroma_dir, OUT / "chroma")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"Built {OUT} ({size:.0f} MB, slim database {slim.stat().st_size / 1e6:.1f} MB)")
    return OUT


def upload(space_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()  # uses the token saved by `hf auth login`
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=space_id, repo_type="space",
                      commit_message="Deploy EuroStay AI demo")
    print(f"Uploaded. The Space builds now: https://huggingface.co/spaces/{space_id}")


def main() -> None:
    from eurostay.config import settings

    parser = argparse.ArgumentParser(description="Build the Hugging Face Space folder.")
    parser.add_argument("--upload", metavar="USER/SPACE", help="upload to this Space after building")
    args = parser.parse_args()
    build(Path(settings.chroma_dir))
    if args.upload:
        upload(args.upload)


if __name__ == "__main__":
    main()
