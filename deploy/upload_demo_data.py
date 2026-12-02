"""Upload the demo's data files to a (free) Hugging Face dataset repository.

    python deploy/build_space.py              # first: assemble build/space/
    python deploy/upload_demo_data.py         # then: upload models, slim database and index

Prints the commit hash to pin in demo/streamlit_app.py (DATA_REVISION), so the
live demo always downloads exactly these files.
"""
from pathlib import Path

from huggingface_hub import HfApi

REPO = "MAryaan/eurostay-ai-demo-data"
SOURCE = Path(__file__).resolve().parent.parent / "build" / "space"

CARD = """---
license: mit
pretty_name: EuroStay AI demo data
tags: [rag, hotels, demo]
---

# EuroStay AI: demo data

Files used by the live demo of https://github.com/meraj687/EuroStay-AI:
the trained price model and review classifier, a small database with hotel names
and per-hotel complaint statistics, and a ChromaDB vector index of 30 review
snippets per hotel.

Derived from the Kaggle datasets "515K Hotel Reviews Data in Europe" and
"Airbnb Prices in European Cities"; see their pages for the original licences.
Not the raw datasets.
"""


def main() -> None:
    api = HfApi()  # uses the token saved by `hf auth login` / deploy/hf_login.py
    api.create_repo(REPO, repo_type="dataset", exist_ok=True)
    (SOURCE / "DATASET_CARD.md").write_text(CARD, encoding="utf-8")
    api.upload_file(path_or_fileobj=str(SOURCE / "DATASET_CARD.md"), path_in_repo="README.md",
                    repo_id=REPO, repo_type="dataset", commit_message="Add dataset card")
    commit = api.upload_folder(folder_path=str(SOURCE), repo_id=REPO, repo_type="dataset",
                               allow_patterns=["models/*", "data/*", "chroma/**"],
                               commit_message="Upload demo data")
    print("Uploaded. Pin this revision in demo/streamlit_app.py:", commit.oid)


if __name__ == "__main__":
    main()
