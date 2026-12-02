"""Entry point for the free live demo on Streamlit Community Cloud.

Deploy: share.streamlit.io -> New app -> this repository, branch main,
main file `demo/streamlit_app.py`, Python 3.12.

Differences from running frontend/app.py with a separate API:
  - In-process mode: the FastAPI app runs inside this Streamlit process.
  - ONNX embeddings: the same MiniLM model without PyTorch (fits small hosts).
  - Data: the trained models, the vector index and a 1.3 MB database (only the
    tables the chatbot needs) are downloaded once from a Hugging Face dataset
    repository, pinned to an exact commit, so the files can't change under us.
"""
import os
import runpy
import shutil
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_REPO = "MAryaan/eurostay-ai-demo-data"
# Exact commit of the data repo (printed by deploy/upload_demo_data.py); update it after re-uploading.
DATA_REVISION = os.getenv("DEMO_DATA_REVISION", "7c3db94b502721ad8d0a2b6a62536661d0e433f7")


@st.cache_resource(show_spinner=False)
def prepare_data() -> Path:
    """Download the demo data once per server and put the models where the code expects them."""
    from huggingface_hub import snapshot_download

    data = Path(snapshot_download(DATA_REPO, repo_type="dataset", revision=DATA_REVISION,
                                  local_dir=ROOT / "demo" / ".data"))
    (ROOT / "models").mkdir(exist_ok=True)
    for f in (data / "models").iterdir():
        shutil.copy2(f, ROOT / "models" / f.name)
    return data


data_dir = prepare_data()

# Settings must be in place before the eurostay package is imported.
os.environ.setdefault("EUROSTAY_IN_PROCESS", "1")
os.environ.setdefault("EMBEDDING_BACKEND", "onnx")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(data_dir / 'data' / 'eurostay_demo.db').as_posix()}")
os.environ.setdefault("CHROMA_DIR", str(data_dir / "chroma"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "frontend" / "app.py"), run_name="__main__")
