"""Step 5: embeddings + retrieval-augmented generation (RAG) over hotel reviews."""
import os
import warnings

# Run Hugging Face models from the local cache only: no network calls, so no
# review text or query ever leaves the machine.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# This machine also has TensorFlow installed with a mismatched protobuf version;
# we only need PyTorch, so tell `transformers` not to load TensorFlow at all.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # ChromaDB: no usage telemetry
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
