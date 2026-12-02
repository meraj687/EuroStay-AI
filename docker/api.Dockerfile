# EuroStay API image: FastAPI + price model + review classifier + RAG chatbot.
# Models, the database and the vector index are MOUNTED at runtime (see
# docker-compose.yml), not baked in: they change more often than the code.

# ---- Stage 1: install dependencies ----
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt requirements-api.txt ./
# CPU-only PyTorch: the API runs on normal servers without a GPU.
RUN pip install --no-cache-dir --prefix=/install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --prefix=/install -r requirements-api.txt

# Download the embedding model once, at build time, so the running container
# never needs internet access.
ENV PYTHONPATH=/install/lib/python3.12/site-packages HF_HOME=/hf
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"

# ---- Stage 2: runtime ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    USE_TF=0
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --from=builder --chown=appuser:appuser /hf /hf
COPY --chown=appuser:appuser eurostay/ ./eurostay/
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "eurostay.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
