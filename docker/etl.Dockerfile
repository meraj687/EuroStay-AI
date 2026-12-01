# Image that runs the data-loading (ETL) job.

# ---- Stage 1: install dependencies ----
# A separate "builder" stage keeps pip caches and build tools out of the final image.
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Stage 2: small runtime image ----
FROM python:3.12-slim
# Don't write .pyc files; print logs immediately instead of buffering them.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Security: create a normal user so the container does not run as root.
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser eurostay/ ./eurostay/

USER appuser
CMD ["python", "-m", "eurostay.load_data"]
