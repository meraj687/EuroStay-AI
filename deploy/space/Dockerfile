# Hugging Face Space: EuroStay AI demo (Streamlit public on 7860, FastAPI internal).
# Spaces run containers as user id 1000, so everything is owned by that user.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/hf \
    USE_TF=0 \
    DATABASE_URL=sqlite:////home/user/app/data/eurostay_demo.db \
    CHROMA_DIR=/home/user/app/chroma \
    ALLOWED_HOSTS=127.0.0.1,localhost \
    RATE_LIMIT_PER_MINUTE=600

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

USER user
# Download the pinned embedding model at build time; the running app stays offline.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"
ENV HF_HUB_OFFLINE=1

COPY --chown=user . .
RUN chmod +x start.sh

EXPOSE 7860
CMD ["./start.sh"]
