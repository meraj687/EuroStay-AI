# EuroStay web app image: Streamlit only. Tiny, because it calls the API
# instead of loading any models.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir streamlit==1.39.0 requests==2.32.3 \
 && useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --chown=appuser:appuser frontend/app.py ./app.py
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
