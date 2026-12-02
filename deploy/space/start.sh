#!/bin/sh
# Start the API (internal only) and wait until its models are loaded,
# then start the public Streamlit app on the Space's port (7860).
set -e

uvicorn eurostay.api.main:app --host 127.0.0.1 --port 8000 &

echo "Waiting for the API to load its models..."
for i in $(seq 1 90); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; then
    echo "API ready."
    break
  fi
  sleep 2
done

exec streamlit run frontend/app.py --server.port=7860 --server.address=0.0.0.0 \
  --server.headless=true --browser.gatherUsageStats=false
