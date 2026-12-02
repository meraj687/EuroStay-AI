# EuroStay AI

[![CI](https://github.com/meraj687/EuroStay-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/meraj687/EuroStay-AI/actions/workflows/ci.yml)

**▶ [Live demo: eurostay-ai.streamlit.app](https://eurostay-ai.streamlit.app)** (the first visit may take about a minute while the models load)

**An end-to-end AI platform for European travel**, built on 515,000 real hotel
reviews and 51,700 Airbnb listings from 10 European cities: data engineering,
statistics, machine learning, NLP, a RAG chatbot, a secured API, a web app,
Docker and CI.

> *"A quiet hotel in Vienna with a good breakfast"* → ranked hotels, with
> complaint rates vs the city average and cited guest reviews, including an
> honest "watch out".

---

## Results

| Component | What it does | Result (held-out data) |
|---|---|---|
| **Price model** | Predicts Airbnb prices | MAE **€71** vs €97 baseline (**−27%**), R² 0.73 on log price, beats the baseline in all 10 cities |
| **Bad-review classifier** | Flags reviews scoring below 5, from text only | PR-AUC **0.57** vs 0.22 baseline; beats a pretrained DistilBERT (0.86 vs 0.65 on the same sample) |
| **Aspect analysis** | What guests praise and complain about | Cleanliness complaints cost the most: **−2.2 points** |
| **RAG chatbot** | Answers hotel questions with citations | Recommended hotels drew **51% fewer** later complaints about the asked aspect than the city average (vector search alone: −11%); won on 29 of 30 questions |

Every number comes from generated reports (`reports/`), not hand-written claims.

## Engineering highlights

- **Found and measured data leakage.** 76% of Airbnb rows are the same flat
  listed twice (weekday and weekend). A random split would have overstated accuracy by
  up to **32%** and picked the wrong model, so all splits are grouped by listing.
- **Simpson's paradox in the analysis.** Pooled data showed no link between distance and
  price (rho −0.06); within each city it was −0.22 to −0.44.
- **Honest RAG evaluation.** A time split (statistics before Feb 2017, scored on later
  reviews) avoids "marking your own exam".
- **Embeddings capture topic, not opinion**, so liked and disliked text are indexed
  separately ("noisy room" ≈ "quiet room" for an embedding model).
- **Security:** input validation, optional API key with constant-time comparison,
  rate limiting, CORS and trusted-host allow-lists, prompt-injection defence and
  citation checks in the RAG pipeline, pinned model revisions, non-root read-only
  containers, and Bandit, pip-audit and gitleaks in CI, with assessed exceptions documented.
- **Testable by design.** 50 tests on small synthetic data; the API uses dependency
  injection, so its tests need no models or data.

## Architecture

```
Kaggle CSVs ──► ETL (pandas, SQLAlchemy) ──► SQLite / PostgreSQL
                                                │
          ┌─────────────────┬───────────────────┼───────────────────┐
          ▼                 ▼                   ▼                   ▼
   EDA + statistics   Price model (GBM)   NLP: classifier +    Embeddings ──► ChromaDB
   (scipy, reports)   + MLflow tracking   aspect extraction    (MiniLM, offline)
                            │                   │                   │
                            └──────────► FastAPI service ◄──────────┘  (hybrid RAG)
                                               │
                                        Streamlit web app
```

## Data

| Dataset (Kaggle) | Content |
|---|---|
| 515K Hotel Reviews Data in Europe (jiashenliu) | 515k reviews of 1,494 hotels in Amsterdam, Barcelona, London, Milan, Paris, Vienna |
| Airbnb Prices in European Cities (thedevastator) | 51.7k listings in 10 cities, weekdays and weekends |

See [`data/raw/README.md`](data/raw/README.md) for where to put the files.

## Run it

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-nlp.txt
python -m eurostay.load_data            # 1. load data
python -m eurostay.analysis.run_eda     # 2. analysis report
python -m eurostay.ml.train             # 3. price model
python -m eurostay.nlp.aspects          # 4. aspect statistics
python -m eurostay.nlp.classifier       #    bad-review classifier
python -m eurostay.rag.index            # 5. vector index (~25 min on a CPU)
python -m eurostay.rag.evaluate         #    RAG evaluation
python -m pytest                        # tests
```

Web app and API (two terminals), then open http://localhost:8501 (API docs at http://localhost:8000/docs):

```powershell
uvicorn eurostay.api.main:app --port 8000
```

```powershell
streamlit run frontend/app.py
```

With Docker, after the steps above:

```powershell
docker compose up -d --build api web
```

### Live demo (Streamlit Community Cloud, free)

Running at **https://eurostay-ai.streamlit.app**.

`demo/streamlit_app.py` runs the whole app in one process (the FastAPI app is called
in-process, so validation and security checks still apply), uses the ONNX version of the
embedding model (no PyTorch; verified identical top-10 search results), and downloads the
models, vector index and a 1.3 MB database from the Hugging Face dataset
[`MAryaan/eurostay-ai-demo-data`](https://huggingface.co/datasets/MAryaan/eurostay-ai-demo-data),
pinned to an exact commit. Deploy on share.streamlit.io with main file `demo/streamlit_app.py` and Python 3.12.

Options (see `.env.example`): `API_KEY`, `RATE_LIMIT_PER_MINUTE`, `CHROMA_DIR` (on Windows, keep it a short path),
`MLFLOW_TRACKING_URI=sqlite:///mlflow.db` to track experiments in MLflow.

## Step-by-step guides

Each step has a full explanation of concepts, decisions and pitfalls:

1. [Setup and data loading (ETL)](docs/01-setup-and-data-loading.md)
2. [Exploratory data analysis](docs/02-exploratory-data-analysis.md)
3. [Machine learning](docs/03-machine-learning.md)
4. [NLP](docs/04-nlp.md)
5. [Embeddings and RAG](docs/05-rag.md)
6. [API, web app and Docker](docs/06-api-web-docker.md)
7. [Security, CI/CD and MLflow](docs/07-security-ci-mlflow.md)

## Project structure

```
eurostay/        Python package: load_data, analysis/, ml/, nlp/, rag/, api/, tracking.py
frontend/        Streamlit web app
tests/           50 tests (pytest)
reports/         generated reports and charts
docs/            step-by-step guides
docker/          Dockerfiles        .github/   CI workflow + Dependabot
security/        assessed and accepted vulnerabilities
```

## License

Code: [MIT](LICENSE). The Kaggle datasets are not included in this repository and keep
their own licences; check each dataset's page before reusing the data or the generated reports.

## Limitations

- Hotel reviews are from 2015–2017 and cover 6 cities; Airbnb data covers 10 cities.
- The vector index uses a sample of 30 reviews per hotel; complaint statistics use all reviews.
- The optional Claude answer mode (`--llm claude`) is implemented but not yet tested with an API key.
- The Docker images and the CI workflow are written and checked but haven't yet run (no Docker on the development machine).
- One accepted dependency risk remains: chromadb's known issues affect only its network-server mode,
  which this project doesn't use, and no fixed version exists yet (see [`security/accepted-vulns.txt`](security/accepted-vulns.txt)).
