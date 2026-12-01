# Step 6: API, web app and Docker

Steps 1–5 produced models and a chatbot that run from the command line. A real
product needs:
- an **API**, so any program (website, mobile app, another service) can use them
- a **user interface** for people
- **packaging (Docker)**, so it runs the same way on any machine or server

```
 Browser ──► Streamlit web app ──HTTP/JSON──► FastAPI service ──► price model (Step 3)
 (:8501)      frontend/app.py                  (:8000)          ──► review classifier (Step 4)
                                                                ──► RAG chatbot (Step 5) ──► SQLite + ChromaDB
```

Run it without Docker (two terminals):
```
uvicorn eurostay.api.main:app --port 8000      # API + docs at http://localhost:8000/docs
streamlit run frontend/app.py                  # web app at http://localhost:8501
```

---

## 1. Files

| File | Job |
|---|---|
| `eurostay/api/schemas.py` | Shape and allowed ranges of every request and response |
| `eurostay/api/main.py` | The API: endpoints, security, error handling, service loading |
| `frontend/app.py` | Streamlit web app with 3 tabs; talks only to the API |
| `tests/test_api.py` | 10 API tests with fake services (3.7 seconds) |
| `docker/api.Dockerfile` | API image (CPU-only PyTorch, embedding model baked in) |
| `docker/web.Dockerfile` | Small web-app image |
| `docker-compose.yml` | Runs API + web (+ optional PostgreSQL and ETL) together |
| `requirements-api.txt` | Libraries for the API image |

---

## 2. The API (FastAPI)

**REST API:** programs send HTTP requests with JSON and get JSON back.
**FastAPI** builds one from Python functions and automatically creates
**interactive documentation** at `/docs`, where you can try every endpoint in the browser.

| Endpoint | Does | Example result |
|---|---|---|
| `GET /health` | Is it up? Which features are loaded? | `{"status":"ok","features":{"price":true,...}}` |
| `GET /cities` | Cities with hotel reviews | Amsterdam, Barcelona, ... |
| `POST /price` | Airbnb price for a listing | `{"price_eur": 389.15}` |
| `POST /review/classify` | Is this a bad review? | `{"p_bad": 0.997, "is_bad": true}` |
| `POST /ask` | Hotel question → answer with citations | ranked hotels + quotes |

**Real measured responses** (local run): price 689 ms on the first call, then fast;
review check 22–37 ms; chatbot about 3.4 s (embedding + 6 vector searches).

### Validation (schemas.py)
**Pydantic** checks every request *before* our code runs: types, required fields, ranges
(`bedrooms` 0–10, `question` 3–500 characters, review text up to 5,000).
`bedrooms: -3` → **422** error explaining exactly what's wrong; the model is never called.
Size limits also protect against someone sending megabytes of text.

### Dependency injection: the key design choice
`create_app(services)` receives the functions that do the real work:
- **Production:** `load_services()` loads the real models once, at startup.
- **Tests:** small fake functions → **10 tests in 3.7 seconds**, no data or models needed, so they'll run in CI (Step 7).

`load_services()` loads each feature separately. If one model is missing, the
others still work, `/health` shows what's missing, and that endpoint answers
**503 "not available"**. The embedding model is "warmed up" at startup, so the
first user doesn't wait for it to load.

---

## 3. API security

| Protection | How | Why |
|---|---|---|
| **Input validation** | Pydantic schemas with ranges and max lengths | Bad or huge input never reaches the models |
| **API key (optional)** | Set `API_KEY`; requests need header `X-API-Key` | Only your clients can use it. Compared with `secrets.compare_digest`, which takes the same time for any wrong key, so it can't be guessed from response times (timing attack) |
| **Rate limiting** | Max `RATE_LIMIT_PER_MINUTE` (60) requests per client, sliding window | Stops abuse and runaway costs. Our own ~20-line implementation; it works for one process (several servers would share counters in Redis) |
| **CORS allow-list** | Only `http://localhost:8501` by default | Other websites' JavaScript can't call your API from a visitor's browser |
| **No leaked details** | Unexpected errors → `500 "Internal server error."`; details only in the server log | Stack traces reveal file paths and code, useful to attackers |
| **Security headers** | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` | Browser-side protections (e.g. against click-jacking) |
| **`/health` stays open** | No key, no rate limit | Monitoring tools and Docker health checks must reach it |

Each one has a test in `tests/test_api.py`, e.g. *"an error mentioning a secret path
returns 500 without the word 'secret'"*.

---

## 4. The web app (Streamlit)

**Streamlit** turns a Python script into a web app: widgets like `st.text_input`
and `st.button` become a page, and the script re-runs on each interaction.

Three tabs: **Ask about hotels** (results with complaint rates, praise and
warnings, each with its review id), **Airbnb price estimate** (form → price),
and **Review checker**.

**Why it only talks to the API:** the frontend has no models and no database
access. It can be redesigned, replaced (say with a React site or a mobile app)
or scaled without touching the ML. It also handles API problems kindly: "Can't
reach the API", "Too many requests", or the API's own validation message.

**Tested in the browser:** the chatbot tab showed the same Vienna results as the
command line; the price tab returned €232 for the default Berlin listing.

---

## 5. Docker

**Image** = a packaged app with its own Python and libraries. **Container** = a running image.
**Docker Compose** = runs several containers together from one file.

### The API image (`docker/api.Dockerfile`)
| Choice | Why |
|---|---|
| **Multi-stage build** | Build tools and pip caches stay in stage 1; the final image is smaller |
| **CPU-only PyTorch** | ~200 MB instead of ~2 GB; the API doesn't need a GPU |
| **Embedding model downloaded at build time** | The running container needs **no internet** (`HF_HUB_OFFLINE=1`) |
| **Models, database and index mounted, not copied** | Retraining doesn't require rebuilding the image; the image holds code only |
| **Non-root user** | A bug or attack inside the container has fewer rights |
| **`HEALTHCHECK`** | Docker knows when the API is really ready (models loaded), not just started |

### docker-compose.yml
| Setting | Meaning |
|---|---|
| `ports: "127.0.0.1:8000:8000"` | Reachable only from your own computer, not your network |
| `internal` network with `internal: true` | No internet access for the database and ETL job |
| `read_only: true` + `tmpfs: /tmp` | The API container can't modify its own files |
| `./models:/app/models:ro` | Models mounted read-only |
| `cap_drop: [ALL]`, `no-new-privileges` | Remove Linux privileges the services don't need |
| `deploy.resources.limits` | API capped at 2 CPUs and 3 GB RAM, so it can't take over the machine |
| `depends_on: condition: service_healthy` | The web app starts only once the API's health check passes |
| `profiles: ["postgres"]` | PostgreSQL and the ETL job only start when asked for |
| `API_URL: http://api:8000` | Inside Docker, containers reach each other by **service name** |

### Status: written, not yet run
Docker isn't installed on this computer, so the Docker files were **checked but not
executed**: the Compose file parses and its services, networks, ports and mounts
are as intended, but no image has been built. After installing Docker Desktop:
```
docker compose up -d --build api web
```
The first build downloads PyTorch and the embedding model (a few minutes).

---

## 6. Problems solved along the way

1. **FastAPI couldn't read my rate limiter's type hints.** With
   `from __future__ import annotations`, hints are stored as text, and FastAPI
   couldn't resolve `Request` for a callable *object*. Fix: removed that import
   (not needed on Python 3.12).
2. **The review classifier reloaded from disk on every call.** Fine for a script,
   slow for an API. Fix: `load_classifier()` is cached, so it loads once.
3. **The browser opened before the servers were ready.** The API loads three models
   (~20 s), so tests now wait for `/health` before sending requests.

---

## 7. What you can say in an interview

> "I served three models through a FastAPI service with Pydantic validation,
> optional API-key auth with constant-time comparison, per-client rate limiting,
> a CORS allow-list and error responses that never leak internals, each covered
> by tests. The API uses dependency injection, so its 10 tests run in under 4
> seconds with fake services and no model files. A Streamlit frontend talks only
> to the API. Both are containerised: multi-stage builds, CPU-only PyTorch,
> non-root users, read-only containers, health checks, an internal network,
> and ports bound to localhost."

---

## 8. Next step

**Step 7: security review, CI/CD and MLflow.** GitHub Actions runs the tests and
security scanners (Bandit, pip-audit, gitleaks) on every push, MLflow tracks
experiments, and the project gets ready for GitHub with a polished README.
