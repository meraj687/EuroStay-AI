"""EuroStay REST API.

    uvicorn eurostay.api.main:app --port 8000        # then open http://localhost:8000/docs

Endpoints:
    GET  /health            is the service up, which features are loaded
    GET  /cities            cities with hotel reviews
    POST /price             predict an Airbnb listing's price      (Step 3 model)
    POST /review/classify   probability a review is bad            (Step 4 model)
    POST /ask               hotel question -> answer with citations (Step 5 RAG)

Security built in:
    - input validation on every request (schemas.py)
    - optional API key: set API_KEY and every call needs the X-API-Key header
    - rate limiting per client (RATE_LIMIT_PER_MINUTE, default 60)
    - CORS only for listed origins (CORS_ORIGINS)
    - errors never expose stack traces or file paths
    - security headers on every response

Design: the API receives its "services" (functions that do the real work)
instead of loading models itself. Production uses the real models; tests pass
small fakes, so they run in seconds with no data or model files.

(No `from __future__ import annotations` here on purpose: FastAPI reads the
type hints of dependencies at runtime, and for callable objects like
RateLimiter it can't resolve hints stored as text.)
"""
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from eurostay.api.schemas import (
    AskRequest,
    AskResponse,
    Listing,
    PriceResponse,
    ReviewRequest,
    ReviewResponse,
)

log = logging.getLogger("eurostay.api")


# ---------------------------------------------------------------------------
# Services: the real work, swappable for tests
# ---------------------------------------------------------------------------

@dataclass
class Services:
    price: Callable[[dict], float] | None = None
    classify: Callable[[str, str], dict] | None = None
    ask: Callable[[str, int], dict] | None = None
    cities: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)  # feature -> why it isn't available


def load_services() -> Services:
    """Load every feature that can be loaded; record why the others can't."""
    s = Services()
    try:
        from eurostay.ml.predict import load_model, predict_prices

        load_model()
        s.price = lambda listing: predict_prices([listing])[0]
    except Exception as e:  # noqa: BLE001 - one missing model must not stop the whole API
        s.errors["price"] = f"{type(e).__name__}: {e}"
    try:
        from eurostay.config import PROJECT_ROOT
        from eurostay.nlp.classifier import load_classifier, predict_bad_review

        load_classifier(PROJECT_ROOT / "models" / "bad_review_classifier.joblib")
        s.classify = predict_bad_review
    except Exception as e:  # noqa: BLE001
        s.errors["classify"] = f"{type(e).__name__}: {e}"
    try:
        from sqlalchemy import create_engine

        import eurostay.rag  # noqa: F401  (sets offline / no-TensorFlow environment first)
        from eurostay.config import settings
        from eurostay.rag.answer import answer
        from eurostay.rag.index import embed, get_collection
        from eurostay.rag.retrieve import load_context, retrieve

        ctx = load_context(create_engine(settings.database_url.get_secret_value()))
        collection = get_collection()
        embed(["warm-up"])  # load the embedding model now, not on the first user's request
        s.ask = lambda q, k: answer(retrieve(q, ctx, k=k, collection=collection))
        s.cities = ctx.cities
    except Exception as e:  # noqa: BLE001
        s.errors["ask"] = f"{type(e).__name__}: {e}"
    for feature, reason in s.errors.items():
        log.warning("Feature '%s' unavailable: %s", feature, reason)
    return s


# ---------------------------------------------------------------------------
# Security helpers
# ---------------------------------------------------------------------------

class RateLimiter:
    """Sliding window: at most `limit` requests per client in the last 60 seconds.

    Kept in memory, so it works for a single API process. With several
    processes or servers you'd keep the counters in a shared store like Redis.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.hits: dict[str, deque] = defaultdict(deque)

    def __call__(self, request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = self.hits[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.limit:
            raise HTTPException(429, "Too many requests. Try again in a minute.")
        window.append(now)


def api_key_checker(expected: str | None):
    def check(request: Request) -> None:
        if expected is None:
            return  # no key configured: open API (fine on your own computer)
        given = request.headers.get("X-API-Key", "")
        # compare_digest takes the same time for any wrong key, so attackers
        # can't guess the key character by character from response times.
        if not secrets.compare_digest(given.encode(), expected.encode()):
            raise HTTPException(401, "Missing or invalid API key.")
    return check


def _require(feature: Callable | None, name: str, services: Services) -> Callable:
    if feature is None:
        raise HTTPException(503, f"The '{name}' feature isn't available on this server.")
    return feature


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(services: Services | None = None, api_key: str | None = None,
               rate_limit: int = 60, cors_origins: list[str] | None = None,
               allowed_hosts: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="EuroStay AI API", version="1.0.0",
                  description="Airbnb price prediction, review classification and a hotel chatbot "
                              "for European cities.")
    app.state.services = services if services is not None else load_services()
    guard = [Depends(api_key_checker(api_key)), Depends(RateLimiter(rate_limit))]

    app.add_middleware(CORSMiddleware, allow_origins=cors_origins or [], allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])
    if allowed_hosts:
        # Reject requests whose Host header isn't one of ours (400). Blocks
        # Host-header injection tricks, e.g. making generated URLs point elsewhere.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"   # don't guess content types
        response.headers["X-Frame-Options"] = "DENY"             # can't be embedded in other sites
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        log.exception("Unhandled error on %s", request.url.path)  # full details in the server log only
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @app.get("/health")
    def health():
        s: Services = app.state.services
        return {"status": "ok",
                "features": {"price": s.price is not None, "classify": s.classify is not None,
                             "ask": s.ask is not None}}

    @app.get("/cities", dependencies=guard)
    def cities():
        return {"hotel_review_cities": app.state.services.cities}

    @app.post("/price", response_model=PriceResponse, dependencies=guard)
    def price(listing: Listing):
        s: Services = app.state.services
        predict = _require(s.price, "price", s)
        try:
            value = predict(listing.model_dump())
        except ValueError as e:  # e.g. unknown city: the model's own clear message
            raise HTTPException(422, str(e)) from None
        return PriceResponse(price_eur=value, model="HistGradientBoostingRegressor on log(price)")

    @app.post("/review/classify", response_model=ReviewResponse, dependencies=guard)
    def classify(review: ReviewRequest):
        s: Services = app.state.services
        if not (review.positive.strip() or review.negative.strip()):
            raise HTTPException(422, "Provide at least one of 'positive' or 'negative'.")
        return ReviewResponse(**_require(s.classify, "classify", s)(review.positive, review.negative))

    @app.post("/ask", response_model=AskResponse, dependencies=guard)
    def ask(req: AskRequest):
        s: Services = app.state.services
        result = _require(s.ask, "ask", s)(req.question, req.max_hotels)
        return AskResponse(**{k: result[k] for k in AskResponse.model_fields})

    return app


def _app_from_env() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]
    hosts = [h.strip() for h in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,api").split(",") if h.strip()]
    return create_app(api_key=os.getenv("API_KEY") or None,
                      rate_limit=int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")), cors_origins=origins,
                      allowed_hosts=hosts)


# Created only when uvicorn imports `eurostay.api.main:app`, not when tests import create_app.
def __getattr__(name: str):
    if name == "app":
        globals()["app"] = _app_from_env()
        return globals()["app"]
    raise AttributeError(name)
