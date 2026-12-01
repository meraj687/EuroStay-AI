"""API tests with fake services: fast, and no data or model files needed."""
import pytest
from fastapi.testclient import TestClient

from eurostay.api.main import Services, create_app
from eurostay.ml.predict import EXAMPLE


def fake_price(listing: dict) -> float:
    if listing["city"] not in {"Berlin", "Paris"}:
        raise ValueError(f"Listing 0: unknown city {listing['city']!r}")
    return 250.0


def fake_ask(question: str, k: int) -> dict:
    return {"answer": f"Top hotels for {question} [R1]", "city": "Vienna", "aspects": ["noise"],
            "hotels": [{"name": "Calm Inn"}][:k], "invalid_citations": []}


def make_client(**kwargs) -> TestClient:
    services = Services(price=fake_price, classify=lambda p, n: {"p_bad": 0.9, "is_bad": True},
                        ask=fake_ask, cities=["Vienna"])
    return TestClient(create_app(services, **kwargs))


@pytest.fixture
def client():
    return make_client()


def test_health_reports_features(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["features"] == {"price": True, "classify": True, "ask": True}
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_price(client):
    r = client.post("/price", json=EXAMPLE)
    assert r.status_code == 200 and r.json()["price_eur"] == 250.0


def test_price_rejects_invalid_values(client):
    r = client.post("/price", json={**EXAMPLE, "bedrooms": -3})
    assert r.status_code == 422                       # caught by validation, model never called


def test_price_unknown_city_gives_clear_error(client):
    r = client.post("/price", json={**EXAMPLE, "city": "Atlantis"})
    assert r.status_code == 422 and "unknown city" in r.json()["detail"]


def test_classify_needs_some_text(client):
    assert client.post("/review/classify", json={"positive": " ", "negative": ""}).status_code == 422
    r = client.post("/review/classify", json={"negative": "Dirty room, rude staff"})
    assert r.json() == {"p_bad": 0.9, "is_bad": True}


def test_ask_validates_length(client):
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    r = client.post("/ask", json={"question": "quiet hotel in Vienna", "max_hotels": 1})
    assert r.status_code == 200 and r.json()["hotels"] == [{"name": "Calm Inn"}]


def test_missing_feature_returns_503():
    client = TestClient(create_app(Services(errors={"ask": "no index"})))
    r = client.post("/ask", json={"question": "quiet hotel in Vienna"})
    assert r.status_code == 503 and "no index" not in r.text    # internal reason isn't leaked


def test_api_key_required_when_configured():
    client = make_client(api_key="s3cret")
    assert client.get("/cities").status_code == 401
    assert client.get("/cities", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/cities", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200              # health stays open for monitoring


def test_rate_limit():
    client = make_client(rate_limit=3)
    codes = [client.get("/cities").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_unknown_host_header_is_rejected():
    client = make_client(allowed_hosts=["localhost", "api"])
    assert client.get("/health", headers={"Host": "localhost"}).status_code == 200
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_unexpected_errors_hide_details():
    def broken(question, k):
        raise RuntimeError("secret path C:/internal/db.sqlite")
    client = TestClient(create_app(Services(ask=broken)), raise_server_exceptions=False)
    r = client.post("/ask", json={"question": "quiet hotel"})
    assert r.status_code == 500 and "secret" not in r.text
