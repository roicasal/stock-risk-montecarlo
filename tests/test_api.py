"""Every endpoint, through HTTP and against a real database.

SQLite by default. With ``TEST_POSTGRES_URL``, an empty and disposable database, also on
PostgreSQL: its tables are dropped.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from src.api import create_app
from src.database import Base, get_engine
from src.pipeline import validate_and_clean
from src.portfolio import load_products, store_products

DATA = Path(__file__).resolve().parents[1] / "data" / "stockouts"
FILES = {"sales": "sales_history.csv", "products": "products.csv", "orders": "lead_times.csv"}
BACKENDS = ["sqlite", "postgresql"]


def make_url(backend, folder):
    if backend == "sqlite":
        return f"sqlite:///{(folder / 'api.db').as_posix()}"
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    engine = get_engine(url)
    Base.metadata.drop_all(engine)
    engine.dispose()
    return url


def files(**contents):
    return {name: (f"{name}.csv", content, "text/csv") for name, content in contents.items()}


SAMPLE = files(**{name: (DATA / file).read_bytes() for name, file in FILES.items()})


@pytest.fixture(params=BACKENDS)
def client(request, tmp_path):
    """An empty database."""
    return TestClient(create_app(make_url(request.param, tmp_path)))


@pytest.fixture(scope="module", params=BACKENDS)
def url(request, tmp_path_factory):
    return make_url(request.param, tmp_path_factory.mktemp("api"))


@pytest.fixture(scope="module")
def loaded(url):
    """The sample store. Tests that use it must not write."""
    client = TestClient(create_app(url))
    response = client.post("/ingest", files=SAMPLE)
    assert response.status_code == 200, response.text
    assert response.json()["new_rows"] == {"products": 5, "sales": 3650, "orders": 84}
    return client


# --- service --------------------------------------------------------------------

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == response.json()["database"] == "ok"
    assert response.json()["dialect"] in BACKENDS


def test_unreachable_database_is_503_without_leaking_the_url():
    broken = TestClient(create_app("postgresql://someone:hunter2@127.0.0.1:1/none"))
    for response in (broken.get("/health"), broken.get("/products/A/forecast"),
                     broken.post("/optimize", json={})):
        assert response.status_code == 503
        assert "hunter2" not in response.text
    assert broken.get("/health").json()["database"] == "unreachable"


def test_documentation(client):
    assert client.get("/docs").status_code == 200
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/health", "/ingest", "/products/{sku}/forecast", "/optimize", "/auth/install",
        "/auth/callback", "/sync", "/settings", "/webhooks/app/uninstalled",
        "/webhooks/orders/create", "/webhooks/customers/data_request",
        "/webhooks/customers/redact", "/webhooks/shop/redact"}


# --- ingest ---------------------------------------------------------------------

def test_ingest_is_idempotent(client):
    assert client.post("/ingest", files=SAMPLE).json()["new_rows"]["sales"] == 3650
    before = client.get("/products/P001/forecast").json()
    again = client.post("/ingest", files=SAMPLE).json()
    assert again["new_rows"] == {"products": 0, "sales": 0, "orders": 0}
    assert again["data_quality_score"] == 100 and len(again["reports"]) == 3
    assert client.get("/products/P001/forecast").json() == before


def small(**extra):
    days = pd.date_range("2025-01-01", periods=20)
    rows = "\n".join(f"{d:%Y-%m-%d},a,{4 + i % 3}" for i, d in enumerate(days))
    return files(sales=("date,product,sales\n" + rows).encode(),
                 products=b"sku,name,cost,stock\nA,Coffee,2,7", **extra)


def test_files_can_arrive_separately(client):
    first = small()
    response = client.post("/ingest", files={"sales": first["sales"]})
    assert response.status_code == 422 and "no products yet" in response.json()["detail"]
    assert client.post("/ingest", files={"products": first["products"]}).status_code == 200
    loaded = client.post("/ingest", files={"sales": first["sales"]})  # sku "a" is product "A"
    assert loaded.json()["new_rows"] == {"sales": 20}
    fixed = files(sales=b"date,product,sales\n2025-01-01,A,40\n2025-01-21,A,5")
    assert client.post("/ingest", files=fixed).json()["new_rows"] == {"sales": 1}
    demand = client.get("/products/A/forecast").json()["demand"]
    assert demand["history_days"] == 21
    assert demand["observed_mean"] == pytest.approx((sum(4 + i % 3 for i in range(20)) + 41) / 21)


def test_rejected_loads_store_nothing(client):
    bad_orders = client.post("/ingest", files=small(orders=b"not,a\nvalid,file"))
    assert bad_orders.status_code == 422
    dirty = small()
    dirty["sales"] = ("s.csv", dirty["sales"][1] + b"\nnonsense,A,3\n2025-01-02,A,-x", "text/csv")
    picky = client.post("/ingest", params={"min_quality": 99.9}, files=dirty)
    assert picky.status_code == 422 and "Data quality" in picky.json()["detail"]
    assert client.get("/products/A/forecast").status_code == 404
    accepted = client.post("/ingest", files=dirty)
    assert accepted.status_code == 200 and accepted.json()["data_quality_score"] < 100


@pytest.mark.parametrize("content", [b"", b"\x00\xff\xfe\x01binary", b"a,b\n1,2"])
def test_unusable_file(client, content):
    response = client.post("/ingest", files=files(products=content))
    assert response.status_code == 422 and response.json()["detail"]


def test_ingest_without_files(client):
    assert client.post("/ingest").status_code == 422


def test_sales_of_unknown_products_are_refused(client):
    client.post("/ingest", files={"products": small()["products"]})
    response = client.post("/ingest", files=files(sales=b"date,product,sales\n2025-01-01,Z,4"))
    assert response.status_code == 422 and "known product" in response.json()["detail"]


def test_file_too_large(client, monkeypatch):
    monkeypatch.setattr("src.api.MAX_FILE_MB", 0)
    assert client.post("/ingest", files=small()).status_code == 413


# --- forecast -------------------------------------------------------------------

def test_database_and_files_give_the_same_products(loaded, url):
    expected = store_products(validate_and_clean(*(DATA / name for name in FILES.values())))
    engine = get_engine(url)
    with Session(engine) as session:
        actual, skipped = load_products(session)
    engine.dispose()
    assert not skipped and list(actual) == sorted(expected)
    for pid, product in actual.items():
        other = expected[pid]
        np.testing.assert_array_equal(product.sales, other.sales)
        np.testing.assert_array_equal(product.available, other.available)
        assert sorted(product.lead_times) == sorted(other.lead_times)
        assert sorted(product.pending) == sorted(other.pending)
        assert (product.today, product.n_censored) == (other.today, other.n_censored)


def test_forecast(loaded):
    body = loaded.get("/products/P001/forecast", params={"days": 10}).json()
    demand = body["demand"]
    assert demand["censored_days"] == 102
    assert demand["corrected_mean"] > 1.1 * demand["observed_mean"]
    assert demand["correction"] == pytest.approx(
        demand["corrected_mean"] / demand["observed_mean"] - 1)
    assert body["model"]["kind"] == "poisson" and len(body["model"]["weekday_means"]) == 7
    assert [d["date"] for d in body["forecast"]] == [
        f"{d:%Y-%m-%d}" for d in pd.date_range("2025-12-31", periods=10)]
    assert all(d["p10"] <= d["p50"] <= d["p90"] for d in body["forecast"])
    assert body["drift"]["status"] == "ok" and body["drift"]["product_id"] == "P001"


def test_forecast_on_recent_history_only(loaded):
    body = loaded.get("/products/P002/forecast", params={"history_days": 60}).json()
    assert body["demand"]["history_days"] <= 60
    assert body["drift"]["reference_days"] > 600  # drift still sees everything


def test_forecast_reports_drift(client):
    days = pd.date_range("2024-01-01", periods=400)
    demand = np.random.default_rng(0).poisson(np.where(np.arange(400) < 344, 10, 18))
    rows = "\n".join(f"{d:%Y-%m-%d},A,{x}" for d, x in zip(days, demand))
    client.post("/ingest", files=small() | files(sales=("date,sku,sales\n" + rows).encode()))
    drift = client.get("/products/A/forecast").json()["drift"]
    assert drift["status"] == "retrain_needed" and "higher" in drift["explanation"]


@pytest.mark.parametrize("sku", ["nope", "p001", "%00", "'; drop table products;--"])
def test_unknown_product(loaded, sku):
    assert loaded.get(f"/products/{sku}/forecast").status_code in (404, 422)


def test_product_without_enough_sales(client):
    client.post("/ingest", files={"products": small()["products"]})
    assert client.get("/products/A/forecast").status_code == 409
    client.post("/ingest", files=files(sales=b"date,product,sales\n2025-01-01,A,4"))
    assert "at least 14" in client.get("/products/A/forecast").json()["detail"]
    assert client.post("/optimize", json={}).status_code == 409


@pytest.mark.parametrize("params", [{"days": 0}, {"days": 91}, {"history_days": 3}])
def test_forecast_parameters_are_validated(loaded, params):
    assert loaded.get("/products/P001/forecast", params=params).status_code == 422


# --- optimize -------------------------------------------------------------------

def test_optimize_respects_the_limits(loaded):
    body = loaded.post("/optimize", json={"max_budget": 1000, "max_volume": 2.8}).json()
    assert 0 < body["spend"] <= 1000 and body["volume_used"] <= 2.8
    assert body["spend"] == pytest.approx(sum(line["spend"] for line in body["orders"]))
    assert body["is_optimal"] and not body["target_met"] and body["extra_budget"] > 0
    assert len(body["orders"]) == 5
    policies = {p["policy"]: p for p in body["policies"]}
    assert policies["optimized"]["margin_saved"] >= policies["trimmed"]["margin_saved"]
    idle = body["idle_stock"]
    assert [i["product_id"] for i in idle] == ["P004"] and idle[0]["releasable_capital"] > 0


def test_optimize_without_limits_meets_the_target(loaded):
    body = loaded.post("/optimize", json={}).json()
    assert body["target_met"] and body["extra_budget"] == 0
    assert all(line["risk_after"] <= 0.05 for line in body["orders"])


def test_optimize_is_reproducible(loaded):
    first, second = (loaded.post("/optimize", json={"max_budget": 700}).json() for _ in range(2))
    assert first == second


def test_optimize_with_missing_optional_data(client):
    client.post("/ingest", files=small())  # no price, volume, boxes nor supplier orders
    body = client.post("/optimize", json={"max_budget": 100}).json()
    assert body["orders"][0]["order_qty"] > 0
    assert any("lead time of 7 days" in w for w in body["warnings"])


@pytest.mark.parametrize("body", [
    {"max_budget": -1}, {"max_volume": "many"}, {"service_level": 1}, {"budget": 1000},
    {"review_days": 0},
])
def test_optimize_request_is_validated(loaded, body):
    assert loaded.post("/optimize", json=body).status_code == 422
