"""The whole flow, from CSV files to stored recommendations."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.data_generator import generate_stockout_dataset, make_messy
from src.data_validation import DataValidationError
from src.database import (
    DailySale, PurchaseOrder, RecommendationRun, get_engine, latest_recommendations,
)
from src.pipeline import main, run_pipeline, validate_and_clean

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def store():
    return generate_stockout_dataset(300, seed=11)


@pytest.fixture
def folder(store, tmp_path):
    store.sales.to_csv(tmp_path / "sales_history.csv", index=False)
    store.products.to_csv(tmp_path / "products.csv", index=False)
    store.orders.to_csv(tmp_path / "lead_times.csv", index=False)
    make_messy(store.sales, seed=1).to_csv(tmp_path / "messy.csv", index=False)
    return tmp_path


@pytest.fixture
def url(tmp_path):
    return f"sqlite:///{(tmp_path / 'pipeline.db').as_posix()}"


def arguments(folder, url, *extra):
    return ["--data", str(folder), "--database-url", url, "--paths", "200",
            "--reports", str(folder / "reports"), *extra]


def count(url, table):
    engine = get_engine(url)
    with Session(engine) as session:
        total = session.scalar(select(func.count()).select_from(table))
    engine.dispose()
    return total


def test_cli_is_idempotent_and_audited(folder, url, capsys):
    assert main(arguments(folder, url)) == 0
    first = [count(url, t) for t in (DailySale, PurchaseOrder, RecommendationRun)]
    assert first[0] == 1500 and first[2] == 5
    assert main(arguments(folder, url, "--sales", str(folder / "messy.csv"))) == 0
    assert [count(url, t) for t in (DailySale, PurchaseOrder)] == first[:2]
    assert count(url, RecommendationRun) == 10
    output = capsys.readouterr().out
    assert "Craft beer" in output and "ended without stock" in output

    engine = get_engine(url)
    with Session(engine) as session:
        latest = latest_recommendations(session)
        assert len(latest) == 5 and len({r.batch_id for r in latest}) == 1
        run = latest[0]
        assert run.parameters["n_paths"] == 200 and run.parameters["censoring"] == "mle"
        assert run.censored_days > 0 and run.mean_daily_demand > run.observed_mean_sales
        assert 0 < run.data_quality_score < 100 and run.created_at is not None
    engine.dispose()

    reports = json.loads((folder / "reports" / "data_quality.json").read_text("utf-8"))
    assert [r["dataset"] for r in reports] == ["sales", "products", "orders"]
    assert "Rows discarded" in (folder / "reports" / "data_quality.md").read_text("utf-8")
    assert "reason" in pd.read_csv(folder / "reports" / "discarded_sales.csv")


def test_cli_as_a_module_uses_database_url(folder, url):
    result = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "--data", str(folder), "--paths", "50",
         "--reports", str(folder / "reports")],
        cwd=ROOT, env=os.environ | {"DATABASE_URL": url}, capture_output=True, text=True,
        encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "5 new products" in result.stdout and count(url, RecommendationRun) == 5


def test_cli_errors(folder, url, capsys):
    assert main(arguments(folder / "nowhere", url)) == 2
    assert main(arguments(folder, url, "--sales", str(folder / "products.csv"))) == 2
    assert main(arguments(folder, url, "--service-level", "95")) == 2
    messy = ["--sales", str(folder / "messy.csv")]
    assert main(arguments(folder, url, *messy, "--min-quality", "99.9")) == 2
    assert capsys.readouterr().err.count("error:") == 4
    assert not (folder / "pipeline.db").exists()  # nothing was stored


def test_unknown_products_are_reported_not_stored(store):
    data = validate_and_clean(store.sales, store.products.iloc[:2], store.orders)
    assert set(data.sales.data["product_id"]) == {"P001", "P002"}
    assert data.sales.report.issues[-1].code == "unknown_products" and data.score < 90
    with pytest.raises(DataValidationError, match="No sale belongs"):
        validate_and_clean(store.sales, store.products.assign(
            product_id=[f"X{i}" for i in range(5)]), store.orders)


def test_product_codes_match_whatever_their_case(store):
    lower = store.products.assign(product_id=store.products["product_id"].str.lower())
    data = validate_and_clean(store.sales, lower, store.orders)
    assert set(data.sales.data["product_id"]) == set(lower["product_id"])
    assert len(data.orders.data) == len(store.orders)


def test_incoming_orders_and_products_without_lead_times(store, url):
    milk = store.products["product_id"] == "P001"
    products = store.products.assign(current_stock=0)
    transit = pd.DataFrame({"order_id": ["new"], "product_id": ["P001"], "receipt_date": [pd.NaT],
                            "order_date": [store.sales["date"].max()], "quantity": [100_000]})
    orders = pd.concat([store.orders[store.orders["product_id"] == "P001"], transit])
    result = run_pipeline(store.sales, products, orders, url=url, n_paths=100)
    assert milk.any() and result.runs.index.tolist() == ["P001"]
    assert result.runs.loc["P001", "on_order"] >= 100_000
    assert result.runs.loc["P001", "order_today"] == 0  # enough is already on its way
    assert set(result.skipped) == {"P002", "P003", "P004", "P005"}


def test_correction_raises_the_reorder_point(store, url):
    def total(method):
        return run_pipeline(store.sales, store.products, store.orders, url=url, n_paths=1000,
                            censoring=method).runs

    naive, corrected = total("ignore"), total("mle")
    assert (corrected["mean_daily_demand"] >= naive["mean_daily_demand"]).all()
    assert corrected["reorder_point"].sum() > naive["reorder_point"].sum()
