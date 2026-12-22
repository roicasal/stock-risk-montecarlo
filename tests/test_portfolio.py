"""From files to the plan: optional attributes, uploads, exports and command line."""

import re
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from src.data_generator import generate_stockout_dataset
from src.data_validation import DataValidationError, clean_products
from src.database import Product, default_shop, get_engine, upsert_products
from src.i18n import TEXTS, Translator
from src.optimizer import optimize_portfolio
from src.pipeline import validate_and_clean
from src.planning import UploadError
from src.portfolio import analyze_store, main, plan_to_csv, read_upload, store_products

ROOT = Path(__file__).resolve().parents[1]
NEW = ["unit_price", "unit_volume", "min_order_qty", "order_multiple"]
SALES = b"date,product,sales\n" + b"\n".join(
    b"2025-01-%02d,%s,%d" % (d, p, 3 + d % 4) for d in range(1, 31) for p in (b"A", b"B")
)


# --- optional attributes ---------------------------------------------------------------

def test_old_product_files_leave_the_new_attributes_empty():
    result = clean_products(b"sku,cost,stock\nA,2,5")
    assert result.data[NEW].isna().all().all() and result.report.score == 100


def test_new_attributes_are_read_and_checked():
    result = clean_products((
        "Código;Coste;Precio venta;Volumen m3;Pedido mínimo;Unidades caja\n"
        "A;2;3,50;0,012;24;12\nB;2;-1;-3;2,5;0\n"
    ).encode())
    assert result.data.loc[0, NEW].tolist() == [3.5, 0.012, 24, 12]
    assert result.data.loc[1, NEW].isna().all()
    assert {i.code for i in result.report.issues} >= {f"invalid_{c}" for c in NEW}


def test_old_database_is_upgraded(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE products (product_id VARCHAR(64) PRIMARY KEY, name VARCHAR(255), "
            "unit_cost FLOAT, order_cost FLOAT, holding_rate FLOAT, current_stock INTEGER)"
        ))
        connection.execute(text("INSERT INTO products VALUES ('A', 'Coffee', 2, 30, 0.25, 7)"))
    engine.dispose()

    engine = get_engine(url)
    assert set(NEW) <= {c["name"] for c in inspect(engine).get_columns("products")}
    with Session(engine) as session:
        assert session.get(Product, (default_shop(session).id, "A")).unit_volume is None
        upsert_products(session, clean_products(b"sku,cost,volume,moq\nA,3,0.5,6").data)
        upsert_products(session, clean_products(b"sku,cost\nA,4").data)  # does not know them
        session.commit()
        product = session.get(Product, (default_shop(session).id, "A"))
        assert (product.unit_cost, product.unit_volume, product.min_order_qty) == (4, 0.5, 6)
    engine.dispose()


# --- uploads ---------------------------------------------------------------------------

def test_sales_alone_are_enough():
    data = read_upload(SALES)
    assert data.assumed == ("products", "orders") and len(data.reports) == 1
    store = store_products(data)
    assert list(store) == ["A", "B"] and store["A"].lead_times == ()
    items = analyze_store(store, n_paths=200, default_lead=(4, 1))
    assert optimize_portfolio(items, max_budget=100).spend <= 100


def test_products_and_orders_are_used():
    orders = (b"sku,order_date,receipt_date,quantity\nA,2025-01-02,2025-01-07,5\n"
              b"A,2025-01-25,,40\nB,2025-01-29,,\n")
    store = store_products(read_upload(SALES, b"sku,cost,stock\nA,2,9\nB,3,1", orders))
    assert store["A"].lead_times == (5,) and store["A"].pending == ((5, 40),)
    assert store["B"].pending == () and store["A"].product["current_stock"] == 9


@pytest.mark.parametrize("files, message", [
    ((b"date,product,sales\n2025-01-01,A,many",), "Row 2: sales is not a number"),
    ((b"",), "empty"), ((b"date,product,sales\n2025-01-01,A,3",), "14 days"),
    ((SALES, b"foo,bar\n1,2"), "Missing columns: product_id, unit_cost"),
    ((SALES, b"sku,cost\nZ,2"), "No sale belongs"),
])
def test_unusable_uploads_explain_why(files, message):
    with pytest.raises(UploadError, match=message):
        read_upload(*files)


def test_every_quality_issue_is_translated():
    code = (ROOT / "src/data_validation.py").read_text("utf-8")
    code += (ROOT / "src/pipeline.py").read_text("utf-8")
    codes = set(re.findall(r'\badd\(\s*"(\w+)"', code))
    codes |= set(re.findall(r'"(\w+)",\s*\n?\s*f?"[A-Z]', code))
    assert {"exact_duplicates", "invalid_date", "unknown_products", "returns"} <= codes
    codes |= {f"invalid_{c}" for c in [*NEW, "closing_stock", "available_stock"]}
    codes |= {f"default_{c}" for c in ("order_cost", "holding_rate", "current_stock")}
    assert {f"quality.issue.{c}" for c in codes} <= set(TEXTS)


# --- plan ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def store():
    data = generate_stockout_dataset(300, seed=7)
    return data, validate_and_clean(data.sales, data.products, data.orders)


def test_store_history_is_split_by_product(store):
    raw, clean = store
    products = store_products(clean)
    assert list(products) == raw.products["product_id"].tolist()
    milk = products["P001"]
    assert milk.n_censored == ((raw.sales["product_id"] == "P001")
                               & (raw.sales["closing_stock"] == 0)).sum()
    waiting = raw.orders[raw.orders["receipt_date"].isna()]
    assert sum(q for p in products.values() for _, q in p.pending) == waiting["quantity"].sum()


def test_export_is_ready_for_excel(store):
    items = analyze_store(store_products(store[1]), n_paths=300)
    plan = optimize_portfolio(items, max_budget=800)
    english = plan_to_csv(plan).decode("utf-8-sig")
    assert english.splitlines()[0].startswith("Code,Product,Order today")
    names = {pid: "=1+1" for pid in plan.table.index}
    galician = pd.read_csv(
        pd.io.common.BytesIO(plan_to_csv(plan, names, Translator("gl"))), sep=";", decimal=","
    )
    assert galician["Gasto (€)"].sum() == pytest.approx(plan.spend)
    assert galician["Produto"].eq("'=1+1").all()


def test_command_line(store, tmp_path, capsys):
    raw = store[0]
    raw.sales.to_csv(tmp_path / "sales_history.csv", index=False)
    raw.products.drop(columns=NEW).to_csv(tmp_path / "products.csv", index=False)  # old format
    raw.orders.to_csv(tmp_path / "lead_times.csv", index=False)
    options = ["--data", str(tmp_path), "--paths", "200"]
    assert main([*options, "--budget", "50"]) == 0
    output = capsys.readouterr().out
    assert "Extra budget" in output and "optimized" in output
    assert main([*options, "--budget", "-5"]) == 2
    assert main(["--data", str(tmp_path / "nowhere")]) == 2


def test_missing_products_file_is_an_error_for_unknown_ids():
    with pytest.raises(DataValidationError):
        validate_and_clean(SALES, b"sku,cost\nZ,2")
