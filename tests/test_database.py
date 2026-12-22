"""Idempotent loads, constraints and queries.

Runs on SQLite. Set ``TEST_POSTGRES_URL`` to an empty, disposable database to run the same
tests on PostgreSQL too: its tables are dropped.
"""

import os
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.data_validation import clean_orders, clean_products, clean_sales
from src.database import (
    DEFAULT_PATH, Base, DailySale, PurchaseOrder, database_url, default_shop, get_engine,
    load_history, upsert_orders, upsert_products, upsert_sales,
)
from src.simulation import fit_demand, fit_lead_time


@pytest.fixture(params=["sqlite", "postgresql"])
def session(request, tmp_path):
    url = f"sqlite:///{(tmp_path / 'sub' / 'test.db').as_posix()}"
    if request.param == "postgresql":
        url = os.environ.get("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TEST_POSTGRES_URL is not set")
    engine = get_engine(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def sales(*rows, header="date,product,sales,stock"):
    return clean_sales("\n".join([header, *rows]).encode()).data


PRODUCTS = clean_products(b"sku,name,cost,stock\nA,Coffee,2,7\nB,Tea,3,1").data
ORDERS = clean_orders(
    b"order_id,sku,order_date,receipt_date,quantity\n1,A,2025-01-01,2025-01-04,10\n"
    b"2,A,2025-01-05,2025-01-05,10\n3,A,2025-01-06,,25"
).data
SALES = sales("2025-01-01,A,3,4", "2025-01-02,A,4,0", "2025-01-03,A,0,0", "2025-01-05,A,2,8")


def load(session):
    counts = (upsert_products(session, PRODUCTS), upsert_sales(session, SALES),
              upsert_orders(session, ORDERS))
    session.commit()
    return counts


def rows(session, table):
    columns = list(table.__table__.columns)
    return session.execute(select(*columns).order_by(*table.__table__.primary_key)).all()


def get_sale(session, day):
    session.expire_all()
    return session.get(DailySale, (default_shop(session).id, "A", date.fromisoformat(day)))


def test_loading_twice_changes_nothing(session):
    assert load(session) == (2, 4, 3)
    before = [rows(session, t) for t in (DailySale, PurchaseOrder)]
    assert load(session) == (0, 0, 0)
    assert [rows(session, t) for t in (DailySale, PurchaseOrder)] == before


def test_corrected_file_updates(session):
    load(session)
    assert upsert_sales(session, sales("2025-01-01,A,9,1", "2025-01-06,A,1,7")) >= 1
    sale = get_sale(session, "2025-01-01")
    assert sale.units_sold == 9 and sale.closing_stock == 1


def test_file_without_stock_keeps_what_is_known(session):
    load(session)
    upsert_sales(session, sales("2025-01-02,A,4", "2025-01-01,A,5", header="date,product,sales"))
    same, changed = get_sale(session, "2025-01-02"), get_sale(session, "2025-01-01")
    assert same.is_censored and same.closing_stock == 0
    assert changed.units_sold == 5 and changed.closing_stock is None  # the old stock is stale


def test_filled_days_never_replace_recorded_ones(session):
    load(session)
    partial = sales("2025-01-01,A,3", "2025-01-06,A,1", header="date,product,sales")
    assert partial["is_imputed"].sum() == 4
    upsert_sales(session, partial)
    assert get_sale(session, "2025-01-02").units_sold == 4
    assert get_sale(session, "2025-01-04").is_imputed
    upsert_sales(session, sales("2025-01-04,A,6,2"))  # the real value arrives later
    assert get_sale(session, "2025-01-04").units_sold == 6


def test_order_receipt_arrives_later_and_is_not_lost(session):
    load(session)
    received = ORDERS.assign(received_date=ORDERS["received_date"].fillna(pd.Timestamp("2025-01-09")))
    upsert_orders(session, received)
    upsert_orders(session, ORDERS)  # an older file does not reopen it
    session.expire_all()
    order = session.get(PurchaseOrder, (default_shop(session).id, "3"))
    assert order.received_date == date(2025, 1, 9)


def test_history_feeds_the_engine(session):
    load(session)
    history = load_history(session, "A")
    assert history.sales.tolist() == [3, 4, 0, 2]  # 4 January is unknown and absent
    assert history.available.tolist() == [7, 4, 0, 10]
    assert history.is_censored.tolist() == [False, True, True, False]
    assert history.lead_times.tolist() == [3, 1] and history.on_order == 25
    assert history.data_until == pd.Timestamp("2025-01-05")
    model = fit_demand(history.sales, available=history.available)
    assert model.mean > np.mean([3, 4, 2])
    assert fit_lead_time(history.lead_times).mean == 2


def test_missing_history(session):
    load(session)
    with pytest.raises(KeyError):
        load_history(session, "Z")
    with pytest.raises(ValueError, match="no sales history"):
        load_history(session, "B")


@pytest.mark.parametrize("row", [
    DailySale(product_id="Z", date=date(2025, 1, 1), units_sold=1, is_censored=False,
              is_imputed=False),
    DailySale(product_id="A", date=date(2024, 1, 1), units_sold=-1, is_censored=False,
              is_imputed=False),
    PurchaseOrder(order_id="x", product_id="A", order_date=date(2025, 1, 2),
                  received_date=date(2025, 1, 1)),
], ids=["unknown product", "negative sales", "received too early"])
def test_database_enforces_integrity(session, row):
    load(session)
    values = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    values["shop_id"] = default_shop(session).id
    with pytest.raises(IntegrityError):
        session.execute(row.__table__.insert().values(**values))
    session.rollback()


def test_schema_has_keys_and_indexes(session):
    inspector = inspect(session.get_bind())
    assert set(inspector.get_table_names()) >= {
        "products", "daily_sales", "purchase_orders", "recommendation_runs"}
    assert inspector.get_pk_constraint("daily_sales")["constrained_columns"] == [
        "shop_id", "product_id", "date"]
    for table in ("daily_sales", "purchase_orders", "recommendation_runs"):
        assert inspector.get_foreign_keys(table) and inspector.get_indexes(table)


def test_empty_tables_are_accepted(session):
    assert upsert_products(session, PRODUCTS.iloc[:0]) == 0
    assert session.scalar(select(func.count()).select_from(DailySale)) == 0


def test_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert database_url() == f"sqlite:///{DEFAULT_PATH.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pw@host/db")
    assert database_url() == "postgresql+psycopg://user:pw@host/db"
    assert database_url("sqlite://") == "sqlite://"
