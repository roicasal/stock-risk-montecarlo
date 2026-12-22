"""Several shops in one database: isolation, and upgrade of a single-shop database.

Also on PostgreSQL with ``TEST_POSTGRES_URL`` (empty and disposable: its tables are dropped).
"""

import os
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.data_validation import clean_orders, clean_products, clean_sales
from src.database import (
    DEFAULT_SHOP_DOMAIN, TENANT_TABLES, Base, DailySale, Product, PurchaseOrder,
    RecommendationRun, Shop, database_url, default_shop, get_engine, get_shop,
    latest_recommendations, list_products, load_history, save_installation, upsert_orders,
    upsert_products, upsert_sales,
)
from src.pipeline import ingest, run_pipeline
from src.portfolio import load_products


@pytest.fixture(params=["sqlite", "postgresql"])
def url(request, tmp_path):
    """An empty database."""
    if request.param == "sqlite":
        return f"sqlite:///{(tmp_path / 'shops.db').as_posix()}"
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    engine = create_engine(database_url(url))
    Base.metadata.drop_all(engine)
    engine.dispose()
    return url


@pytest.fixture
def session(url):
    engine = get_engine(url)
    with Session(engine) as session:
        yield session
    engine.dispose()


def files(name, units, order="1"):
    """The same sku, days and order number in every shop, with different values."""
    days = pd.date_range("2025-01-01", periods=30)
    return {
        "products": f"sku,name,cost,stock\nA,{name},2,7".encode(),
        "sales": ("date,sku,sales\n" + "\n".join(f"{d:%Y-%m-%d},A,{units}" for d in days)).encode(),
        "orders": f"order_id,sku,order_date,receipt_date,quantity\n{order},A,2025-01-01,"
                  f"2025-01-0{units},{units}0".encode(),
    }


@pytest.fixture
def shops(session):
    """Two shops that sell sku A."""
    ids = [save_installation(session, f"{n}.myshopify.com", "x", None) for n in ("one", "two")]
    for shop_id, units in zip(ids, (3, 8)):
        new = ingest(session, shop_id=shop_id, **files(f"Shop {units}", units)).new_rows
        assert new == {"products": 1, "sales": 30, "orders": 1}  # not affected by the other
    session.commit()
    return ids


def test_same_sku_in_two_shops(session, shops):
    for shop_id, units in zip(shops, (3, 8)):
        assert [p.name for p in list_products(session, shop_id)] == [f"Shop {units}"]
        history = load_history(session, "A", shop_id)
        assert set(history.sales) == {units} and len(history.sales) == 30
        assert history.lead_times.tolist() == [units - 1]
        found, _ = load_products(session, shop_id=shop_id)
        assert found["A"].product["name"] == f"Shop {units}"
    assert list_products(session) == []  # the default shop has nothing
    with pytest.raises(KeyError):
        load_history(session, "A")


def test_writing_in_one_shop_leaves_the_other_alone(session, shops):
    one, two = shops
    upsert_products(session, clean_products(b"sku,name,cost,stock\nA,New,9,1").data, one)
    upsert_sales(session, clean_sales(b"date,sku,sales\n2025-01-01,A,50").data, one)
    upsert_orders(session, clean_orders(
        b"order_id,sku,order_date,receipt_date,quantity\n1,A,2025-01-01,2025-01-20,5").data, one)
    session.commit()
    session.expire_all()
    history = load_history(session, "A", two)
    assert history.product.unit_cost == 2 and history.sales.max() == 8
    assert history.lead_times.tolist() == [7]
    assert load_history(session, "A", one).lead_times.tolist() == [19]


def test_runs_belong_to_their_shop(url, session, shops, tmp_path):
    session.commit()
    names = {}
    for kind, content in files("Shop 3", 3).items():
        names[kind] = tmp_path / f"{kind}.csv"
        names[kind].write_bytes(content)
    result = run_pipeline(names["sales"], names["products"], names["orders"], url=url,
                          shop_id=shops[0], n_paths=100)
    assert len(result.runs) == 1
    assert len(latest_recommendations(session, shops[0])) == 1
    assert latest_recommendations(session, shops[1]) == latest_recommendations(session) == []


def test_every_statement_names_the_shop(session, shops):
    """A query that forgets the filter fails here, even if its result happens to be right."""
    seen = []
    engine = session.get_bind()

    def record(_connection, _cursor, statement, *_args):
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    ingest(session, shop_id=shops[0], **files("Shop 3", 3))
    load_products(session, shop_id=shops[0])
    latest_recommendations(session, shops[0])
    event.remove(engine, "before_cursor_execute", record)
    tenant = [s for s in seen if any(t.__tablename__ in s for t in TENANT_TABLES)]
    assert len(tenant) >= 10
    for statement in tenant:
        condition = statement.split("WHERE", 1)[-1] if "SELECT" in statement else statement
        assert "shop_id" in condition, statement


def test_database_refuses_products_of_another_shop(session, shops):
    upsert_products(session, clean_products(b"sku,cost\nONLY-ONE,2").data, shops[0])
    sale = clean_sales(b"date,sku,sales\n2025-01-01,ONLY-ONE,1").data
    assert upsert_sales(session, sale, shops[0]) == 1
    session.commit()
    with pytest.raises(IntegrityError):
        upsert_sales(session, sale, shops[1])
    session.rollback()


def test_shop_id_is_required_and_indexed(session):
    inspector = inspect(session.get_bind())
    for table in TENANT_TABLES:
        name = table.__tablename__
        column = next(c for c in inspector.get_columns(name) if c["name"] == "shop_id")
        assert not column["nullable"]
        leading = [inspector.get_pk_constraint(name)["constrained_columns"][0]]
        leading += [i["column_names"][0] for i in inspector.get_indexes(name)]
        assert "shop_id" in leading
        assert any(k["referred_table"] == "shops" for k in inspector.get_foreign_keys(name))


def test_deleting_a_shop_deletes_only_its_data(session, shops):
    session.execute(Shop.__table__.delete().where(Shop.id == shops[0]))
    session.commit()
    for table, rows in ((Product, 1), (DailySale, 30), (PurchaseOrder, 1)):
        assert session.scalar(select(func.count()).select_from(table)) == rows
    assert len(load_history(session, "A", shops[1]).sales) == 30


# --- shops ----------------------------------------------------------------------

def test_default_shop(url, session):
    shop = default_shop(session)
    assert shop.shop_domain == DEFAULT_SHOP_DOMAIN
    assert shop.plan == "free_trial" and shop.is_active
    assert shop.encrypted_access_token is None and shop.installed_at is not None
    get_engine(url).dispose()  # connecting again does not create another one
    assert session.scalar(select(func.count()).select_from(Shop)) == 1


def test_reinstalling_keeps_the_plan_and_the_data(session, shops):
    shop = get_shop(session, "one.myshopify.com")
    first = shop.installed_at
    shop.plan, shop.is_active, shop.encrypted_access_token = "pro", False, None
    shop.uninstalled_at = first
    session.commit()
    assert save_installation(session, "one.myshopify.com", "new", "read_orders") == shops[0]
    session.commit()
    session.expire_all()
    shop = get_shop(session, "one.myshopify.com")
    assert shop.is_active and shop.uninstalled_at is None and shop.plan == "pro"
    assert shop.encrypted_access_token == "new" and shop.installed_at > first
    assert len(list_products(session, shops[0])) == 1


# --- upgrade --------------------------------------------------------------------

SINGLE_SHOP = """
CREATE TABLE products (product_id VARCHAR(64) PRIMARY KEY, name VARCHAR(255) NOT NULL,
    unit_cost FLOAT NOT NULL, order_cost FLOAT NOT NULL, holding_rate FLOAT NOT NULL,
    current_stock INTEGER NOT NULL);
CREATE TABLE daily_sales (product_id VARCHAR(64) REFERENCES products ON DELETE CASCADE,
    date DATE, units_sold INTEGER NOT NULL, units_returned INTEGER NOT NULL,
    closing_stock FLOAT, is_censored BOOLEAN NOT NULL, is_imputed BOOLEAN NOT NULL,
    PRIMARY KEY (product_id, date));
CREATE INDEX ix_daily_sales_date ON daily_sales (date);
CREATE TABLE purchase_orders (order_id VARCHAR(128) PRIMARY KEY,
    product_id VARCHAR(64) NOT NULL REFERENCES products ON DELETE CASCADE,
    order_date DATE NOT NULL, received_date DATE, quantity INTEGER);
CREATE INDEX ix_purchase_orders_product_received ON purchase_orders (product_id, received_date);
CREATE TABLE recommendation_runs (id {serial} PRIMARY KEY, batch_id VARCHAR(36) NOT NULL,
    created_at TIMESTAMP NOT NULL,
    product_id VARCHAR(64) NOT NULL REFERENCES products ON DELETE CASCADE,
    data_until DATE NOT NULL, parameters JSON NOT NULL, demand_model VARCHAR(32) NOT NULL,
    mean_daily_demand FLOAT NOT NULL, observed_mean_sales FLOAT NOT NULL,
    censored_days INTEGER NOT NULL, current_stock INTEGER NOT NULL, on_order INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL, safety_stock FLOAT NOT NULL, order_qty INTEGER NOT NULL,
    order_today INTEGER NOT NULL, cycle_service_level FLOAT NOT NULL,
    stockout_prob_current FLOAT NOT NULL, data_quality_score FLOAT, warnings JSON NOT NULL);
CREATE INDEX ix_recommendation_runs_batch_id ON recommendation_runs (batch_id);
INSERT INTO products VALUES ('007', 'Coffee', 2, 30, 0.25, 7);
INSERT INTO daily_sales VALUES ('007', '2025-01-01', 3, 0, 4, {false}, {false}),
    ('007', '2025-01-02', 4, 1, 0, {true}, {false});
INSERT INTO purchase_orders VALUES ('0001', '007', '2025-01-01', '2025-01-04', 10),
    ('0002', '007', '2025-01-02', NULL, 5);
INSERT INTO recommendation_runs VALUES (41, 'b', '2025-01-02 10:00:00', '007', '2025-01-02',
    '{{"seed": 0}}', 'poisson', 3.5, 3.5, 1, 7, 5, 9, 2.0, 10, 0, 0.95, 0.1, 100, '["note"]')
"""


@pytest.fixture
def single_shop(url):
    postgres = url.startswith("postgres")
    script = SINGLE_SHOP.format(
        serial="SERIAL" if postgres else "INTEGER",
        true="TRUE" if postgres else "1", false="FALSE" if postgres else "0",
    )
    engine = create_engine(database_url(url))
    with engine.begin() as connection:
        for statement in script.split(";"):
            connection.exec_driver_sql(statement)
    engine.dispose()
    return url


def test_single_shop_database_is_upgraded(single_shop):
    get_engine(single_shop).dispose()
    engine = get_engine(single_shop)  # the second time there is nothing to do
    with Session(engine) as session:
        history = load_history(session, "007")
        assert history.product.shop_id == default_shop(session).id
        assert history.sales.tolist() == [3, 4] and history.is_censored.tolist() == [False, True]
        assert history.lead_times.tolist() == [3] and history.pending == ((date(2025, 1, 2), 5),)
        run, = latest_recommendations(session)
        assert (run.id, run.parameters, run.warnings) == (41, {"seed": 0}, ["note"])
        session.expunge(run)
        values = {c.name: getattr(run, c.name) for c in RecommendationRun.__table__.columns}
        session.add(RecommendationRun(**values | {"id": None}))
        session.commit()
        assert latest_recommendations(session)[0].id > 41
    assert not [t for t in inspect(engine).get_table_names() if t.startswith("single_shop")]
    engine.dispose()


def test_failed_upgrade_changes_nothing(single_shop, monkeypatch):
    def fail(*_args, **_options):
        raise RuntimeError("power cut")

    monkeypatch.setattr(Base.metadata, "create_all", fail)
    with pytest.raises(RuntimeError):
        get_engine(single_shop)
    monkeypatch.undo()
    engine = create_engine(database_url(single_shop))
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM daily_sales")) == 2
        assert "shop_id" not in [c["name"] for c in inspect(connection).get_columns("products")]
    engine.dispose()
