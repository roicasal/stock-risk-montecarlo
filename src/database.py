"""Persistence with SQLAlchemy 2.0: SQLite by default, PostgreSQL through ``DATABASE_URL``.

Loads are idempotent: every table has a natural key and rows are upserted, so the same file
can be loaded twice, and a corrected file overwrites the previous values. Runs of the engine
are the exception: they are an audit log and are only ever added.

Several shops share the database. Every key starts with ``shop_id`` and every function reads and
writes the rows of one shop only. Without a ``shop_id``, that is the default shop, used by the
command line, the web app and the API in local mode.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import (
    JSON, CheckConstraint, Connection, Date, DateTime, Engine, ForeignKey, ForeignKeyConstraint,
    Index, String, Text, and_, case, create_engine, event, func, inspect, or_, select, text,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from src.censoring import available_units, detect_censored

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "stock_risk.db"
DEFAULT_SHOP_DOMAIN = "local.default"  # not a valid Shopify domain: nobody can sign in as it


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Declarative base of all tables."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Shop(Base):
    """One tenant. Its rows in the other tables are deleted with it."""

    __tablename__ = "shops"

    id: Mapped[int] = mapped_column(primary_key=True)
    shop_domain: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    encrypted_access_token: Mapped[str | None] = mapped_column(Text)  # null once uninstalled
    scopes: Mapped[str | None] = mapped_column(String(1024))  # separated by commas
    plan: Mapped[str] = mapped_column(String(32), default="free_trial")
    is_active: Mapped[bool] = mapped_column(default=True)
    installed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    uninstalled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


@event.listens_for(Shop.__table__, "after_create")
def _create_default_shop(table, connection: Connection, **_options) -> None:
    connection.execute(table.insert().values(shop_domain=DEFAULT_SHOP_DOMAIN))


def _shop_key(primary: bool = True) -> Mapped[int]:
    """The ``shop_id`` column. As the first column of the primary key, it is indexed by it."""
    return mapped_column(ForeignKey("shops.id", ondelete="CASCADE"), primary_key=primary)


class Product(Base):
    """Product master with the economic parameters of its replenishment."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("unit_cost > 0", name="ck_products_unit_cost"),
        CheckConstraint("current_stock >= 0", name="ck_products_current_stock"),
    )

    shop_id: Mapped[int] = _shop_key()
    product_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    unit_cost: Mapped[float]
    order_cost: Mapped[float]
    holding_rate: Mapped[float]
    current_stock: Mapped[int]
    # Optional: used by the multi-product plan
    unit_price: Mapped[float | None]
    unit_volume: Mapped[float | None]  # cubic metres
    min_order_qty: Mapped[int | None]
    order_multiple: Mapped[int | None]


OPTIONAL_PRODUCT_COLUMNS = ("unit_price", "unit_volume", "min_order_qty", "order_multiple")


class DailySale(Base):
    """Sales of one product on one day. A missing row means the day is unknown, not 0."""

    __tablename__ = "daily_sales"
    __table_args__ = (
        CheckConstraint("units_sold >= 0", name="ck_daily_sales_units_sold"),
        CheckConstraint("closing_stock >= 0", name="ck_daily_sales_closing_stock"),
        ForeignKeyConstraint(
            ["shop_id", "product_id"], ["products.shop_id", "products.product_id"],
            ondelete="CASCADE",
        ),
        Index("ix_daily_sales_shop_date", "shop_id", "date"),
    )

    shop_id: Mapped[int] = _shop_key()
    product_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    units_sold: Mapped[int]
    units_returned: Mapped[int] = mapped_column(default=0)
    closing_stock: Mapped[float | None]
    is_censored: Mapped[bool]  # sales are only a lower bound of demand
    is_imputed: Mapped[bool]  # 0 sales deduced from the absence of a row


class PurchaseOrder(Base):
    """Supplier order; ``received_date`` is null while in transit."""

    __tablename__ = "purchase_orders"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_purchase_orders_quantity"),
        CheckConstraint("received_date >= order_date", name="ck_purchase_orders_dates"),
        ForeignKeyConstraint(
            ["shop_id", "product_id"], ["products.shop_id", "products.product_id"],
            ondelete="CASCADE",
        ),
        Index("ix_purchase_orders_product_received", "shop_id", "product_id", "received_date"),
    )

    shop_id: Mapped[int] = _shop_key()
    order_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    product_id: Mapped[str] = mapped_column(String(64))
    order_date: Mapped[date] = mapped_column(Date)
    received_date: Mapped[date | None] = mapped_column(Date)
    quantity: Mapped[int | None]


class RecommendationRun(Base):
    """Audit record: what was recommended for a product, when, and from what."""

    __tablename__ = "recommendation_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["shop_id", "product_id"], ["products.shop_id", "products.product_id"],
            ondelete="CASCADE",
        ),
        Index("ix_recommendation_runs_product_created", "shop_id", "product_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    shop_id: Mapped[int] = _shop_key(primary=False)
    batch_id: Mapped[str] = mapped_column(String(36), index=True)  # one execution
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    product_id: Mapped[str] = mapped_column(String(64))
    data_until: Mapped[date] = mapped_column(Date)
    parameters: Mapped[dict] = mapped_column(JSON)
    demand_model: Mapped[str] = mapped_column(String(32))
    mean_daily_demand: Mapped[float]
    observed_mean_sales: Mapped[float]  # without correcting for stockouts
    censored_days: Mapped[int]
    current_stock: Mapped[int]
    on_order: Mapped[int]
    reorder_point: Mapped[int]
    safety_stock: Mapped[float]
    order_qty: Mapped[int]
    order_today: Mapped[int]
    cycle_service_level: Mapped[float]
    stockout_prob_current: Mapped[float]
    data_quality_score: Mapped[float | None]
    warnings: Mapped[list] = mapped_column(JSON)


# --------------------------------------------------------------------------
# Connection
# --------------------------------------------------------------------------

def database_url(url: str | None = None) -> str:
    """Explicit URL, else ``DATABASE_URL``, else the local SQLite file."""
    url = url or os.environ.get("DATABASE_URL") or f"sqlite:///{DEFAULT_PATH.as_posix()}"
    # Hosting providers give URLs without a driver; use psycopg 3.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


TENANT_TABLES = (Product, DailySale, PurchaseOrder, RecommendationRun)  # parents first


def _single_shop_tables(connection: Connection) -> dict[str, list[str]]:
    """Tables created before shops existed, with their columns."""
    inspector = inspect(connection)
    present = set(inspector.get_table_names())
    tables = {
        table.__tablename__: [c["name"] for c in inspector.get_columns(table.__tablename__)]
        for table in TENANT_TABLES if table.__tablename__ in present
    }
    return {name: columns for name, columns in tables.items() if "shop_id" not in columns}


def migrate_to_shops(connection: Connection) -> list[str]:
    """Give every row of a single-shop database to the default shop; return the tables changed.

    Keys change, and SQLite cannot alter them, so the tables are created again and filled from a
    copy. It runs in the transaction of the caller: if anything fails, nothing changes.
    """
    old = _single_shop_tables(connection)
    if not old:
        return []
    if connection.dialect.name == "sqlite" and not connection.connection.in_transaction:
        connection.exec_driver_sql("BEGIN IMMEDIATE")  # the driver does not open one for DDL
        old = _single_shop_tables(connection)  # another process may have just done it
    for name in old:
        connection.execute(text(f"CREATE TABLE single_shop_{name} AS SELECT * FROM {name}"))
    for name in reversed(old):
        connection.execute(text(f"DROP TABLE {name}"))
    Base.metadata.create_all(connection)
    shop_id = connection.scalar(select(Shop.id).where(Shop.shop_domain == DEFAULT_SHOP_DOMAIN))
    for table in TENANT_TABLES:
        name = table.__tablename__
        if name not in old:
            continue
        columns = ", ".join(c.name for c in table.__table__.columns if c.name in old[name])
        connection.execute(text(
            f"INSERT INTO {name} (shop_id, {columns}) "
            f"SELECT :shop_id, {columns} FROM single_shop_{name}"
        ), {"shop_id": shop_id})
        connection.execute(text(f"DROP TABLE single_shop_{name}"))
    if connection.dialect.name == "postgresql" and "recommendation_runs" in old:
        connection.execute(text(  # rows copied with their id do not advance the sequence
            "SELECT setval(pg_get_serial_sequence('recommendation_runs', 'id'), max(id)) "
            "FROM recommendation_runs HAVING max(id) IS NOT NULL"
        ))
    return list(old)


def _prepare_schema(engine: Engine) -> None:
    """Create what is missing and upgrade older databases, in one transaction."""
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            # The API and the web app may start at once: the second one waits.
            connection.execute(text("SELECT pg_advisory_xact_lock(727274)"))
        migrate_to_shops(connection)
        Base.metadata.create_all(connection)
        present = {c["name"] for c in inspect(connection).get_columns(Product.__tablename__)}
        for name in OPTIONAL_PRODUCT_COLUMNS:
            if name not in present:
                kind = Product.__table__.columns[name].type.compile(engine.dialect)
                connection.execute(text(f"ALTER TABLE products ADD COLUMN {name} {kind}"))


def get_engine(url: str | None = None) -> Engine:
    """Engine for the configured database, with its tables created if missing."""
    parsed = make_url(database_url(url))
    is_sqlite = parsed.get_backend_name() == "sqlite"
    if is_sqlite and parsed.database and parsed.database != ":memory:":
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    options = {} if is_sqlite else {
        "pool_pre_ping": True,  # survives a restart of the server
        "connect_args": {"connect_timeout": 5},  # seconds; the default waits for minutes
    }
    engine = create_engine(parsed, **options)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _record) -> None:
            connection.execute("PRAGMA foreign_keys=ON")  # off by default in SQLite
    _prepare_schema(engine)
    return engine


# --------------------------------------------------------------------------
# Shops
# --------------------------------------------------------------------------

def get_shop(session: Session, shop_domain: str) -> Shop | None:
    """The shop with that domain, installed or not."""
    return session.scalar(select(Shop).where(Shop.shop_domain == shop_domain))


def default_shop(session: Session) -> Shop:
    """The shop of the local flows, created with the tables."""
    shop = get_shop(session, DEFAULT_SHOP_DOMAIN)
    if shop is None:
        raise LookupError(f"The default shop ({DEFAULT_SHOP_DOMAIN}) is not in the database")
    return shop


def _resolve(session: Session, shop_id: int | None) -> int:
    return default_shop(session).id if shop_id is None else shop_id


def save_installation(
    session: Session, shop_domain: str, encrypted_access_token: str, scopes: str | None
) -> int:
    """Record that a shop installed the app, for the first time or again; return its id.

    The plan and the data of a shop that comes back are kept.
    """
    statement = _insert(session, Shop).values(
        shop_domain=shop_domain, encrypted_access_token=encrypted_access_token, scopes=scopes,
        is_active=True, installed_at=_now(),
    )
    new = statement.excluded
    session.execute(statement.on_conflict_do_update(
        index_elements=[Shop.shop_domain],
        set_={
            "encrypted_access_token": new.encrypted_access_token,
            "scopes": new.scopes,
            "is_active": True,
            "installed_at": case((Shop.is_active, Shop.installed_at), else_=new.installed_at),
            "uninstalled_at": None,
        },
    ))
    return session.scalar(select(Shop.id).where(Shop.shop_domain == shop_domain))


# --------------------------------------------------------------------------
# Idempotent loads
# --------------------------------------------------------------------------

def _records(df: pd.DataFrame, columns: Iterable[str]) -> list[dict]:
    """Rows as plain Python values, with None for anything missing."""
    def plain(value):
        if value is None or value is pd.NA or value is pd.NaT or value != value:
            return None
        if isinstance(value, pd.Timestamp):
            return value.date()
        return value.item() if isinstance(value, np.generic) else value

    columns = list(columns)
    return [
        dict(zip(columns, map(plain, row)))
        for row in df[columns].astype(object).itertuples(index=False, name=None)
    ]


def _insert(session: Session, table: type[Base]):
    dialects = {"sqlite": sqlite.insert, "postgresql": postgresql.insert}
    name = session.get_bind().dialect.name
    if name not in dialects:
        raise NotImplementedError(f"Upsert is not available for {name}")
    return dialects[name](table)


def _count(session: Session, table: type[Base], shop_id: int) -> int:
    return session.scalar(
        select(func.count()).select_from(table).where(table.shop_id == shop_id)
    ) or 0


def upsert_products(
    session: Session, products: pd.DataFrame, shop_id: int | None = None
) -> int:
    """Insert or update products; return how many are new.

    A file without the optional columns does not erase the values already known.
    """
    shop_id = _resolve(session, shop_id)
    products = products.assign(shop_id=shop_id)
    columns = [c.name for c in Product.__table__.columns]
    statement = _insert(session, Product)
    statement = statement.on_conflict_do_update(
        index_elements=[Product.shop_id, Product.product_id],
        set_={
            c: func.coalesce(statement.excluded[c], getattr(Product, c))
            if c in OPTIONAL_PRODUCT_COLUMNS else statement.excluded[c]
            for c in columns if c not in ("shop_id", "product_id")
        },
    )
    before = _count(session, Product, shop_id)
    if len(products):
        session.execute(statement, _records(products, columns))
    return _count(session, Product, shop_id) - before


def upsert_sales(session: Session, sales: pd.DataFrame, shop_id: int | None = None) -> int:
    """Insert or update clean daily sales; return how many days are new.

    A day filled with 0 never replaces a recorded one, and a file without stock does not
    erase the stock (nor the stockout) already known for the same sales.
    """
    shop_id = _resolve(session, shop_id)
    sales = sales.assign(is_censored=detect_censored(sales), shop_id=shop_id)
    columns = [c.name for c in DailySale.__table__.columns]
    statement = _insert(session, DailySale)
    new = statement.excluded
    keep = and_(new.closing_stock.is_(None), new.units_sold == DailySale.units_sold)
    statement = statement.on_conflict_do_update(
        index_elements=[DailySale.shop_id, DailySale.product_id, DailySale.date],
        set_={
            "units_sold": new.units_sold,
            "units_returned": new.units_returned,
            "closing_stock": case((keep, DailySale.closing_stock), else_=new.closing_stock),
            "is_censored": case(
                (keep, or_(new.is_censored, DailySale.is_censored)), else_=new.is_censored
            ),
            "is_imputed": new.is_imputed,
        },
        where=or_(new.is_imputed.is_(False), DailySale.is_imputed.is_(True)),
    )
    before = _count(session, DailySale, shop_id)
    if len(sales):
        session.execute(statement, _records(sales, columns))
    return _count(session, DailySale, shop_id) - before


def upsert_orders(session: Session, orders: pd.DataFrame, shop_id: int | None = None) -> int:
    """Insert or update supplier orders; return how many are new.

    An order already received is not reopened by an older file.
    """
    shop_id = _resolve(session, shop_id)
    orders = orders.assign(shop_id=shop_id)
    columns = [c.name for c in PurchaseOrder.__table__.columns]
    statement = _insert(session, PurchaseOrder)
    new = statement.excluded
    statement = statement.on_conflict_do_update(
        index_elements=[PurchaseOrder.shop_id, PurchaseOrder.order_id],
        set_={
            "product_id": new.product_id,
            "order_date": new.order_date,
            "received_date": func.coalesce(new.received_date, PurchaseOrder.received_date),
            "quantity": func.coalesce(new.quantity, PurchaseOrder.quantity),
        },
    )
    before = _count(session, PurchaseOrder, shop_id)
    if len(orders):
        session.execute(statement, _records(orders, columns))
    return _count(session, PurchaseOrder, shop_id) - before


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------

@dataclass
class ProductHistory:
    """Everything the engine needs to analyze one product."""

    product: Product
    sales: pd.Series  # one value per known day; unknown days are absent
    available: pd.Series  # units that could have been sold; infinity if unknown
    is_censored: pd.Series
    lead_times: np.ndarray  # days, received orders only
    on_order: int  # units in transit
    pending: tuple[tuple[date, int], ...] = ()  # orders in transit: (order date, units)

    @property
    def data_until(self) -> pd.Timestamp:
        """Last day with data."""
        return self.sales.index[-1]


def list_products(session: Session, shop_id: int | None = None) -> list[Product]:
    """All products of the shop, by identifier."""
    return list(session.scalars(
        select(Product).where(Product.shop_id == _resolve(session, shop_id))
        .order_by(Product.product_id)
    ))


def load_history(
    session: Session, product_id: str, shop_id: int | None = None
) -> ProductHistory:
    """History of one product, ready for ``fit_demand`` and ``fit_lead_time``.

    Unknown days are skipped, not turned into 0 sales. Same-day deliveries count as 1 day,
    the minimum of the engine.
    """
    shop_id = _resolve(session, shop_id)
    product = session.get(Product, (shop_id, product_id))
    if product is None:
        raise KeyError(f"Unknown product: {product_id}")
    rows = session.execute(
        select(DailySale.date, DailySale.units_sold, DailySale.closing_stock,
               DailySale.is_censored)
        .where(DailySale.shop_id == shop_id, DailySale.product_id == product_id)
        .order_by(DailySale.date)
    ).all()
    if not rows:
        raise ValueError(f"{product_id}: no sales history")
    df = pd.DataFrame(rows, columns=["date", "units_sold", "closing_stock", "is_censored"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df["date"]), name="date")
    available = pd.Series(
        available_units(df["units_sold"], df["closing_stock"].astype(float), df["is_censored"]),
        index=df.index,
    )

    orders = session.execute(
        select(PurchaseOrder.order_date, PurchaseOrder.received_date, PurchaseOrder.quantity)
        .where(PurchaseOrder.shop_id == shop_id, PurchaseOrder.product_id == product_id)
        .order_by(PurchaseOrder.order_date)
    ).all()
    return ProductHistory(
        product=product,
        sales=df["units_sold"].astype(np.int64),
        available=available,
        is_censored=df["is_censored"].astype(bool),
        lead_times=np.array(
            [max(1, (o.received_date - o.order_date).days) for o in orders if o.received_date],
            dtype=np.int64,
        ),
        on_order=sum(o.quantity or 0 for o in orders if o.received_date is None),
        pending=tuple(
            (o.order_date, o.quantity) for o in orders if o.received_date is None and o.quantity
        ),
    )


def latest_recommendations(
    session: Session, shop_id: int | None = None
) -> list[RecommendationRun]:
    """Most recent run of each product of the shop."""
    newest = (
        select(func.max(RecommendationRun.id))
        .where(RecommendationRun.shop_id == _resolve(session, shop_id))
        .group_by(RecommendationRun.product_id)
    )
    return list(session.scalars(
        select(RecommendationRun).where(RecommendationRun.id.in_(newest))
        .order_by(RecommendationRun.product_id)
    ))
