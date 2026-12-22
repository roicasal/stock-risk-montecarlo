"""Persistence with SQLAlchemy 2.0: SQLite by default, PostgreSQL through ``DATABASE_URL``.

Loads are idempotent: every table has a natural key and rows are upserted, so the same file
can be loaded twice, and a corrected file overwrites the previous values. Runs of the engine
are the exception: they are an audit log and are only ever added.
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
    JSON, CheckConstraint, Date, DateTime, Engine, ForeignKey, Index, String, and_, case,
    create_engine, event, func, inspect, or_, select, text,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from src.censoring import available_units, detect_censored

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "stock_risk.db"


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Declarative base of all tables."""


class Product(Base):
    """Product master with the economic parameters of its replenishment."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("unit_cost > 0", name="ck_products_unit_cost"),
        CheckConstraint("current_stock >= 0", name="ck_products_current_stock"),
    )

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
        Index("ix_daily_sales_date", "date"),
    )

    product_id: Mapped[str] = mapped_column(
        ForeignKey("products.product_id", ondelete="CASCADE"), primary_key=True
    )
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
        Index("ix_purchase_orders_product_received", "product_id", "received_date"),
    )

    order_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.product_id", ondelete="CASCADE"))
    order_date: Mapped[date] = mapped_column(Date)
    received_date: Mapped[date | None] = mapped_column(Date)
    quantity: Mapped[int | None]


class RecommendationRun(Base):
    """Audit record: what was recommended for a product, when, and from what."""

    __tablename__ = "recommendation_runs"
    __table_args__ = (Index("ix_recommendation_runs_product_created", "product_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(36), index=True)  # one execution
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    product_id: Mapped[str] = mapped_column(ForeignKey("products.product_id", ondelete="CASCADE"))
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


def _add_optional_columns(engine: Engine) -> None:
    """Upgrade a database created before the optional product columns existed."""
    present = {column["name"] for column in inspect(engine).get_columns(Product.__tablename__)}
    with engine.begin() as connection:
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
    Base.metadata.create_all(engine)
    _add_optional_columns(engine)
    return engine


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


def _count(session: Session, table: type[Base]) -> int:
    return session.scalar(select(func.count()).select_from(table)) or 0


def upsert_products(session: Session, products: pd.DataFrame) -> int:
    """Insert or update products; return how many are new.

    A file without the optional columns does not erase the values already known.
    """
    columns = [c.name for c in Product.__table__.columns]
    statement = _insert(session, Product)
    statement = statement.on_conflict_do_update(
        index_elements=[Product.product_id],
        set_={
            c: func.coalesce(statement.excluded[c], getattr(Product, c))
            if c in OPTIONAL_PRODUCT_COLUMNS else statement.excluded[c]
            for c in columns if c != "product_id"
        },
    )
    before = _count(session, Product)
    if len(products):
        session.execute(statement, _records(products, columns))
    return _count(session, Product) - before


def upsert_sales(session: Session, sales: pd.DataFrame) -> int:
    """Insert or update clean daily sales; return how many days are new.

    A day filled with 0 never replaces a recorded one, and a file without stock does not
    erase the stock (nor the stockout) already known for the same sales.
    """
    sales = sales.assign(is_censored=detect_censored(sales))
    columns = [c.name for c in DailySale.__table__.columns]
    statement = _insert(session, DailySale)
    new = statement.excluded
    keep = and_(new.closing_stock.is_(None), new.units_sold == DailySale.units_sold)
    statement = statement.on_conflict_do_update(
        index_elements=[DailySale.product_id, DailySale.date],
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
    before = _count(session, DailySale)
    if len(sales):
        session.execute(statement, _records(sales, columns))
    return _count(session, DailySale) - before


def upsert_orders(session: Session, orders: pd.DataFrame) -> int:
    """Insert or update supplier orders; return how many are new.

    An order already received is not reopened by an older file.
    """
    columns = [c.name for c in PurchaseOrder.__table__.columns]
    statement = _insert(session, PurchaseOrder)
    new = statement.excluded
    statement = statement.on_conflict_do_update(
        index_elements=[PurchaseOrder.order_id],
        set_={
            "product_id": new.product_id,
            "order_date": new.order_date,
            "received_date": func.coalesce(new.received_date, PurchaseOrder.received_date),
            "quantity": func.coalesce(new.quantity, PurchaseOrder.quantity),
        },
    )
    before = _count(session, PurchaseOrder)
    if len(orders):
        session.execute(statement, _records(orders, columns))
    return _count(session, PurchaseOrder) - before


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


def list_products(session: Session) -> list[Product]:
    """All products, by identifier."""
    return list(session.scalars(select(Product).order_by(Product.product_id)))


def load_history(session: Session, product_id: str) -> ProductHistory:
    """History of one product, ready for ``fit_demand`` and ``fit_lead_time``.

    Unknown days are skipped, not turned into 0 sales. Same-day deliveries count as 1 day,
    the minimum of the engine.
    """
    product = session.get(Product, product_id)
    if product is None:
        raise KeyError(f"Unknown product: {product_id}")
    rows = session.execute(
        select(DailySale.date, DailySale.units_sold, DailySale.closing_stock,
               DailySale.is_censored)
        .where(DailySale.product_id == product_id).order_by(DailySale.date)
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
        .where(PurchaseOrder.product_id == product_id).order_by(PurchaseOrder.order_date)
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


def latest_recommendations(session: Session) -> list[RecommendationRun]:
    """Most recent run of each product."""
    newest = select(func.max(RecommendationRun.id)).group_by(RecommendationRun.product_id)
    return list(session.scalars(
        select(RecommendationRun).where(RecommendationRun.id.in_(newest))
        .order_by(RecommendationRun.product_id)
    ))
