"""REST API: load data, forecast, watch for drift and plan purchases.

Usage: ``uvicorn src.api:app``, then open http://localhost:8000/docs

It uses the database of ``DATABASE_URL`` (SQLite by default). With ``AUTH_MODE=shopify``, every
request is authenticated and only reaches the data of its shop. The default, ``AUTH_MODE=local``,
has no authentication and is only for development: see ``src.shopify_auth``.
"""

from __future__ import annotations

import logging
import threading
from datetime import date
from functools import lru_cache
from typing import Annotated, Literal

import httpx
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DataError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.data_validation import DataQualityReport, DataValidationError
from src.database import ShopSettings, get_engine, get_settings
from src.drift import DriftReport, detect_drift
from src.optimizer import (
    DEFAULT_MARKUP, build_item, compare_policies, find_excess_stock, optimize_portfolio,
)
from src.pipeline import ingest
from src.portfolio import StoreProduct, load_products
from src.shopify_auth import (
    ShopifyConnectionError, ShopifyUnavailableError, check_configuration, get_current_shop,
    get_http_client, get_session, router as auth_router,
)
from src.shopify_security import ConfigurationError
from src.shopify_sync import DEFAULT_HISTORY_DAYS, ShopifyAPIError, sync_shop
from src.shopify_webhooks import router as webhook_router
from src.simulation import DemandModel, fit_demand, fit_lead_time, lead_time_from_moments

logger = logging.getLogger(__name__)
MAX_FILE_MB = 50
MIN_FIT_DAYS, MAX_HISTORY_DAYS = 14, 36_500
DRAWS = 20_000  # per forecast day
N_PATHS_PLAN = 4000  # per product


# --------------------------------------------------------------------------
# Contracts
# --------------------------------------------------------------------------

class Health(BaseModel):
    """State of the service."""

    status: Literal["ok", "unavailable"]
    database: Literal["ok", "unreachable"]
    dialect: str | None = None


class IngestResponse(BaseModel):
    """Outcome of a load."""

    new_rows: dict[str, int] = Field(description="Rows added per file; 0 if already loaded")
    data_quality_score: float = Field(description="Score of the worst file, from 0 to 100")
    reports: list[DataQualityReport]


class ModelSummary(BaseModel):
    """Fitted daily demand distribution."""

    kind: Literal["poisson", "negbin", "empirical"]
    seasonal: bool = Field(description="Whether demand depends on the weekday")
    mean: float
    std: float
    weekday_means: list[float] = Field(description="Monday to Sunday")
    dispersion: float | None = Field(description="Negative Binomial r; null for the others")


class DemandSummary(BaseModel):
    """Sales against estimated demand."""

    observed_mean: float = Field(description="Units sold per day")
    corrected_mean: float = Field(description="Estimated demand per day, stockouts included")
    correction: float | None = Field(description="0.12 = demand is 12% above sales")
    history_days: int
    censored_days: int = Field(description="Days that ended without stock")


class ForecastDay(BaseModel):
    """Demand expected on one day."""

    date: str
    mean: float
    p10: float
    p50: float
    p90: float


class Forecast(BaseModel):
    """Everything known about the demand of one product."""

    product_id: str
    name: str
    data_until: str
    model: ModelSummary
    demand: DemandSummary
    mean_lead_time: float | None = Field(description="Days; null without received orders")
    forecast: list[ForecastDay]
    drift: DriftReport
    warnings: list[str]


class OptimizeRequest(BaseModel):
    """Limits and options of the purchase plan."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"max_budget": 1000, "max_volume": 2.8}]
    })

    max_budget: float | None = Field(
        None, ge=0, allow_inf_nan=False, description="Euros; null for no limit")
    max_volume: float | None = Field(
        None, ge=0, allow_inf_nan=False,
        description="Warehouse capacity in cubic metres, current stock included")
    service_level: float = Field(0.95, ge=0.5, le=0.995)
    review_days: int = Field(7, ge=1, le=90, description="Days until the next chance to order")
    max_cover_days: float = Field(
        60, gt=0, le=3650, description="Days of demand above which stock is idle capital")
    markup: float = Field(
        DEFAULT_MARKUP, ge=0, le=100, description="Margin over cost of products without a price")
    default_lead_time: float | None = Field(
        None, ge=1, le=365, description="Mean days, for products without received orders; null "
                                        "for the one in the settings of the shop (initially 7)")
    history_days: int | None = Field(
        None, ge=MIN_FIT_DAYS, le=MAX_HISTORY_DAYS,
        description="Fit only the last days, for instance after drift")


class PlanLine(BaseModel):
    """Order of one product."""

    product_id: str
    name: str
    order_qty: int
    target_qty: int = Field(description="Smallest order that reaches the service target")
    status: Literal["full", "smaller_lot", "trimmed", "postponed", "not_needed"]
    spend: float
    volume: float
    risk_without: float = Field(description="Stockout risk if nothing is ordered")
    risk_after: float
    margin_at_risk: float
    on_hand: int
    on_order: int


class PolicyLine(BaseModel):
    """Performance of one policy on the same scenarios."""

    policy: Literal["nothing", "independent", "trimmed", "optimized"]
    spend: float
    volume_used: float
    fits: bool
    fill_rate: float
    margin_lost: float
    margin_saved: float
    below_target: int


class IdleStock(BaseModel):
    """Stock that covers too many days of demand."""

    product_id: str
    name: str
    on_hand: int
    cover_days: float | None = Field(description="Null if the product has no demand")
    excess_units: int
    releasable_capital: float
    annual_holding_saving: float


class OptimizeResponse(BaseModel):
    """Purchase plan for today."""

    data_until: str
    target_met: bool = Field(description="Whether every product reaches the service target")
    is_optimal: bool
    spend: float
    volume_used: float
    extra_budget: float = Field(description="Missing for every product to reach the target")
    extra_volume: float
    orders: list[PlanLine]
    policies: list[PolicyLine]
    idle_stock: list[IdleStock]
    skipped: dict[str, str] = Field(description="Products left out, and why")
    warnings: list[str]


class SettingsBody(BaseModel):
    """What Shopify does not know. Applies to the products without a value of their own."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    lead_time_days: float = Field(
        7, ge=1, le=365, description="Mean days of supplier orders, without a history of them")
    min_order_qty: int = Field(1, ge=1, le=1_000_000)
    unit_volume: float | None = Field(
        None, ge=0, le=1000, allow_inf_nan=False, description="Cubic metres per unit")


class SyncResponse(BaseModel):
    """Outcome of a synchronization with Shopify."""

    new_products: int
    updated_products: int
    new_days: int = Field(description="Product-days added to the sales history")
    orders: int = Field(description="Valid orders read")
    history_since: date
    seconds: float
    data_quality_score: float | None = Field(description="Worst of the reports; null if empty")
    reports: list[DataQualityReport]
    warnings: list[str]


class Problem(BaseModel):
    """Error message."""

    detail: str


# --------------------------------------------------------------------------
# Engine calls
# --------------------------------------------------------------------------

@lru_cache(maxsize=512)
def _fit_bytes(days: bytes, sales: bytes, available: bytes) -> DemandModel:
    index = pd.DatetimeIndex(np.frombuffer(days, dtype="datetime64[ns]"))
    return fit_demand(
        pd.Series(np.frombuffer(sales, dtype=np.int64), index=index),
        available=pd.Series(np.frombuffer(available, dtype=float), index=index),
    )


def cached_fit(sales: pd.Series, *, available: pd.Series) -> DemandModel:
    """``fit_demand``, once per history: the same data always gives the same model."""
    return _fit_bytes(
        sales.index.to_numpy(dtype="datetime64[ns]").tobytes(),
        sales.to_numpy(dtype=np.int64).tobytes(), available.to_numpy(dtype=float).tobytes(),
    )


def _recent(product: StoreProduct, history_days: int | None) -> tuple[pd.Series, pd.Series]:
    if history_days is None:
        return product.sales, product.available
    start = product.today - pd.Timedelta(days=history_days - 1)
    keep = product.sales.index >= start
    return product.sales[keep], product.available[keep]


def _forecast_days(model: DemandModel, last: pd.Timestamp, horizon: int) -> list[ForecastDay]:
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon)
    weekdays = np.broadcast_to(dates.dayofweek.to_numpy(), (DRAWS, horizon))
    draws = model.sample(weekdays, np.random.default_rng(0))
    low, middle, high = np.quantile(draws, (0.1, 0.5, 0.9), axis=0, method="inverted_cdf")
    return [
        ForecastDay(date=f"{day:%Y-%m-%d}", mean=model.mu[day.dayofweek], p10=a, p50=b, p90=c)
        for day, a, b, c in zip(dates, low, middle, high)
    ]


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------

def _read(file: UploadFile | None) -> bytes | None:
    if file is None:
        return None
    content = file.file.read(MAX_FILE_MB * 2**20 + 1)
    if len(content) > MAX_FILE_MB * 2**20:
        raise HTTPException(413, f"{file.filename}: larger than {MAX_FILE_MB} MB")
    return content


def create_app(database_url: str | None = None) -> FastAPI:
    """Build the application. The database is reached on the first request, not on import.

    Raises ``ConfigurationError`` if ``AUTH_MODE=shopify`` and a setting is missing.
    """
    mode = check_configuration()
    app = FastAPI(
        title="Stock risk API", version="1.0.0",
        description="Load sales, forecast demand, watch for drift and plan purchases.",
    )
    lock, state = threading.Lock(), {}

    def engine() -> Engine:
        with lock:  # two first requests must not create the tables at once
            if "engine" not in state:
                state["engine"] = get_engine(database_url)
            return state["engine"]

    app.state.get_engine, app.state.auth_mode = engine, mode
    app.include_router(auth_router)
    app.include_router(webhook_router)

    @app.exception_handler(ConfigurationError)
    def not_configured(_request: Request, error: ConfigurationError) -> JSONResponse:
        logger.error("Configuration error: %s", error)  # names of variables, never values
        return JSONResponse({"detail": "Shopify is not configured on this server"}, 503)

    @app.exception_handler(SQLAlchemyError)
    @app.exception_handler(ModuleNotFoundError)
    def database_failure(_request: Request, error: Exception) -> JSONResponse:
        # The message may include the connection string: only its type is told.
        logger.error("Database failure: %s", type(error).__name__)
        return JSONResponse({"detail": "The database is not available"}, 503)

    @app.exception_handler(ShopifyConnectionError)
    def not_connected(_request: Request, error: ShopifyConnectionError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 409)

    @app.exception_handler(ShopifyAPIError)
    @app.exception_handler(ShopifyUnavailableError)
    def shopify_failure(_request: Request, error: Exception) -> JSONResponse:
        logger.error("Shopify failure: %s", error)
        return JSONResponse({"detail": str(error)}, 502)

    @app.exception_handler(DataError)
    def invalid_value(_request: Request, _error: DataError) -> JSONResponse:
        return JSONResponse({"detail": "A value is not valid for the database"}, 422)

    @app.exception_handler(DataValidationError)
    def unusable_data(_request: Request, error: DataValidationError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    @app.get("/health", tags=["service"], responses={503: {"model": Health}})
    def health() -> Health:
        """Whether the service and its database work."""
        try:
            with engine().connect() as connection:
                connection.execute(text("SELECT 1"))
                return Health(status="ok", database="ok", dialect=connection.dialect.name)
        except (SQLAlchemyError, ModuleNotFoundError) as error:
            logger.warning("Health check failed: %s", type(error).__name__)
            body = Health(status="unavailable", database="unreachable")
            return JSONResponse(body.model_dump(), 503)

    @app.post("/ingest", tags=["data"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
        413: {"model": Problem}, 422: {"description": "Unusable files; nothing is stored"},
        503: {"model": Problem},
    })
    def ingest_files(
        sales: Annotated[UploadFile | None, File(description="Daily sales CSV")] = None,
        products: Annotated[UploadFile | None, File(description="Product master CSV")] = None,
        orders: Annotated[UploadFile | None, File(description="Supplier orders CSV")] = None,
        min_quality: Annotated[float, Query(
            ge=0, le=100, description="Reject everything below this score")] = 0,
        shop_id: int = Depends(get_current_shop),
        db: Session = Depends(get_session),
    ) -> IngestResponse:
        """Validate, clean and load one or more CSV files.

        All or nothing, and idempotent: loading the same file again adds no rows, and a corrected
        file overwrites the previous values. The first load must include the products.
        """
        with db.begin():
            result = ingest(db, sales=_read(sales), products=_read(products),
                            orders=_read(orders), min_quality=min_quality, shop_id=shop_id)
        return IngestResponse(new_rows=result.new_rows, data_quality_score=result.score,
                              reports=result.reports)

    @app.post("/sync", tags=["data"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
        409: {"model": Problem, "description": "The app must be installed again"},
        502: {"model": Problem, "description": "Shopify failed; nothing is stored"},
    })
    def sync(
        history_days: Annotated[int, Query(
            ge=30, le=730, description="Days of orders; at most 59 without read_all_orders",
        )] = DEFAULT_HISTORY_DAYS,
        shop_id: int = Depends(get_current_shop),
        db: Session = Depends(get_session),
        client: httpx.Client = Depends(get_http_client),
    ) -> SyncResponse:
        """Bring products, stock and sales from Shopify. Run it at least once a day.

        All or nothing, and idempotent. It answers when it finishes, which takes minutes in a
        shop with many orders.
        """
        result = sync_shop(db, shop_id, client, history_days=history_days)
        return SyncResponse(
            **{name: getattr(result, name) for name in (
                "new_products", "updated_products", "new_days", "orders", "history_since",
                "reports", "warnings")},
            seconds=round(result.seconds, 2),
            data_quality_score=min((r.score for r in result.reports), default=None),
        )

    @app.get("/settings", tags=["data"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
    })
    def read_settings(
        shop_id: int = Depends(get_current_shop), db: Session = Depends(get_session)
    ) -> SettingsBody:
        """Values assumed for what Shopify does not know."""
        settings = get_settings(db, shop_id)
        return SettingsBody() if settings is None else SettingsBody.model_validate(settings)

    @app.put("/settings", tags=["data"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
    })
    def write_settings(
        settings: SettingsBody, shop_id: int = Depends(get_current_shop),
        db: Session = Depends(get_session),
    ) -> SettingsBody:
        """Replace those values. They apply from the next forecast or plan."""
        with db.begin():
            db.merge(ShopSettings(shop_id=shop_id, **settings.model_dump()))
        return settings

    @app.get("/products/{sku}/forecast", tags=["analysis"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
        404: {"model": Problem}, 409: {"model": Problem, "description": "Not enough history"},
        503: {"model": Problem},
    })
    def forecast(
        sku: Annotated[str, Path(min_length=1, max_length=64)],
        days: Annotated[int, Query(ge=1, le=90, description="Days to forecast")] = 14,
        history_days: Annotated[int | None, Query(
            ge=MIN_FIT_DAYS, le=MAX_HISTORY_DAYS,
            description="Fit only the last days, for instance after drift",
        )] = None,
        shop_id: int = Depends(get_current_shop),
        db: Session = Depends(get_session),
    ) -> Forecast:
        """Fitted model, demand corrected for stockouts, daily forecast and drift report.

        Drift is always checked on the whole history.
        """
        found, skipped = load_products(db, {sku}, shop_id)
        if sku in skipped:
            raise HTTPException(409, skipped[sku])
        if sku not in found:
            raise HTTPException(404, f"Unknown product: {sku}")
        product = found[sku]
        sales, available = _recent(product, history_days)
        if len(sales) < MIN_FIT_DAYS:
            raise HTTPException(409, f"{sku}: only {len(sales)} days with data, "
                                     f"at least {MIN_FIT_DAYS} are needed")
        model = cached_fit(sales, available=available)
        observed = float(sales.mean())
        return Forecast(
            product_id=sku, name=product.product["name"], data_until=f"{product.today:%Y-%m-%d}",
            model=ModelSummary(
                kind=model.kind, seasonal=model.seasonal, mean=model.mean, std=model.std,
                weekday_means=model.mu.tolist(),
                dispersion=float(model.r) if np.isfinite(model.r) else None,
            ),
            demand=DemandSummary(
                observed_mean=observed, corrected_mean=model.mean,
                correction=model.mean / observed - 1 if observed > 0 else None,
                history_days=len(sales), censored_days=int((sales >= available).sum()),
            ),
            mean_lead_time=float(np.mean(product.lead_times)) if product.lead_times else None,
            forecast=_forecast_days(model, product.today, days),
            drift=detect_drift(
                sku, product.sales, available=product.available, lead_times=product.lead_times,
                pending_ages=[age for age, _ in product.pending], fit=cached_fit,
            ),
            warnings=[str(w) for w in model.warnings],
        )

    @app.post("/optimize", tags=["analysis"], responses={
        401: {"model": Problem}, 403: {"model": Problem},
        409: {"model": Problem, "description": "No product can be planned"},
        503: {"model": Problem},
    })
    def optimize(
        request: OptimizeRequest, shop_id: int = Depends(get_current_shop),
        db: Session = Depends(get_session),
    ) -> OptimizeResponse:
        """What to order today of every product, within a budget and a space limit.

        Solved exactly as a mixed-integer program. Also compares the plan with simpler policies
        and lists idle capital. Nothing is stored.
        """
        products, skipped = load_products(db, shop_id=shop_id)
        settings = get_settings(db, shop_id)
        lead_days = request.default_lead_time or (settings.lead_time_days if settings else 7)
        items, warnings = [], []
        for pid, product in products.items():
            sales, available = _recent(product, request.history_days)
            if len(sales) < MIN_FIT_DAYS:
                skipped[pid] = f"{pid}: fewer than {MIN_FIT_DAYS} days with data"
                continue
            if product.lead_times:
                lead = fit_lead_time(product.lead_times)
            else:
                lead = lead_time_from_moments(lead_days, 0.3 * lead_days)
                warnings.append(f"{pid}: no received orders, a lead time of {lead_days:g} days "
                                "is assumed")
            items.append(build_item(
                product.product, cached_fit(sales, available=available), lead,
                today_weekday=product.today.dayofweek, pending=product.pending,
                service_level=request.service_level, review_days=request.review_days,
                markup=request.markup, n_paths=N_PATHS_PLAN,
            ))
        if not items:
            raise HTTPException(409, "No product has enough sales history: load data first")
        plan = optimize_portfolio(
            items, max_budget=request.max_budget, max_volume=request.max_volume,
            service_level=request.service_level,
        )
        idle = find_excess_stock(items, request.max_cover_days).reset_index()
        return OptimizeResponse(
            data_until=f"{next(iter(products.values())).today:%Y-%m-%d}",
            target_met=plan.target_met, is_optimal=plan.is_optimal, spend=plan.spend,
            volume_used=plan.volume_used, extra_budget=plan.extra_budget,
            extra_volume=plan.extra_volume,
            orders=plan.table.reset_index().to_dict("records"),
            policies=compare_policies(items, plan).reset_index().to_dict("records"),
            idle_stock=[
                {**row, "cover_days": row["cover_days"] if np.isfinite(row["cover_days"]) else None}
                for row in idle.to_dict("records")
            ],
            skipped=skipped, warnings=[*warnings, *map(str, plan.warnings)],
        )

    return app


app = create_app()
