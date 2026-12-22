"""End-to-end pipeline: validate -> clean -> detect stockouts -> store -> simulate -> record.

Usage:
    python -m src.pipeline                                   # CSV files in data/
    python -m src.pipeline --data data/stockouts             # history with stockouts
    python -m src.pipeline --data data/stockouts --sales data/stockouts/sales_messy.csv

The data goes to ``data/stock_risk.db``, or to the database in ``DATABASE_URL``. Running it
again with the same files does not duplicate data; it only adds a new set of recommendations.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.censoring import CENSORING_METHODS, detect_censored
from src.data_validation import (
    CleaningConfig, CleaningResult, DataQualityReport, DataValidationError, OrderSchema,
    clean_orders, clean_products, clean_sales,
)
from src.database import (
    ProductHistory, RecommendationRun, get_engine, list_products, load_history, upsert_orders,
    upsert_products, upsert_sales,
)
from src.simulation import N_PATHS, analyze_product, fit_demand, fit_lead_time, order_quantity

DEFAULT_UNIT_COST = 10.0


@dataclass
class CleanData:
    """The three clean tables, consistent with each other."""

    sales: CleaningResult
    products: CleaningResult
    orders: CleaningResult
    assumed: tuple[str, ...] = ()  # tables filled with defaults because no file was given

    @property
    def reports(self) -> list[DataQualityReport]:
        """Reports of the files that were given."""
        reports = [self.sales.report, self.products.report, self.orders.report]
        return [report for report in reports if report.dataset not in self.assumed]

    @property
    def score(self) -> float:
        """Overall quality: that of the worst file, since the engine needs all three."""
        return min(report.score for report in self.reports)


@dataclass
class PipelineResult:
    """Outcome of one execution."""

    batch_id: str
    data: CleanData
    new_rows: dict[str, int]
    runs: pd.DataFrame  # one row per product
    skipped: dict[str, str] = field(default_factory=dict)  # product -> reason


def _drop_unknown_products(result: CleaningResult, known: set[str]) -> None:
    """Keep only products of the master: the rest have no cost and cannot be analyzed."""
    outside = ~result.data["product_id"].isin(known)
    if not outside.any():
        return
    names = sorted(result.data.loc[outside, "product_id"].unique())
    result.report.add(
        "unknown_products", "error", int(outside.sum()),
        f"Rows of products missing from the product file: {', '.join(names[:5])}",
    )
    result.data = result.data[~outside].reset_index(drop=True)
    result.report.rows_clean = len(result.data)
    result.report.products = result.data["product_id"].nunique()
    result.report.finish()


def _match_products(result: CleaningResult, known: set[str]) -> None:
    """Use the identifiers of the master, whatever their case, and drop unknown products."""
    by_case = {pid.casefold(): pid for pid in known}
    ids = result.data["product_id"]
    result.data["product_id"] = ids.str.casefold().map(by_case).fillna(ids)
    _drop_unknown_products(result, known)


def validate_and_clean(
    sales, products=None, orders=None, config: CleaningConfig | None = None
) -> CleanData:
    """Clean the three sources (paths, bytes or DataFrames) and match their products.

    Without ``products``, every product costs ``DEFAULT_UNIT_COST`` and has no stock; without
    ``orders``, there are no lead times. ``CleanData.assumed`` says which ones are missing.
    """
    clean = clean_sales(sales, config)
    assumed = []
    if products is None:
        assumed.append("products")
        products = pd.DataFrame({"product_id": clean.data["product_id"].unique(),
                                 "unit_cost": DEFAULT_UNIT_COST})
    if orders is None:
        assumed.append("orders")
        columns = list(OrderSchema.to_schema().columns)
        supplier = CleaningResult(
            pd.DataFrame(columns=columns), DataQualityReport(dataset="orders", source="none")
        )
    else:
        supplier = clean_orders(orders, config)
    data = CleanData(clean, clean_products(products, config), supplier, tuple(assumed))
    for result in (data.sales, data.orders):
        _match_products(result, set(data.products.data["product_id"]))
    if data.sales.data.empty:
        raise DataValidationError("No sale belongs to a product of the product file")
    return data


def store(session: Session, data: CleanData, shop_id: int | None = None) -> dict[str, int]:
    """Load the clean tables; return the number of new rows in each one."""
    return {
        "products": upsert_products(session, data.products.data, shop_id),
        "daily_sales": upsert_sales(session, data.sales.data, shop_id),
        "purchase_orders": upsert_orders(session, data.orders.data, shop_id),
    }


@dataclass
class IngestResult:
    """What one load changed."""

    new_rows: dict[str, int]  # one entry per file given
    reports: list[DataQualityReport]

    @property
    def score(self) -> float:
        """Quality of the worst file."""
        return min(report.score for report in self.reports)


def ingest(
    session: Session, *, sales=None, products=None, orders=None,
    config: CleaningConfig | None = None, min_quality: float = 0.0, shop_id: int | None = None,
) -> IngestResult:
    """Clean and load any subset of the three files for a shop that may have data already.

    Sales and orders must belong to products of the file or of that shop. The caller owns the
    transaction: if this raises, roll it back and nothing is stored.
    """
    if sales is None and products is None and orders is None:
        raise DataValidationError("No file was given")
    known = {product.product_id for product in list_products(session, shop_id)}
    loads = []
    if products is not None:
        master = clean_products(products, config, "products")
        by_case = {pid.casefold(): pid for pid in known}  # sku1 is not a new product
        ids = master.data["product_id"]
        master.data["product_id"] = ids.str.casefold().map(by_case).fillna(ids)
        known |= set(master.data["product_id"])
        loads.append(("products", master, upsert_products))
    if not known:
        raise DataValidationError("The database has no products yet: load the product file")
    for name, source, clean, upsert in (
        ("sales", sales, clean_sales, upsert_sales), ("orders", orders, clean_orders, upsert_orders)
    ):
        if source is None:
            continue
        result = clean(source, config, name)
        _match_products(result, known)
        if result.data.empty:
            raise DataValidationError(f"No row of the {name} file belongs to a known product")
        loads.append((name, result, upsert))
    outcome = IngestResult({}, [result.report for _, result, _ in loads])
    if outcome.score < min_quality:
        raise DataValidationError(
            f"Data quality {outcome.score:.1f} is below the required {min_quality:.1f}"
        )
    outcome.new_rows = {
        name: upsert(session, result.data, shop_id) for name, result, upsert in loads
    }
    return outcome


def recommend(
    history: ProductHistory, *, batch_id: str, service_level: float = 0.95,
    n_paths: int = N_PATHS, seed: int = 0, censoring: str = "mle",
    data_quality_score: float | None = None,
) -> RecommendationRun:
    """Fit, simulate and build the audit record of one product (not saved yet)."""
    product = history.product
    demand = fit_demand(
        history.sales, seed=seed, available=history.available, censoring=censoring
    )
    metrics = analyze_product(
        demand, fit_lead_time(history.lead_times), unit_cost=product.unit_cost,
        order_cost=product.order_cost, holding_rate=product.holding_rate,
        current_stock=product.current_stock, service_level=service_level, n_paths=n_paths,
        seed=seed,
    )
    # What is already on its way counts: ordering it again would double the stock.
    position = product.current_stock + history.on_order
    order_today = 0
    if demand.mean > 0:
        order_today = int(order_quantity(position, metrics.reorder_point, metrics.order_qty))
    return RecommendationRun(
        shop_id=product.shop_id,
        batch_id=batch_id,
        product_id=product.product_id,
        data_until=history.data_until.date(),
        parameters={
            "service_level": service_level, "n_paths": n_paths, "seed": seed,
            "censoring": censoring, "unit_cost": product.unit_cost,
            "order_cost": product.order_cost, "holding_rate": product.holding_rate,
            "history_days": len(history.sales), "lead_times": len(history.lead_times),
        },
        demand_model=metrics.demand_model,
        mean_daily_demand=metrics.mean_daily_demand,
        observed_mean_sales=float(history.sales.mean()),
        censored_days=int(history.is_censored.sum()),
        current_stock=product.current_stock,
        on_order=history.on_order,
        reorder_point=metrics.reorder_point,
        safety_stock=float(metrics.safety_stock),
        order_qty=metrics.order_qty,
        order_today=order_today,
        cycle_service_level=float(metrics.cycle_service_level),
        stockout_prob_current=metrics.stockout_prob_current,
        data_quality_score=data_quality_score,
        warnings=[str(w) for w in metrics.warnings],
    )


def run_pipeline(
    sales, products, orders, *, url: str | None = None, config: CleaningConfig | None = None,
    min_quality: float = 0.0, shop_id: int | None = None, **options,
) -> PipelineResult:
    """Run every step for one shop; by default, the local one.

    ``options`` are those of ``recommend``.

    Nothing is stored if the quality score is below ``min_quality``. Each load is a single
    transaction: it is stored whole or not at all.
    """
    data = validate_and_clean(sales, products, orders, config)
    if data.score < min_quality:
        raise DataValidationError(
            f"Data quality {data.score:.1f} is below the required {min_quality:.1f}"
        )
    batch_id = str(uuid.uuid4())
    engine = get_engine(url)
    try:
        with Session(engine) as session, session.begin():
            new_rows = store(session, data, shop_id)
        skipped, rows = {}, []
        with Session(engine) as session, session.begin():
            for product in list_products(session, shop_id):
                try:
                    history = load_history(session, product.product_id, shop_id)
                    if not len(history.lead_times):
                        raise ValueError(f"{product.product_id}: no received orders")
                except ValueError as error:
                    skipped[product.product_id] = str(error)
                    continue
                run = recommend(
                    history, batch_id=batch_id, data_quality_score=data.score, **options
                )
                session.add(run)
                rows.append({"name": product.name} | {
                    c.name: getattr(run, c.name) for c in RecommendationRun.__table__.columns
                    if c.name not in ("id", "shop_id", "created_at")
                })
    finally:
        engine.dispose()
    columns = ["product_id"] if not rows else None
    return PipelineResult(
        batch_id, data, new_rows,
        pd.DataFrame(rows, columns=columns).set_index("product_id"), skipped,
    )


def write_reports(data: CleanData, folder: Path) -> list[Path]:
    """Write the quality reports (JSON and Markdown) and the discarded rows."""
    folder.mkdir(parents=True, exist_ok=True)
    combined = "[\n" + ",\n".join(r.to_json() for r in data.reports) + "\n]\n"
    text = f"# Data quality report\n\nOverall score: **{data.score:.1f} / 100**\n\n"
    text += "\n".join(r.to_markdown() for r in data.reports)
    files = {"data_quality.json": combined, "data_quality.md": text}
    paths = []
    for name, content in files.items():
        paths.append(folder / name)
        paths[-1].write_text(content, encoding="utf-8")
    for result in (data.sales, data.products, data.orders):
        path = folder / f"discarded_{result.report.dataset}.csv"
        path.unlink(missing_ok=True)  # may be left from an earlier run
        if len(result.discarded):
            result.discarded.to_csv(path, index=False, encoding="utf-8")
            paths.append(path)
    return paths


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Validate, clean, store and analyze the data of a store",
    )
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="folder with sales_history.csv, products.csv and lead_times.csv")
    parser.add_argument("--sales", type=Path, help="sales file, instead of the one in --data")
    parser.add_argument("--products", type=Path, help="product file")
    parser.add_argument("--orders", type=Path, help="supplier order file")
    parser.add_argument("--database-url", help="overrides DATABASE_URL")
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--paths", type=int, default=N_PATHS, help="Monte Carlo paths")
    parser.add_argument("--censoring", choices=CENSORING_METHODS, default="mle",
                        help="how to treat days that ended without stock")
    parser.add_argument("--min-quality", type=float, default=0.0,
                        help="stop before storing anything below this score (0-100)")
    parser.add_argument("--reports", type=Path, default=Path("results/pipeline"),
                        help="folder for the quality reports")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; return the exit code (2 if the data is not usable)."""
    args = _parser().parse_args(argv)
    if not 0 < args.service_level < 1 or args.paths < 1:
        print("error: --service-level must be in (0, 1) and --paths >= 1", file=sys.stderr)
        return 2
    try:
        result = run_pipeline(
            args.sales or args.data / "sales_history.csv",
            args.products or args.data / "products.csv",
            args.orders or args.data / "lead_times.csv",
            url=args.database_url, min_quality=args.min_quality,
            service_level=args.service_level, n_paths=args.paths, censoring=args.censoring,
        )
    except (DataValidationError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except SQLAlchemyError as error:
        # The full text may include the connection string.
        print(f"error: database failure ({type(error).__name__})", file=sys.stderr)
        return 1
    except ModuleNotFoundError as error:
        print(f"error: missing database driver ({error.name}): pip install \"psycopg[binary]\"",
              file=sys.stderr)
        return 1

    data = result.data
    print("1. Validation and cleaning")
    for report in data.reports:
        print(f"   {report.dataset:<9} {report.rows_read:>6} rows read, "
              f"{report.rows_discarded} discarded, {report.duplicates_removed} duplicates, "
              f"score {report.score:.1f}")
        for issue in report.issues:
            if issue.severity != "info":
                print(f"     [{issue.severity}] {issue.message}: {issue.count}")
    sales = data.sales.data
    n_censored = int(detect_censored(sales).sum())
    print(f"2. Stockouts: {n_censored} of {len(sales)} product-days ended without stock")
    print("3. Database: " + ", ".join(f"{n} new {t}" for t, n in result.new_rows.items()))
    print(f"4. Recommendations (batch {result.batch_id})")
    if len(result.runs):
        table = result.runs[[
            "name", "demand_model", "observed_mean_sales", "mean_daily_demand", "censored_days",
            "current_stock", "on_order", "reorder_point", "safety_stock", "order_today",
        ]]
        print(table.to_string(float_format=lambda v: f"{v:.2f}"))
        for pid, notes in result.runs["warnings"].items():
            for note in notes:
                print(f"   [warning] {pid}: {note}")
    for reason in result.skipped.values():
        print(f"   [skipped] {reason}")
    print("5. Reports: " + ", ".join(str(p) for p in write_reports(data, args.reports)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
