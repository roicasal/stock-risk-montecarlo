"""From clean files to a multi-product purchase plan.

Usage:
    python -m src.portfolio --budget 1500 --space 2
    python -m src.portfolio --data data/stockouts --budget 1000 --review-days 14
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from src.censoring import available_units, detect_censored
from src.data_validation import DataValidationError, clean_sales
from src.database import (
    OPTIONAL_PRODUCT_COLUMNS, get_settings, inactive_products, list_products, load_history,
    resolve_shop,
)
from src.i18n import Translator
from src.optimizer import (
    PlanItem, PurchasePlan, build_item, compare_policies, find_excess_stock, optimize_portfolio,
)
from src.pipeline import CleanData, validate_and_clean
from src.planning import ENGLISH, MIN_DAYS, UploadError, csv_bytes, parse_sales_upload, safe_text
from src.simulation import N_PATHS, fit_demand, fit_lead_time, lead_time_from_moments


@dataclass
class StoreProduct:
    """History of one product, ready for the engine."""

    product: dict  # row of the product master
    sales: pd.Series  # known days only
    available: pd.Series  # units that could have been sold; infinity if unknown
    n_censored: int
    lead_times: tuple[int, ...]  # received orders; empty if there is no history
    pending: tuple[tuple[int, int], ...]  # in transit: (days since ordered, units)
    today: pd.Timestamp  # last day with data in the whole file


def read_upload(
    sales: bytes, products: bytes | None = None, orders: bytes | None = None
) -> CleanData:
    """Clean the user's files. Raises ``UploadError``, with a message that can be translated."""
    try:
        history = clean_sales(sales, name="sales").data
    except DataValidationError as error:
        parse_sales_upload(sales)  # stricter: says which row is wrong, in any language
        raise UploadError("csv.unusable", detail=str(error)) from error
    if (history["date"].max() - history["date"].min()).days + 1 < MIN_DAYS:
        raise UploadError("csv.short", days=MIN_DAYS)
    try:
        return validate_and_clean(sales, products, orders)
    except DataValidationError as error:
        raise UploadError("csv.unusable", detail=str(error)) from error


def store_products(data: CleanData) -> dict[str, StoreProduct]:
    """Split the clean tables by product. Products without any sales row are left out."""
    today = data.sales.data["date"].max()
    sales = data.sales.data.assign(is_censored=detect_censored(data.sales.data))
    by_product = dict(tuple(sales.groupby("product_id")))
    orders = dict(tuple(data.orders.data.groupby("product_id")))
    empty = data.orders.data.iloc[:0]
    result = {}
    for row in data.products.data.to_dict("records"):
        pid = row["product_id"]
        if pid not in by_product:
            continue
        rows = by_product[pid].set_index("date")
        placed = orders.get(pid, empty)
        received = placed[placed["received_date"].notna()]
        waiting = placed[placed["received_date"].isna() & placed["quantity"].notna()]
        result[pid] = StoreProduct(
            product=row,
            sales=rows["units_sold"],
            available=pd.Series(available_units(
                rows["units_sold"], rows["closing_stock"], rows["is_censored"]
            ), index=rows.index),
            n_censored=int(rows["is_censored"].sum()),
            lead_times=tuple(
                max(1, (r - o).days) for o, r in zip(received["order_date"],
                                                     received["received_date"])
            ),
            pending=tuple(
                (max(0, (today - o).days), int(q))
                for o, q in zip(waiting["order_date"], waiting["quantity"])
            ),
            today=today,
        )
    return result


def load_products(
    session: Session, only: set[str] | None = None, shop_id: int | None = None
) -> tuple[dict[str, StoreProduct], dict[str, str]]:
    """``store_products`` for one shop of the database. Also says why others are left out."""
    shop_id = resolve_shop(session, shop_id)
    histories, skipped = {}, {}
    inactive = inactive_products(session, shop_id) if only is None else set()
    for product in list_products(session, shop_id):
        if only is not None and product.product_id not in only:
            continue
        if product.product_id in inactive:
            skipped[product.product_id] = f"{product.product_id}: no longer for sale in Shopify"
            continue
        try:
            histories[product.product_id] = load_history(
                session, product.product_id, shop_id
            )
        except ValueError as error:  # no sales
            skipped[product.product_id] = str(error)
    today = max((h.data_until for h in histories.values()), default=None)
    columns = ["product_id", "name", "unit_cost", "order_cost", "holding_rate", "current_stock",
               *OPTIONAL_PRODUCT_COLUMNS]
    settings = get_settings(session, shop_id)
    defaults = {} if settings is None else {
        "min_order_qty": settings.min_order_qty, "unit_volume": settings.unit_volume,
    }

    def value(product, column):
        own = getattr(product, column)
        return defaults.get(column) if own is None else own

    return {
        pid: StoreProduct(
            product={c: value(h.product, c) for c in columns}, sales=h.sales,
            available=h.available, n_censored=int(h.is_censored.sum()),
            lead_times=tuple(int(days) for days in h.lead_times),
            pending=tuple((max(0, (today.date() - day).days), units) for day, units in h.pending),
            today=today,
        )
        for pid, h in histories.items()
    }, skipped


def analyze_store(
    products: dict[str, StoreProduct], *, default_lead: tuple[float, float] = (7.0, 2.0),
    **options,
) -> list[PlanItem]:
    """Fit and simulate every product. ``options`` are those of ``build_item``.

    ``default_lead`` (mean and standard deviation, in days) is for products without history.
    """
    return [
        build_item(
            p.product, fit_demand(p.sales, available=p.available),
            fit_lead_time(p.lead_times) if p.lead_times else lead_time_from_moments(*default_lead),
            today_weekday=p.today.dayofweek, pending=p.pending, **options,
        )
        for p in products.values()
    ]


def plan_to_csv(
    plan: PurchasePlan, names: dict[str, str] | None = None, t: Translator = ENGLISH
) -> bytes:
    """Purchase plan as a CSV that Excel opens directly in the language of ``t``."""
    table = plan.table
    names = names or table["name"].to_dict()
    return csv_bytes(pd.DataFrame({
        t("plan.csv.code"): [safe_text(pid) for pid in table.index],
        t("app.product"): [safe_text(names[pid]) for pid in table.index],
        t("app.metric.order"): table["order_qty"],
        t("plan.col.target"): table["target_qty"],
        t("plan.col.status"): [t(f"plan.status.{s}") for s in table["status"]],
        f"{t('plan.col.spend')} (€)": table["spend"].round(2),
        t("plan.csv.volume"): table["volume"].round(4),
        f"{t('plan.col.before')} (%)": (100 * table["risk_without"]).round(1),
        f"{t('plan.col.after')} (%)": (100 * table["risk_after"]).round(1),
        f"{t('plan.col.margin')} (€)": table["margin_at_risk"].round(2),
        t("row.stock"): table["on_hand"],
        t("plan.col.transit"): table["on_order"],
    }), t)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; return the exit code (2 if the data is not usable)."""
    parser = argparse.ArgumentParser(description="Multi-product purchase plan")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="folder with sales_history.csv, products.csv and lead_times.csv")
    parser.add_argument("--budget", type=float, help="maximum purchase value, in euros")
    parser.add_argument("--space", type=float, help="warehouse capacity, in cubic metres")
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--review-days", type=int, default=7,
                        help="days until the next chance to order")
    parser.add_argument("--max-cover", type=float, default=60,
                        help="days of demand above which stock is excess")
    parser.add_argument("--paths", type=int, default=N_PATHS, help="Monte Carlo paths")
    args = parser.parse_args(argv)
    try:
        data = validate_and_clean(*(
            args.data / name for name in ("sales_history.csv", "products.csv", "lead_times.csv")
        ))
        items = analyze_store(store_products(data), service_level=args.service_level,
                              review_days=args.review_days, n_paths=args.paths)
        plan = optimize_portfolio(items, max_budget=args.budget, max_volume=args.space,
                                  service_level=args.service_level)
        excess = find_excess_stock(items, args.max_cover)
    except (DataValidationError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    show = {"float_format": lambda v: f"{v:.3f}" if np.isfinite(v) else "inf"}
    print(plan.table.drop(columns=["volume", "risk_before_arrival"]).to_string(**show))
    print(f"\nSpend: {plan.spend:.2f} EUR ({plan.ideal_spend:.2f} without limits). "
          f"Space used: {plan.volume_used:.3f} m3")
    if plan.extra_budget:
        print(f"Extra budget to reach the target for every product: {plan.extra_budget:.2f} EUR")
    if plan.extra_volume:
        print(f"Extra space to reach the target for every product: {plan.extra_volume:.3f} m3")
    for note in plan.warnings:
        print(f"[warning] {note}")
    print("\nPolicies compared\n" + compare_policies(items, plan).to_string(**show))
    print("\nExcess stock\n" + (excess.to_string(**show) if len(excess) else "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
