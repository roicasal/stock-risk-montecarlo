"""Realistic synthetic sales and lead time generator.

Writes three CSV files to ``data/``:

* ``sales_history.csv``  -> date, product_id, units_sold (one row per day and product)
* ``lead_times.csv``     -> product_id, order_date, receipt_date, lead_time_days
* ``products.csv``       -> costs, current stock, price, volume and lot sizes of each product

With ``--stockouts`` the sales come from a store that runs out of stock: they are cut when
the shelf is empty and a ``closing_stock`` column is added. The order file then holds the
store's own orders, including those still in transit. ``--messy`` also writes
``sales_messy.csv``, the same sales with the usual problems of a real export.

Usage: ``python -m src.data_generator [--days 730] [--seed 42] [--out data]``
       ``python -m src.data_generator --stockouts --messy --out data/stockouts``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProductSpec:
    """Data-generating process of one product.

    ``demand_kind``:
      * ``poisson``       regular demand, variance ~ mean
      * ``negbin``        overdispersed demand (``dispersion``; lower = more volatile)
      * ``intermittent``  sells only on ``p_active`` of the days, in ``lot_sizes`` lots
    """

    product_id: str
    name: str
    demand_kind: str
    weekday_factors: tuple[float, ...]  # Monday..Sunday; normalized to mean 1
    unit_cost: float
    order_cost: float  # fixed cost per order
    holding_rate: float  # annual holding cost, as a fraction of unit cost
    current_stock: int
    lt_min: int  # minimum supplier lead time, in days
    lt_extra_mean: float  # mean extra days over the minimum (Gamma)
    lt_delay_prob: float  # probability of a severe delay
    lt_delay_days: int  # maximum severe delay
    n_orders: int  # historical supplier orders
    mean: float = 0.0
    dispersion: float = 1.0
    p_active: float = 1.0
    lot_sizes: tuple[int, ...] = ()
    lot_probs: tuple[float, ...] = ()
    unit_price: float | None = None  # sale price
    unit_volume: float | None = None  # cubic metres
    min_order_qty: int = 1
    order_multiple: int = 1  # units per box


FLAT = (1.0,) * 7

PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec(
        "P001", "Whole milk 1L", "poisson",
        weekday_factors=(0.95, 0.90, 0.90, 0.95, 1.15, 1.30, 0.85),
        unit_cost=0.75, order_cost=3, holding_rate=0.30, current_stock=150,
        lt_min=2, lt_extra_mean=0.8, lt_delay_prob=0.03, lt_delay_days=3,
        n_orders=90, mean=42,
        unit_price=1.05, unit_volume=0.0012, order_multiple=12,
    ),
    ProductSpec(
        "P002", "Craft beer", "negbin",
        weekday_factors=(0.50, 0.50, 0.65, 0.90, 1.60, 1.90, 0.95),
        unit_cost=1.60, order_cost=35, holding_rate=0.25, current_stock=190,
        lt_min=4, lt_extra_mean=2.0, lt_delay_prob=0.08, lt_delay_days=7,
        n_orders=60, mean=18, dispersion=4.0,
        unit_price=2.72, unit_volume=0.0008, min_order_qty=48, order_multiple=24,
    ),
    ProductSpec(  # B2B: closed on Sundays (structurally zero demand)
        "P003", "Printer toner", "negbin",
        weekday_factors=(1.40, 1.25, 1.20, 1.20, 1.10, 0.85, 0.0),
        unit_cost=38.0, order_cost=40, holding_rate=0.25, current_stock=30,
        lt_min=5, lt_extra_mean=3.0, lt_delay_prob=0.10, lt_delay_days=10,
        n_orders=45, mean=3.2, dispersion=1.5,
        unit_price=53.20, unit_volume=0.006,
    ),
    ProductSpec(  # intermittent and lumpy: bought in boxes
        "P004", "Industrial filter", "intermittent",
        weekday_factors=FLAT,
        unit_cost=22.0, order_cost=50, holding_rate=0.25, current_stock=40,
        lt_min=7, lt_extra_mean=5.0, lt_delay_prob=0.12, lt_delay_days=14,
        n_orders=35, p_active=0.18, lot_sizes=(1, 2, 6, 12), lot_probs=(0.25, 0.15, 0.35, 0.25),
        unit_price=33.0, unit_volume=0.015, min_order_qty=12, order_multiple=6,
    ),
    ProductSpec(  # critical spare part with very low turnover
        "P005", "Spare valve", "poisson",
        weekday_factors=FLAT,
        unit_cost=310.0, order_cost=60, holding_rate=0.20, current_stock=2,
        lt_min=20, lt_extra_mean=10.0, lt_delay_prob=0.15, lt_delay_days=30,
        n_orders=14, mean=0.05,
        unit_price=496.0, unit_volume=0.02,
    ),
)


def generate_demand(spec: ProductSpec, weekdays: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Whole daily demand for a sequence of weekdays (0 = Monday)."""
    factors = np.asarray(spec.weekday_factors, dtype=float)
    factors = factors / factors.mean()
    f = factors[weekdays]

    if spec.demand_kind == "poisson":
        return rng.poisson(spec.mean * f)
    if spec.demand_kind == "negbin":  # Gamma-Poisson mixture
        r = spec.dispersion
        return rng.poisson(rng.gamma(r, spec.mean * f / r))
    if spec.demand_kind == "intermittent":
        active = rng.random(len(weekdays)) < np.clip(spec.p_active * f, 0, 1)
        lots = rng.choice(spec.lot_sizes, size=len(weekdays), p=spec.lot_probs)
        return np.where(active, lots, 0)
    raise ValueError(f"unknown demand_kind: {spec.demand_kind!r}")


def generate_lead_times(spec: ProductSpec, size: int, rng: np.random.Generator) -> np.ndarray:
    """Lead times in days: minimum + Gamma tail + occasional severe delays."""
    extra = rng.gamma(2.0, spec.lt_extra_mean / 2.0, size)
    severe = rng.random(size) < spec.lt_delay_prob
    delay = np.where(severe, rng.integers(1, spec.lt_delay_days + 1, size), 0)
    return np.maximum(1, np.rint(spec.lt_min + extra).astype(int) + delay)


def generate_dataset(
    n_days: int = 730, seed: int = 42, start: str = "2024-01-01"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (sales, lead times, product master)."""
    if n_days < 1:
        raise ValueError("n_days must be >= 1")
    dates = pd.date_range(start, periods=n_days, freq="D")
    weekdays = dates.dayofweek.to_numpy()
    sales, leads, master = [], [], []

    # One independent generator per product: adding one leaves the others unchanged.
    for spec, child in zip(PRODUCTS, np.random.SeedSequence(seed).spawn(len(PRODUCTS))):
        rng = np.random.default_rng(child)
        sales.append(pd.DataFrame({
            "date": dates,
            "product_id": spec.product_id,
            "units_sold": generate_demand(spec, weekdays, rng),
        }))
        lt = generate_lead_times(spec, spec.n_orders, rng)
        ordered = dates[np.sort(rng.integers(0, n_days, spec.n_orders))]
        leads.append(pd.DataFrame({
            "product_id": spec.product_id,
            "order_date": ordered,
            "receipt_date": ordered + pd.to_timedelta(lt, unit="D"),
            "lead_time_days": lt,
        }))
        master.append({
            "product_id": spec.product_id,
            "name": spec.name,
            "unit_cost": spec.unit_cost,
            "order_cost": spec.order_cost,
            "holding_rate": spec.holding_rate,
            "current_stock": spec.current_stock,
            "unit_price": spec.unit_price,
            "unit_volume": spec.unit_volume,
            "min_order_qty": spec.min_order_qty,
            "order_multiple": spec.order_multiple,
        })

    return (
        pd.concat(sales, ignore_index=True),
        pd.concat(leads, ignore_index=True),
        pd.DataFrame(master),
    )


# --------------------------------------------------------------------------
# Store with stockouts
# --------------------------------------------------------------------------

@dataclass
class StockoutDataset:
    """What a store records when it runs out of stock, plus the demand it never saw."""

    sales: pd.DataFrame  # date, product_id, units_sold, closing_stock
    orders: pd.DataFrame  # receipt_date is empty for orders in transit
    products: pd.DataFrame
    true_demand: pd.DataFrame  # date, product_id, demand


def mean_daily_demand(spec: ProductSpec) -> float:
    """Average daily demand of the generating process."""
    if spec.demand_kind == "intermittent":
        return spec.p_active * float(np.dot(spec.lot_sizes, spec.lot_probs))
    return spec.mean


def _run_store(
    spec: ProductSpec, demand: np.ndarray, lead_times: np.ndarray, reorder_factor: float
) -> tuple[np.ndarray, np.ndarray, int, list[tuple[int, int, int]]]:
    """Return (sales, closing stock, final stock, orders as (day, lead time, units))."""
    mean = mean_daily_demand(spec)
    delay = spec.lt_delay_prob * (1 + spec.lt_delay_days) / 2
    reorder_point = int(round(
        reorder_factor * mean * (spec.lt_min + spec.lt_extra_mean + delay)
    ))
    annual_cost = spec.holding_rate * spec.unit_cost
    lot = max(1, int(round(np.sqrt(2 * 365 * mean * spec.order_cost / annual_cost))))

    n_days = len(demand)
    sold, closing = np.empty(n_days, dtype=np.int64), np.empty(n_days, dtype=np.int64)
    on_hand, on_order = reorder_point + lot, 0
    arrivals: dict[int, int] = {}
    orders = []
    for t in range(n_days):
        sold[t] = min(demand[t], on_hand)
        closing[t] = on_hand - sold[t]  # counted before the evening delivery
        received = arrivals.pop(t, 0)
        on_hand = int(closing[t]) + received
        on_order -= received
        if on_hand + on_order <= reorder_point:
            units = ((reorder_point - on_hand - on_order) // lot + 1) * lot
            lead = int(lead_times[len(orders)])
            orders.append((t, lead, units))
            arrivals[t + lead] = arrivals.get(t + lead, 0) + units
            on_order += units
    return sold, closing, on_hand, orders


def generate_stockout_dataset(
    n_days: int = 730, seed: int = 42, start: str = "2024-01-01", reorder_factor: float = 0.5
) -> StockoutDataset:
    """Simulate a store that reorders too late, so part of the demand is never recorded.

    Demand is the same as in ``generate_dataset`` with the same seed. The store reorders at
    ``reorder_factor`` times the mean lead time demand: the lower, the more stockouts.
    """
    if n_days < 1 or reorder_factor < 0:
        raise ValueError("n_days >= 1 and reorder_factor >= 0 are required")
    dates = pd.date_range(start, periods=n_days, freq="D")
    weekdays = dates.dayofweek.to_numpy()
    sales, orders, truth = [], [], []
    products = generate_dataset(1, seed, start)[2]

    for spec, child in zip(PRODUCTS, np.random.SeedSequence(seed).spawn(len(PRODUCTS))):
        rng = np.random.default_rng(child)
        demand = generate_demand(spec, weekdays, rng)
        lead_times = generate_lead_times(spec, n_days, rng)
        sold, closing, stock, placed = _run_store(spec, demand, lead_times, reorder_factor)
        base = {"date": dates, "product_id": spec.product_id}
        sales.append(pd.DataFrame(base | {"units_sold": sold, "closing_stock": closing}))
        truth.append(pd.DataFrame(base | {"demand": demand}))
        products.loc[products["product_id"] == spec.product_id, "current_stock"] = stock

        day, lead, units = np.array(placed, dtype=np.int64).reshape(-1, 3).T
        received = day + lead < n_days
        orders.append(pd.DataFrame({
            "order_id": [f"{spec.product_id}-{i:04d}" for i in range(1, len(placed) + 1)],
            "product_id": spec.product_id,
            "order_date": dates[day],
            "receipt_date": pd.Series(
                dates[day] + pd.to_timedelta(lead, unit="D")
            ).where(received),
            "lead_time_days": pd.array(np.where(received, lead, 0), dtype="Int64"),
            "quantity": units,
        }))
        orders[-1].loc[~received, "lead_time_days"] = pd.NA

    return StockoutDataset(
        pd.concat(sales, ignore_index=True), pd.concat(orders, ignore_index=True), products,
        pd.concat(truth, ignore_index=True),
    )


def make_messy(sales: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Damage a clean sales table the way real exports are: every cell becomes text.

    Spanish headers, day-first dates, repeated rows, returns, typing errors and lost rows.
    """
    rng = np.random.default_rng(seed)
    n = len(sales)
    out = pd.DataFrame({
        "Fecha": sales["date"].dt.strftime("%d/%m/%Y"),
        "Código": sales["product_id"],
        "Unidades vendidas": sales["units_sold"].astype(str),
    })
    if "closing_stock" in sales:
        out["Stock final"] = sales["closing_stock"].astype(str)
    units, few = "Unidades vendidas", max(1, n // 400)

    def rows(size: int) -> np.ndarray:
        return rng.choice(n, size=min(size, n), replace=False)

    iso = rows(n // 20)
    out.loc[iso, "Fecha"] = sales["date"].dt.strftime("%Y-%m-%d").iloc[iso]
    spaced = rows(n // 20)
    out.loc[spaced, "Código"] = " " + out["Código"].iloc[spaced].str.lower() + " "
    sold = np.flatnonzero(sales["units_sold"].to_numpy() > 0)
    typo = rng.choice(sold, size=min(few, len(sold)), replace=False)
    out.loc[typo, units] = out[units].iloc[typo] + "00"  # 12 typed as 1200
    out.loc[rows(few), units] = "n/a"
    out.loc[rows(few), "Fecha"] = "31/02/2025"
    returns = out.iloc[rng.choice(sold, size=min(few, len(sold)), replace=False)].copy()
    returns[units] = "-1"
    out = out.drop(index=rows(few))
    return pd.concat([out, out.iloc[: 2 * few], returns], ignore_index=True)


def main() -> None:
    """Write the CSV files."""
    parser = argparse.ArgumentParser(description="Generate the synthetic data")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--stockouts", action="store_true",
                        help="cut sales when stock runs out and add closing_stock")
    parser.add_argument("--messy", action="store_true",
                        help="also write sales_messy.csv, with typical export errors")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stockouts:
        store = generate_stockout_dataset(args.days, args.seed)
        tables = (store.sales, store.orders, store.products)
    else:
        tables = generate_dataset(args.days, args.seed)
    files = dict(zip(("sales_history.csv", "lead_times.csv", "products.csv"), tables))
    if args.messy:
        files["sales_messy.csv"] = make_messy(tables[0], args.seed)
    for name, df in files.items():
        df.to_csv(args.out / name, index=False, encoding="utf-8")
        print(f"{args.out / name}: {len(df)} rows")


if __name__ == "__main__":
    main()
