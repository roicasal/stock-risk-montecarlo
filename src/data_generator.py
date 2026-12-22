"""Realistic synthetic sales and lead time generator.

Writes three CSV files to ``data/``:

* ``sales_history.csv``  -> date, product_id, units_sold (one row per day and product)
* ``lead_times.csv``     -> product_id, order_date, receipt_date, lead_time_days
* ``products.csv``       -> costs and current stock of each product

Usage: ``python -m src.data_generator [--days 730] [--seed 42] [--out data]``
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


FLAT = (1.0,) * 7

PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec(
        "P001", "Whole milk 1L", "poisson",
        weekday_factors=(0.95, 0.90, 0.90, 0.95, 1.15, 1.30, 0.85),
        unit_cost=0.75, order_cost=3, holding_rate=0.30, current_stock=150,
        lt_min=2, lt_extra_mean=0.8, lt_delay_prob=0.03, lt_delay_days=3,
        n_orders=90, mean=42,
    ),
    ProductSpec(
        "P002", "Craft beer", "negbin",
        weekday_factors=(0.50, 0.50, 0.65, 0.90, 1.60, 1.90, 0.95),
        unit_cost=1.60, order_cost=35, holding_rate=0.25, current_stock=190,
        lt_min=4, lt_extra_mean=2.0, lt_delay_prob=0.08, lt_delay_days=7,
        n_orders=60, mean=18, dispersion=4.0,
    ),
    ProductSpec(  # B2B: closed on Sundays (structurally zero demand)
        "P003", "Printer toner", "negbin",
        weekday_factors=(1.40, 1.25, 1.20, 1.20, 1.10, 0.85, 0.0),
        unit_cost=38.0, order_cost=40, holding_rate=0.25, current_stock=30,
        lt_min=5, lt_extra_mean=3.0, lt_delay_prob=0.10, lt_delay_days=10,
        n_orders=45, mean=3.2, dispersion=1.5,
    ),
    ProductSpec(  # intermittent and lumpy: bought in boxes
        "P004", "Industrial filter", "intermittent",
        weekday_factors=FLAT,
        unit_cost=22.0, order_cost=50, holding_rate=0.25, current_stock=40,
        lt_min=7, lt_extra_mean=5.0, lt_delay_prob=0.12, lt_delay_days=14,
        n_orders=35, p_active=0.18, lot_sizes=(1, 2, 6, 12), lot_probs=(0.25, 0.15, 0.35, 0.25),
    ),
    ProductSpec(  # critical spare part with very low turnover
        "P005", "Spare valve", "poisson",
        weekday_factors=FLAT,
        unit_cost=310.0, order_cost=60, holding_rate=0.20, current_stock=2,
        lt_min=20, lt_extra_mean=10.0, lt_delay_prob=0.15, lt_delay_days=30,
        n_orders=14, mean=0.05,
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
        })

    return (
        pd.concat(sales, ignore_index=True),
        pd.concat(leads, ignore_index=True),
        pd.DataFrame(master),
    )


def main() -> None:
    """Write the three CSV files."""
    parser = argparse.ArgumentParser(description="Generate the synthetic data")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    names = ("sales_history.csv", "lead_times.csv", "products.csv")
    for name, df in zip(names, generate_dataset(args.days, args.seed)):
        df.to_csv(args.out / name, index=False, encoding="utf-8")
        print(f"{args.out / name}: {len(df)} rows")


if __name__ == "__main__":
    main()
