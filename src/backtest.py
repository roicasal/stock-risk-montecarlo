"""Rolling backtest: Monte Carlo versus the classic z * sigma baseline.

At each origin (every ``refit_every`` days) both methods are fitted ONLY on the
information available at that moment, and their policy is applied until the next origin
against real demand and lead times. Rules against data leakage (``training_slice``):

* sales: only days before the origin;
* lead times: only orders already RECEIVED before the origin. An order in transit has a
  past order date, but its lead time is still unknown;
* the lot size Q (EOQ) is also computed from training demand.

Both methods share Q, demand, lead times and initial stock relative to their reorder
point, so the reorder point is the only difference.

Usage: ``python -m src.backtest [--window 365] [--histories 30]``
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data_generator import generate_dataset
from src.simulation import (
    N_PATHS, Scenarios, analyze_product, economic_order_qty, fit_demand, fit_lead_time,
    load_sales_csv, simulate_lead_time_demand, simulate_policy,
)

METHODS = ("montecarlo", "normal")
LEVELS = (0.90, 0.95)


@dataclass(frozen=True)
class BacktestConfig:
    """Settings of one backtest run."""

    window: int = 365  # evaluated days, at the end of the history
    refit_every: int = 30
    service_level: float = 0.95
    n_paths: int = N_PATHS
    phases: int = 200  # repetitions with different initial stock
    lost_sale_factor: float = 0.5  # cost per lost unit / unit cost
    seed: int = 0


# --------------------------------------------------------------------------
# Time splits and forecasts
# --------------------------------------------------------------------------

def rolling_origins(index: pd.DatetimeIndex, window: int, refit_every: int) -> pd.DatetimeIndex:
    """Recalibration dates; the first one is the start of the evaluation window."""
    if refit_every < 1 or not 1 <= window < len(index):
        raise ValueError("refit_every >= 1 and 1 <= window < days of history are required")
    return index[-window:][::refit_every]


def training_slice(
    sales: pd.Series, leads: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[pd.Series, np.ndarray]:
    """What was known at the start of day ``cutoff``, and nothing more."""
    known_leads = leads.loc[leads["receipt_date"] < cutoff, "lead_time_days"].to_numpy()
    return sales[sales.index < cutoff], known_leads


@dataclass
class Forecast:
    """Decisions and intervals issued at one origin."""

    cutoff: pd.Timestamp
    order_qty: int
    reorder_point: dict[str, int]
    intervals: dict[tuple[str, float], tuple[float, float]]
    demand_model: str


def make_forecast(
    sales: pd.Series, leads: pd.DataFrame, cutoff: pd.Timestamp, product, cfg: BacktestConfig
) -> Forecast:
    """Fit both methods on the information available before ``cutoff``."""
    past_sales, past_leads = training_slice(sales, leads, cutoff)
    if len(past_sales) < 2 or len(past_leads) < 2:
        raise ValueError(f"Not enough history before {cutoff.date()}")
    qty = economic_order_qty(
        past_sales.mean() * 365, product.order_cost, product.holding_rate * product.unit_cost
    )

    demand, lead = fit_demand(past_sales), fit_lead_time(past_leads)
    metrics = analyze_product(
        demand, lead, unit_cost=product.unit_cost, service_level=cfg.service_level,
        order_qty=qty, n_paths=cfg.n_paths, seed=cfg.seed,
    )
    ltd = simulate_lead_time_demand(demand, lead, cfg.n_paths, cfg.seed)

    # Baseline: D_L ~ Normal with textbook sample statistics.
    mean_d, sd_d = past_sales.mean(), past_sales.std(ddof=1)
    mean_l, sd_l = past_leads.mean(), past_leads.std(ddof=1)
    mean, sd = mean_l * mean_d, np.sqrt(mean_l * sd_d**2 + mean_d**2 * sd_l**2)

    intervals = {}
    for level in LEVELS:
        tail = (1 - level) / 2
        lo, hi = np.quantile(ltd, [tail, 1 - tail], method="inverted_cdf")
        z = stats.norm.ppf(1 - tail)
        intervals["montecarlo", level] = (float(lo), float(hi))
        intervals["normal", level] = (float(mean - z * sd), float(mean + z * sd))
    return Forecast(
        cutoff, qty,
        {
            "montecarlo": metrics.reorder_point,
            "normal": int(np.ceil(mean + stats.norm.ppf(cfg.service_level) * sd)),
        },
        intervals, demand.kind,
    )


# --------------------------------------------------------------------------
# Evaluation against reality
# --------------------------------------------------------------------------

def realized_lead_times(leads: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Actual lead time an order placed on each date would have had.

    It is that of the next historical order from that date on (or the last one, if none).
    """
    ordered = leads.sort_values("order_date", kind="stable")
    pos = np.searchsorted(ordered["order_date"].to_numpy(), dates.to_numpy(), side="left")
    return ordered["lead_time_days"].to_numpy()[np.minimum(pos, len(ordered) - 1)]


def lead_time_demand_actuals(sales: pd.Series, leads: pd.DataFrame, dates) -> pd.DataFrame:
    """Actual demand over the L days after each date; drops incomplete windows."""
    lt = realized_lead_times(leads, dates)
    cumulative = np.append(0, np.cumsum(sales.to_numpy()))
    first = sales.index.get_indexer(dates) + 1  # orders are placed at the end of the day
    complete = first + lt <= len(sales)
    first, lt = first[complete], lt[complete]
    return pd.DataFrame(
        {"actual": cumulative[first + lt] - cumulative[first], "lead_time": lt},
        index=dates[complete],
    )


def backtest_product(
    sales: pd.Series, leads: pd.DataFrame, product, cfg: BacktestConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per method, daily forecasts and actuals)."""
    origins = rolling_origins(sales.index, cfg.window, cfg.refit_every)
    forecasts = [make_forecast(sales, leads, c, product, cfg) for c in origins]
    dates = sales.index[-cfg.window:]
    active = np.searchsorted(origins.to_numpy(), dates.to_numpy(), side="right") - 1

    # A single real history, repeated with different initial stocks so that the
    # result does not depend on where in the cycle the evaluation starts.
    shape = (cfg.window, cfg.phases)
    scenarios = Scenarios(
        demand=np.broadcast_to(sales.to_numpy()[-cfg.window:, None], shape),
        lead_time=np.broadcast_to(realized_lead_times(leads, dates)[:, None], shape),
        start_u=(np.arange(cfg.phases) + 0.5) / cfg.phases,
        warmup=0,
    )
    qty = np.array([f.order_qty for f in forecasts])[active]

    daily = lead_time_demand_actuals(sales, leads, dates)
    used = active[: len(dates)][dates.isin(daily.index)]
    rows = []
    for method in METHODS:
        rop = np.array([f.reorder_point[method] for f in forecasts])[active]
        res = simulate_policy(scenarios, rop, qty)
        row = {
            "product_id": product.product_id, "name": product.name, "method": method,
            "reorder_point": rop.mean(), "order_qty": qty.mean(),
            "cycles": res.n_cycles / cfg.phases,
            "bad_cycles": (1 - res.cycle_service_level) * res.n_cycles / cfg.phases,
            "cycle_service": res.cycle_service_level if res.n_cycles else np.nan,
            "fill_rate": res.fill_rate,
            "stockouts": res.n_stockouts / cfg.phases,
            "lost_units": res.lost_units / cfg.phases,
            "holding_cost": res.avg_on_hand * product.unit_cost * product.holding_rate
            * cfg.window / 365,
            "lost_sale_cost": res.lost_units / cfg.phases * product.unit_cost
            * cfg.lost_sale_factor,
            "unit_cost": product.unit_cost,
            "n_windows": len(daily),
            "n_independent": len(daily) / daily["lead_time"].mean() if len(daily) else 0.0,
        }
        row["total_cost"] = row["holding_cost"] + row["lost_sale_cost"]
        for level in LEVELS:
            bounds = np.array([f.intervals[method, level] for f in forecasts])[used]
            tag = f"{level:.0%}".rstrip("%")
            daily[f"{method}_lo{tag}"], daily[f"{method}_hi{tag}"] = bounds.T
            inside = daily["actual"].between(bounds[:, 0], bounds[:, 1])
            row[f"coverage{tag}"] = inside.mean()
            # Coverage hides which side fails, and only the upper side causes stockouts.
            row[f"above{tag}"] = (daily["actual"] > bounds[:, 1]).mean()
            row[f"width{tag}"] = np.mean(bounds[:, 1] - np.maximum(bounds[:, 0], 0))
        rows.append(row)
    daily.insert(0, "product_id", product.product_id)
    return pd.DataFrame(rows), daily


# --------------------------------------------------------------------------
# Parallel execution
# --------------------------------------------------------------------------

def _run_job(job):
    history, sales, leads, product, cfg = job
    summary, daily = backtest_product(sales, leads, product, cfg)
    summary.insert(0, "history", history)
    return summary, daily


def _jobs(history, sales, leads, products, cfg):
    for row in products[list(_Product.__dataclass_fields__)].itertuples(index=False):
        pid = row.product_id
        yield history, sales[pid], leads[leads["product_id"] == pid], _Product(*row), cfg


@dataclass(frozen=True)
class _Product:
    product_id: str
    name: str
    unit_cost: float
    order_cost: float
    holding_rate: float


def _execute(jobs, workers: int):
    with ProcessPoolExecutor(workers) as pool:
        summaries, dailies = zip(*pool.map(_run_job, jobs))
    return pd.concat(summaries, ignore_index=True), pd.concat(dailies)


def backtest_csv(data_dir: Path, cfg: BacktestConfig, workers: int = 1):
    """Backtest on the project CSV files."""
    data_dir = Path(data_dir)
    leads = pd.read_csv(
        data_dir / "lead_times.csv", dtype={"product_id": str},
        parse_dates=["order_date", "receipt_date"],
    )
    products = pd.read_csv(data_dir / "products.csv", dtype={"product_id": str})
    sales = load_sales_csv(data_dir / "sales_history.csv")
    return _execute(list(_jobs(0, sales, leads, products, cfg)), workers)


def backtest_synthetic(n_histories: int, cfg: BacktestConfig, workers: int = 1, seed: int = 1000):
    """Repeat the backtest on independent histories to measure uncertainty."""
    jobs = []
    for h in range(n_histories):
        sales, leads, products = generate_dataset(seed=seed + h)
        by_product = {
            pid: g.set_index("date")["units_sold"].asfreq("D")
            for pid, g in sales.groupby("product_id")
        }
        jobs += _jobs(h, by_product, leads, products, cfg)
    return _execute(jobs, workers)[0]


def summarize_histories(results: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Means and 95% intervals from a bootstrap of whole histories.

    Histories are resampled, not days, because days within a history are not
    independent. Differences are paired (same history).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid, group in results.groupby("product_id"):
        wide = group.pivot(index="history", columns="method")
        n = len(wide)
        draws = np.vstack([np.arange(n), rng.integers(0, n, (n_boot, n))])  # row 0 = original sample

        def total(column, method):
            return wide[column, method].to_numpy()[draws].sum(axis=1)

        measures = {}
        for m in METHODS:
            measures[f"cycle_service_{m}"] = 1 - total("bad_cycles", m) / total("cycles", m)
            for tag in ("90", "95"):
                measures[f"coverage{tag}_{m}"] = total(f"coverage{tag}", m) / n
                measures[f"above{tag}_{m}"] = total(f"above{tag}", m) / n
        for name, column in (
            ("stockouts_avoided", "stockouts"), ("cost_saving", "total_cost"),
            ("lost_units_avoided", "lost_units"),
        ):
            measures[name] = (total(column, "normal") - total(column, "montecarlo")) / n
        measures["extra_holding"] = (
            total("holding_cost", "montecarlo") - total("holding_cost", "normal")
        ) / n
        row = {"product_id": pid, "name": group["name"].iloc[0], "histories": n}
        for name, values in measures.items():
            row[name] = values[0]
            row[f"{name}_lo"], row[f"{name}_hi"] = np.quantile(values[1:], [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows).set_index("product_id")


def main() -> None:
    """Run the backtest and write the report, charts and CSV files."""
    from src.reporting import write_report  # matplotlib is only needed here

    defaults = BacktestConfig()
    parser = argparse.ArgumentParser(description="Rolling backtest: Monte Carlo vs. z*sigma")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--window", type=int, default=defaults.window)
    parser.add_argument("--service-level", type=float, default=defaults.service_level)
    parser.add_argument("--lost-sale-factor", type=float, default=defaults.lost_sale_factor)
    parser.add_argument("--histories", type=int, default=30, help="synthetic histories (>= 2)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    if args.histories < 2:
        parser.error("--histories must be >= 2")

    cfg = BacktestConfig(
        window=args.window, service_level=args.service_level,
        lost_sale_factor=args.lost_sale_factor,
    )
    summary, daily = backtest_csv(args.data, cfg, args.workers)
    # Lighter: noise here comes from the history, not from the Monte Carlo.
    light = replace(cfg, refit_every=90, n_paths=2000)
    histories = backtest_synthetic(args.histories, light, args.workers)

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "backtest_summary.csv", index=False, encoding="utf-8")
    histories.to_csv(args.out / "backtest_histories.csv", index=False, encoding="utf-8")
    path = write_report(summary, daily, summarize_histories(histories), cfg, light, args.out)
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
