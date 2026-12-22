"""How often the drift checks are wrong, and how large a change they can see.

Synthetic histories of two years where the last 8 weeks (or the last 8 orders) are changed on
purpose. The two scenarios without changes give the rate of false alarms.

Usage: ``python -m src.drift_experiment [--histories 60] [--workers 4]``
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.censoring import available_units, detect_censored
from src.data_generator import PRODUCTS, generate_lead_times, generate_stockout_dataset
from src.drift import RECENT_DAYS, RECENT_ORDERS, detect_drift
from src.simulation import fit_demand

N_ORDERS = 40
SCENARIOS = {
    "none": "No change",
    "stockouts": "No change, with stockouts",
    "up": "Demand +40%",
    "down": "Demand -40%",
    "lead": "Lead time +60%",
}


def run_history(seed: int) -> list[dict]:
    """Every scenario of every product, on one history."""
    data = generate_stockout_dataset(seed=seed)
    rng = np.random.default_rng([seed, 1])
    rows = []
    for spec in PRODUCTS:
        sales = data.sales[data.sales["product_id"] == spec.product_id].set_index("date")
        truth = data.true_demand[data.true_demand["product_id"] == spec.product_id]
        truth = truth.set_index("date")["demand"]
        available = pd.Series(available_units(
            sales["units_sold"], sales["closing_stock"], detect_censored(sales)
        ), index=sales.index)
        lead = generate_lead_times(spec, N_ORDERS, rng)
        slow = lead.copy()
        slow[-RECENT_ORDERS:] = np.rint(1.6 * slow[-RECENT_ORDERS:])
        extra = rng.binomial(truth, 0.4)  # 40% of the units, added or taken away
        recent = np.arange(len(truth)) >= len(truth) - RECENT_DAYS
        model = fit_demand(truth[~recent])  # the same reference in every scenario
        for scenario in SCENARIOS:
            sign = {"up": 1, "down": -1}.get(scenario, 0)
            hidden = scenario == "stockouts"
            report = detect_drift(
                spec.product_id, sales["units_sold"] if hidden else truth + sign * extra * recent,
                available=available if hidden else None,
                lead_times=slow if scenario == "lead" else lead,
                fit=fit_demand if hidden else lambda *_args, **_options: model,
            )
            rows.append({"scenario": scenario, "name": spec.name, "status": report.status})
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Share of histories with a warning or worse, and with a request to retrain."""
    status = results["status"]
    flags = results.assign(alert=status != "ok", retrain=status == "retrain_needed")
    return flags.groupby(["scenario", "name"], sort=False)[["alert", "retrain"]].mean()


def write_report(summary: pd.DataFrame, histories: int, path: Path) -> None:
    """Markdown table: one row per scenario, one column per product."""
    names = [spec.name for spec in PRODUCTS]
    lines = [
        "# Drift detection: false alarms and power", "",
        f"{histories} synthetic histories per product. Each cell shows the share of histories "
        "with any alert and, in brackets, with `retrain_needed`. In the first two rows nothing "
        "changed, so every alert is false.", "",
        "| Scenario | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names),
    ]
    for scenario, label in SCENARIOS.items():
        cells = (summary.loc[(scenario, name)] for name in names)
        lines.append(f"| {label} | " + " | ".join(
            f"{c.alert:.0%} ({c.retrain:.0%})" for c in cells) + " |")
    lines += [
        "", f"Recent window: {RECENT_DAYS} days and {RECENT_ORDERS} orders. Changes apply to the "
        "whole window; right after a change, fewer days have it and it is harder to see.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--histories", type=int, default=60)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(run_history, range(args.histories)) for row in part]
    summary = summarize(pd.DataFrame(rows))
    write_report(summary, args.histories, args.output / "drift_report.md")
    print((args.output / "drift_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
