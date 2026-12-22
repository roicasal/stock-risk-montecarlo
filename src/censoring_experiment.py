"""How much stockouts hide demand, and how much of it each method recovers.

A synthetic store that reorders too late records truncated sales. Since its true demand is
known, the model fitted to it is the reference, and the three ways of treating censored days
are compared on the same history, lead times and lot size:

* ``ignore``   sales are read as demand (the usual practice)
* ``exclude``  censored days are dropped
* ``mle``      censored maximum likelihood (the default of the engine)

Usage: ``python -m src.censoring_experiment [--histories 30] [--workers 4]``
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
from src.formatting import num, pct
from src.simulation import (
    LeadTimeModel, economic_order_qty, fit_demand, make_scenarios, optimize_reorder_point,
    simulate_lead_time_demand, simulate_policy,
)

METHODS = ("ignore", "exclude", "mle")
LABELS = {"ignore": "Not corrected", "exclude": "Days excluded", "mle": "Censored MLE"}
COLORS = {"ignore": "#f47230", "exclude": "#6a4ce2", "mle": "#257de0"}


def compare_methods(
    seed: int, product_index: int, *, n_days: int = 730, reorder_factor: float = 0.5,
    service_level: float = 0.95, n_paths: int = 2000,
) -> list[dict]:
    """One history of one product: a row for the reference and one per method."""
    spec = PRODUCTS[product_index]
    data = generate_stockout_dataset(n_days, seed, reorder_factor=reorder_factor)
    sales = data.sales[data.sales["product_id"] == spec.product_id].set_index("date")
    truth = data.true_demand[data.true_demand["product_id"] == spec.product_id]
    truth = truth.set_index("date")["demand"]
    censored = detect_censored(sales)
    available = available_units(sales["units_sold"], sales["closing_stock"], censored)

    # A large sample of the true lead times: only demand is being compared.
    lead = LeadTimeModel(generate_lead_times(spec, 2000, np.random.default_rng(seed)))
    reference = fit_demand(truth)
    lot = economic_order_qty(
        reference.mean * 365, spec.order_cost, spec.holding_rate * spec.unit_cost
    ) if reference.mean else 1
    world = make_scenarios(reference, lead, n_paths=n_paths, seed=seed + 1)

    rows = []
    for method in ("reference", *METHODS):
        model = reference if method == "reference" else fit_demand(
            sales["units_sold"], available=available, censoring=method
        )
        point = 0
        if model.mean:
            start = np.quantile(
                simulate_lead_time_demand(model, lead, n_paths, seed), service_level
            )
            scenarios = make_scenarios(model, lead, n_paths=n_paths, seed=seed + 1)
            point, _ = optimize_reorder_point(scenarios, lot, service_level, int(start))
        rows.append({
            "history": seed, "product_id": spec.product_id, "name": spec.name, "method": method,
            "model": model.kind, "censored_share": float(censored.mean()),
            "demand": model.mean, "reorder_point": point,
            # What the store gets when customers behave as they really do.
            "service": simulate_policy(world, point, lot).cycle_service_level,
        })
    return rows


def _job(args: tuple) -> list[dict]:
    seed, product, options = args
    return compare_methods(seed, product, **options)


def run_experiment(n_histories: int = 30, workers: int = 1, seed: int = 2000, **options):
    """All products on ``n_histories`` independent histories."""
    jobs = [(seed + h, p, options) for h in range(n_histories) for p in range(len(PRODUCTS))]
    if workers == 1:
        parts = map(_job, jobs)
        return pd.DataFrame([row for part in parts for row in part])
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame([row for part in pool.map(_job, jobs) for row in part])


def summarize(results: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Bias against the reference with 95% intervals from a bootstrap of histories."""
    rng = np.random.default_rng(seed)
    rows = []
    for (pid, name), group in results.groupby(["product_id", "name"]):
        wide = group.pivot(index="history", columns="method")
        n = len(wide)
        draws = np.vstack([np.arange(n), rng.integers(0, n, (n_boot, n))])  # row 0: the sample
        for method in METHODS:
            row = {"product_id": pid, "name": name, "method": method, "histories": n,
                   "censored_share": group["censored_share"].mean()}

            def mean(column: str, which: str) -> np.ndarray:
                return wide[column, which].to_numpy()[draws].mean(axis=1)

            measures = {
                "demand_bias": mean("demand", method) / mean("demand", "reference") - 1,
                "reorder_point_bias":
                    mean("reorder_point", method) / mean("reorder_point", "reference") - 1,
                "service": mean("service", method),
            }
            for key, values in measures.items():
                row[key] = values[0]
                row[f"{key}_lo"], row[f"{key}_hi"] = np.quantile(values[1:], [0.025, 0.975])
            for column in ("demand", "reorder_point"):
                row[column] = wide[column, method].mean()
                row[f"{column}_reference"] = wide[column, "reference"].mean()
            row["service_reference"] = wide["service", "reference"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def plot_experiment(summary: pd.DataFrame, target: float, path: Path) -> None:
    """Demand bias and achieved service by product and method."""
    from src.reporting import INK, MUTED, STYLE, _heading, plt

    names = list(summary["name"].unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
        panels = (("demand_bias", 0.0, "Error in mean daily demand"),
                  ("service", target, "Cycles without a stockout"))
        for ax, (column, goal, label) in zip(axes, panels):
            for method, offset in zip(METHODS, (0.24, 0.0, -0.24)):
                part = summary[summary["method"] == method].set_index("name").loc[names]
                y = np.arange(len(names))[::-1] + offset
                ax.hlines(y, 100 * part[f"{column}_lo"], 100 * part[f"{column}_hi"],
                          color=COLORS[method], lw=2, alpha=0.55)
                ax.scatter(100 * part[column], y, s=60, color=COLORS[method], edgecolor="white",
                           lw=1.5, zorder=3, label=LABELS[method])
            ax.axvline(100 * goal, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
            ax.annotate("True demand" if goal == 0 else f"Target {goal:.0%}", (100 * goal, 1),
                        xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=MUTED, fontsize=9)
            ax.set_xlabel(label)
            ax.set_yticks(np.arange(len(names))[::-1], names)
            ax.tick_params(axis="y", labelcolor=INK)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        _heading(fig, "Demand hidden by stockouts, and what each method recovers",
                 f"Mean of {summary['histories'].iloc[0]} synthetic two-year histories; "
                 "bars are 95% confidence intervals")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncols=3,
                   bbox_to_anchor=(0.99, 0.0))
        fig.subplots_adjust(left=0.16, right=0.97, top=0.79, bottom=0.18, wspace=0.08)
        fig.savefig(path)
        plt.close(fig)


def write_report(summary: pd.DataFrame, options: dict, out_dir: Path) -> Path:
    """Write the chart, the CSV and the Markdown report; return the report path."""
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    plot_experiment(summary, options["service_level"], out_dir / "plots" / "censoring_bias.png")
    summary.to_csv(out_dir / "censoring_summary.csv", index=False)

    def interval(row, key: str) -> str:
        low, high = (num(100 * row[f"{key}_{side}"], 1) for side in ("lo", "hi"))
        return f"{num(100 * row[key], 1)} [{low}, {high}]"

    def table(key: str) -> str:
        lines = [
            "| Product | " + " | ".join(LABELS[m] for m in METHODS) + " |",
            "| --- |" + " ---: |" * len(METHODS),
        ]
        for name, group in summary.groupby("name", sort=False):
            group = group.set_index("method")
            lines.append(
                f"| {name} | " + " | ".join(interval(group.loc[m], key) for m in METHODS) + " |"
            )
        return "\n".join(lines)

    levels = ["| Product | Censored days | Mean demand: true / not corrected / MLE "
              "| Reorder point: true / not corrected / MLE |", "| --- | ---: | ---: | ---: |"]
    for name, group in summary.groupby("name", sort=False):
        g = group.set_index("method")
        cells = [
            " / ".join(num(v, d) for v in (
                g.loc["mle", f"{c}_reference"], g.loc["ignore", c], g.loc["mle", c]))
            for c, d in (("demand", 2), ("reorder_point", 1))
        ]
        levels.append(
            f"| {name} | {pct(g['censored_share'].iloc[0])} | {cells[0]} | {cells[1]} |"
        )
    levels = "\n".join(levels)
    path = out_dir / "censoring_report.md"
    path.write_text(f"""# Demand hidden by stockouts

{summary['histories'].iloc[0]} independent histories of {options['n_days']} days from a store that reorders too late
(at {num(options['reorder_factor'], 1)} times the mean lead time demand). True demand is known because the data is synthetic.
Generated with `python -m src.censoring_experiment`.

![Bias by method](plots/censoring_bias.png)

{levels}

Values are averages over histories. Censored days are those that closed without stock.

## Error in mean daily demand (%)

{table("demand_bias")}

## Error in the reorder point (%)

{table("reorder_point_bias")}

## Service level achieved when customers follow the true demand (%, target {pct(options['service_level'], 0)})

{table("service")}

Brackets show 95% intervals from a bootstrap of histories.

## Method

- **Not corrected:** sales are read as demand, including days with an empty shelf.
- **Days excluded:** censored days are dropped. It removes the zeros of an empty shelf, but also
  the days on which high demand emptied it, so some downward bias remains.
- **Censored MLE:** a censored day contributes P(D >= units sold) to the likelihood of a Poisson
  or Negative Binomial, maximized with an EM algorithm. If neither fits, the Kaplan-Meier
  estimator is used, with a Negative Binomial tail beyond the largest known demand.
- The reference is the same engine fitted to the true demand of the same history, so sampling
  noise is shared. All methods use the true lead times and the same lot size.

## Limitations

- It assumes that a customer who finds no stock leaves without buying a substitute. If they buy
  another product, the sales of that product are inflated, and this is not corrected.
- Stock records are taken as exact. An error in `closing_stock` hides or invents stockouts.
- Demand has no trend in this data. If stockouts cluster in a growing period, the correction
  works on an average that is itself out of date.
""", encoding="utf-8")
    return path


def main() -> None:
    """Run the experiment and write its report, chart and CSV."""
    parser = argparse.ArgumentParser(description="Bias caused by stockouts, by method")
    parser.add_argument("--histories", type=int, default=30)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--reorder-factor", type=float, default=0.5,
                        help="lower values cause more stockouts")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    options = {"n_days": args.days, "reorder_factor": args.reorder_factor, "service_level": 0.95}
    summary = summarize(run_experiment(args.histories, args.workers, **options))
    print(summary[[
        "name", "method", "censored_share", "demand_bias", "reorder_point_bias", "service",
        "service_reference",
    ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(write_report(summary, options, args.out))


if __name__ == "__main__":
    main()
