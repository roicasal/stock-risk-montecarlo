"""Markdown report and charts for the backtest. Presentation only: no policies here."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.formatting import money, num, pct

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"montecarlo": "#257de0", "normal": "#f47230"}
COST_COLORS = {"holding_cost": "#00b894", "lost_sale_cost": "#6a4ce2"}
LABELS = {"montecarlo": "Monte Carlo", "normal": "Baseline z·σ"}

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 160,
    "legend.frameon": False,
}


def _ci(row, name: str, fmt) -> str:
    return f"{fmt(row[name])} [{fmt(row[name + '_lo'])}, {fmt(row[name + '_hi'])}]"


def _heading(fig, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.985, title, fontsize=15, fontweight="semibold", va="top")
    fig.text(0.012, 0.985 - 0.36 / fig.get_figheight(), subtitle, color=MUTED, va="top")


def _method_handles():
    return [
        Line2D([], [], marker="o", ls="", ms=8, color=COLORS[m], label=LABELS[m]) for m in COLORS
    ]


def _dot_panel(ax, table, prefix: str, target: float, show_names: bool) -> None:
    y = np.arange(len(table))[::-1]
    for method, offset in (("montecarlo", 0.14), ("normal", -0.14)):
        col = f"{prefix}_{method}"
        x = 100 * table[col]
        ax.hlines(y + offset, 100 * table[f"{col}_lo"], 100 * table[f"{col}_hi"],
                  color=COLORS[method], lw=2, alpha=0.55)
        ax.scatter(x, y + offset, s=70, color=COLORS[method], edgecolor="white", lw=1.5, zorder=3)
    ax.axvline(100 * target, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"Target {target:.0%}", (100 * target, 1),
                xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="center", color=MUTED, fontsize=9)
    ax.set_yticks(y, table["name"] if show_names else [""] * len(y))
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


def plot_service(robust: pd.DataFrame, target: float, path: Path) -> None:
    """Achieved service level by product and method."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _dot_panel(ax, robust, "cycle_service", target, True)
    ax.set_xlabel("Replenishment cycles without a stockout")
    _heading(fig, "Achieved service level vs. target",
             f"Mean of {robust['histories'].iloc[0]} synthetic one-year histories; "
             "bars are 95% confidence intervals")
    fig.legend(handles=_method_handles(), loc="lower right", ncols=2, bbox_to_anchor=(0.99, 0.0))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.79, bottom=0.18)
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(robust: pd.DataFrame, path: Path) -> None:
    """Actual coverage of the 90% and 95% intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, level in zip(axes, (0.90, 0.95)):
        _dot_panel(ax, robust, f"coverage{level * 100:.0f}", level, level == 0.90)
        ax.set_xlabel(f"Actual coverage of the {level * 100:.0f}% interval")
    _heading(fig, "Calibration: how often the predicted interval is right",
             "Share of lead times whose actual demand fell inside the interval. "
             "Left of target = overconfident")
    fig.legend(handles=_method_handles(), loc="lower right", ncols=2, bbox_to_anchor=(0.99, 0.0))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.79, bottom=0.18, wspace=0.12)
    fig.savefig(path)
    plt.close(fig)


def plot_costs(summary: pd.DataFrame, cfg, path: Path) -> None:
    """Holding and lost-sale cost by product and method."""
    names = summary["name"].unique()
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 6.6))
    for ax, name in zip(axes, names):
        rows = summary[summary["name"] == name].set_index("method")
        limit = rows["total_cost"].max()
        for y, method in ((1, "montecarlo"), (0, "normal")):
            r = rows.loc[method]
            ax.barh(y, r["holding_cost"], height=0.62, color=COST_COLORS["holding_cost"],
                    edgecolor="white", lw=1.2)
            ax.barh(y, r["lost_sale_cost"], left=r["holding_cost"], height=0.62,
                    color=COST_COLORS["lost_sale_cost"], edgecolor="white", lw=1.2)
            ax.annotate(money(r["total_cost"]), (r["total_cost"], y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9.5)
        ax.set_xlim(0, limit * 1.12)
        ax.set_ylim(-0.55, 1.55)
        ax.set_yticks([1, 0], [LABELS["montecarlo"], LABELS["normal"]])
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(name, loc="left", fontsize=10.5, fontweight="semibold", pad=3)
    _heading(fig, "Simulated cost: holding and lost sales",
             f"History in data/, {cfg.window} days. Each product has its own scale")
    fig.legend(
        handles=[Patch(color=COST_COLORS["holding_cost"], label="Holding"),
                 Patch(color=COST_COLORS["lost_sale_cost"],
                       label=f"Lost sales ({num(cfg.lost_sale_factor, 1)} × unit cost)")],
        loc="lower right", ncols=2, bbox_to_anchor=(0.99, 0.0),
    )
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.07, hspace=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_fan(daily: pd.DataFrame, names: dict[str, str], path: Path) -> None:
    """Predicted intervals and actual lead time demand over time."""
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 11), sharex=True)
    for ax, (pid, name) in zip(axes, names.items()):
        d = daily[daily["product_id"] == pid]
        ax.fill_between(d.index, d["montecarlo_lo95"], d["montecarlo_hi95"], step="post",
                        color=COLORS["montecarlo"], alpha=0.15, lw=0)
        ax.fill_between(d.index, d["montecarlo_lo90"], d["montecarlo_hi90"], step="post",
                        color=COLORS["montecarlo"], alpha=0.22, lw=0)
        for bound in ("lo95", "hi95"):
            ax.step(d.index, d[f"normal_{bound}"].clip(lower=0), where="post",
                    color=COLORS["normal"], lw=1.6)
        ax.scatter(d.index, d["actual"], s=9, color=INK, lw=0, zorder=3)
        ax.set_ylim(bottom=min(0, -0.03 * d["actual"].max()))
        ax.set_title(name, loc="left", fontsize=10.5, fontweight="semibold", pad=4)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    axes[-1].xaxis.set_major_formatter(lambda v, _: f"{matplotlib.dates.num2date(v):%b %Y}")
    axes[-1].set_xlabel("Order date")
    _heading(fig, "Lead time demand: forecast vs. actual",
             "Units. Each dot is the actual demand until an order placed that day arrives; "
             "the bands only use earlier data")
    fig.legend(
        handles=[
            Patch(color=COLORS["montecarlo"], alpha=0.37, label="Monte Carlo 90%"),
            Patch(color=COLORS["montecarlo"], alpha=0.15, label="Monte Carlo 95%"),
            Line2D([], [], color=COLORS["normal"], lw=1.6, label="z·σ 95% limits"),
            Line2D([], [], marker="o", ls="", ms=4, color=INK, label="Actual demand"),
        ],
        loc="lower center", ncols=4, bbox_to_anchor=(0.5, 0.0),
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.905, bottom=0.085, hspace=0.32)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

def _table(headers: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(headers) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [headers, align, *rows])


def _names(items) -> str:
    items = [str(i) for i in items]
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def break_even(extra_holding: float, lost_avoided: float, unit_cost: float) -> str:
    """Lost-sale cost factor above which Monte Carlo becomes cheaper."""
    if lost_avoided <= 1e-9:
        return "never" if extra_holding > 0 else "always"
    return "always" if extra_holding <= 0 else f"{num(extra_holding / lost_avoided / unit_cost, 2)}×"


def _conclusions(robust: pd.DataFrame, target: float) -> list[str]:
    def where(mask):
        return _names(robust.loc[mask, "name"])

    out = [
        "- **Stockouts:** Monte Carlo avoids stockouts by a statistically clear margin for: "
        f"{where(robust['stockouts_avoided_lo'] > 0)}.",
        f"- **{pct(target, 0)} target:** the confidence interval of the service level lies entirely "
        f"below target with Monte Carlo for: {where(robust['cycle_service_montecarlo_hi'] < target)}; "
        f"with the baseline for: {where(robust['cycle_service_normal_hi'] < target)}.",
        "- **Cost:** Monte Carlo is clearly cheaper for: "
        f"{where(robust['cost_saving_lo'] > 0)}; clearly more expensive for: "
        f"{where(robust['cost_saving_hi'] < 0)}. Elsewhere the difference is within noise.",
    ]
    for tag in ("90", "95"):
        level = int(tag) / 100
        errors = {
            m: (robust[f"coverage{tag}_{m}"] - level).abs().mean() for m in COLORS
        }
        out.append(
            f"- **{tag}% calibration:** mean absolute error of {num(100 * errors['montecarlo'], 1)} "
            f"points with Monte Carlo and {num(100 * errors['normal'], 1)} with the baseline."
        )
    above = {m: num(100 * robust[f"above95_{m}"].mean(), 1) for m in COLORS}
    out.append(
        "- **The tail that causes stockouts:** actual demand exceeds the upper 95% limit "
        f"{above['montecarlo']}% of the time with Monte Carlo and {above['normal']}% with the baseline "
        "(nominal: 2.5%)."
    )
    return out


def write_report(summary, daily, robust, cfg, light, out_dir: Path) -> Path:
    """Write the charts and the Markdown report; return the report path."""
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    names = dict(summary[["product_id", "name"]].drop_duplicates().itertuples(index=False))
    with plt.rc_context(STYLE):
        plot_service(robust, cfg.service_level, plots / "service_level.png")
        plot_costs(summary, cfg, plots / "total_cost.png")
        plot_fan(daily, names, plots / "lead_time_demand_fan.png")
        plot_calibration(robust, plots / "calibration.png")

    pairs = [
        (name, *(summary[(summary["product_id"] == pid) & (summary["method"] == m)].iloc[0]
                 for m in ("montecarlo", "normal")))
        for pid, name in names.items()
    ]
    both = "MC / z·σ"
    service = _table(
        ["Product", "Cycles", f"Reorder point ({both})", f"Cycles without stockout ({both})",
         f"Fill rate ({both})", f"Stockouts ({both})", "Stockouts avoided"],
        [[n, num(a.cycles, 1), f"{num(a.reorder_point)} / {num(b.reorder_point)}",
          f"{pct(a.cycle_service)} / {pct(b.cycle_service)}",
          f"{pct(a.fill_rate, 2)} / {pct(b.fill_rate, 2)}",
          f"{num(a.stockouts, 2)} / {num(b.stockouts, 2)}",
          num(b.stockouts - a.stockouts, 2, sign=True)] for n, a, b in pairs],
    )
    cost_rows = [
        [n, f"{num(a.holding_cost)} / {num(b.holding_cost)}",
         f"{num(a.lost_sale_cost)} / {num(b.lost_sale_cost)}",
         f"{num(a.total_cost)} / {num(b.total_cost)}",
         num(b.total_cost - a.total_cost, sign=True),
         break_even(a.holding_cost - b.holding_cost, b.lost_units - a.lost_units, a.unit_cost)]
        for n, a, b in pairs
    ]
    costs = _table(
        ["Product", f"Holding € ({both})", f"Lost sales € ({both})",
         f"Total € ({both})", "Saving with MC €", "Break-even factor"], cost_rows)
    calibration = _table(
        ["Product", "Independent windows (approx.)", f"90% coverage ({both})",
         f"95% coverage ({both})", f"Above the 95% limit ({both})", f"Mean 95% width, units ({both})"],
        [[n, num(a.n_independent), f"{pct(a.coverage90)} / {pct(b.coverage90)}",
          f"{pct(a.coverage95)} / {pct(b.coverage95)}",
          f"{pct(a.above95)} / {pct(b.above95)}",
          f"{num(a.width95, 1)} / {num(b.width95, 1)}"] for n, a, b in pairs],
    )
    def p1(v):
        return num(100 * v, 1)

    unit_costs = summary.drop_duplicates("product_id").set_index("product_id")["unit_cost"]
    robust_service = _table(
        ["Product", "MC service %", "z·σ service %", "Stockouts avoided/year",
         "Saving with MC €/year", "Break-even factor"],
        [[r["name"], _ci(r, "cycle_service_montecarlo", p1), _ci(r, "cycle_service_normal", p1),
          _ci(r, "stockouts_avoided", lambda v: num(v, 2)), _ci(r, "cost_saving", num),
          break_even(r["extra_holding"], r["lost_units_avoided"], unit_costs[pid])]
         for pid, r in robust.iterrows()],
    )
    robust_calibration = _table(
        ["Product", "90% MC", "90% z·σ", "95% MC", "95% z·σ",
         "Above 95% limit, MC", "Above 95% limit, z·σ"],
        [[r["name"], *(_ci(r, f"{t}_{m}", p1) for t in ("coverage90", "coverage95", "above95")
                       for m in ("montecarlo", "normal"))] for _, r in robust.iterrows()],
    )

    n_hist = int(robust["histories"].iloc[0])
    conclusions = "\n".join(_conclusions(robust, cfg.service_level))
    text = f"""# Backtest: Monte Carlo vs. the z·σ baseline

Window: {cfg.window} days from {daily.index.min():%d %b %Y}. Target: {pct(cfg.service_level, 0)} of cycles without a
stockout. Generated with `python -m src.backtest`; the data is synthetic.

## Conclusions

Based on {n_hist} independent histories (section 4), not on the single history in `data/`.

{conclusions}

![Achieved service level](plots/service_level.png)

## How it is evaluated

- **Rolling.** Both methods are refitted every {cfg.refit_every} days and each policy is applied until the next cutoff.
- **No data leakage.** Only sales before the cutoff are used, and only lead times of orders
  already *received* before the cutoff. The lot size Q also comes from past data only.
- **Fair comparison.** Both methods share Q, demand, lead times and costs. Only the reorder
  point differs.
- **Why {cfg.window} days.** Slow movers complete very few cycles in 180 days.
- **Actual lead time.** A simulated order gets the lead time of the next historical order.
- **Initial stock.** The history is replayed with {cfg.phases} initial levels and averaged, which is
  why stockouts have decimals. These are not {cfg.phases} independent samples.

### Cost assumptions

| Item | Assumption |
|---|---|
| Holding | mean stock × unit cost × annual holding rate (`products.csv`) |
| Lost sales | unmet units × unit cost × **{num(cfg.lost_sale_factor, 2)}** (lost margin) |
| Ordering | excluded: Q is the same for both methods and the number of orders is almost identical |
| Not included | customer churn, penalties, machine downtime, expiry |

The **break-even factor** is the cost of each lost unit, as a multiple of unit cost, above
which Monte Carlo becomes cheaper. If a stockout costs you more than that, it pays off.

## 1. Service and stockouts (history in `data/`)

{service}

## 2. Total cost (history in `data/`)

{costs}

![Total cost](plots/total_cost.png)

## 3. Interval calibration (history in `data/`)

Share of days on which actual lead time demand fell inside the interval. Windows of
neighbouring days overlap, so the effective sample is much smaller than {cfg.window}. The "above"
column (nominal: 2.5%) only counts the misses that can cause stockouts: a normal interval
can offset them with a lower limit that is too low and still appear well covered.

{calibration}

![Fan chart](plots/lead_time_demand_fan.png)

## 4. Robustness: {n_hist} independent histories

A single history contains too few stockouts to tell skill from luck. Here the full backtest
is repeated on {n_hist} histories from the same generator (refitting every {light.refit_every} days with
{num(light.n_paths)} paths). Brackets show 95% intervals from a bootstrap of histories.

{robust_service}

Actual interval coverage (%):

{robust_calibration}

![Calibration](plots/calibration.png)

## Limitations

- The histories come from a stable generator with no trend, promotions or yearly seasonality.
  Both methods may do worse on real data.
- The baseline is the usual formula, which ignores that stock is already somewhat below the
  reorder point when the order is placed. Monte Carlo accounts for it, and part of its service
  advantage comes from there, not from the shape of the distribution.
- Lead times of orders still in transit are left out of training, which slightly
  underrepresents long delays in both methods.
"""
    path = out_dir / "backtest_report.md"
    path.write_text(text, encoding="utf-8")
    return path
