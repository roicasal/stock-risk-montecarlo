"""Has a product changed since its model was fitted?

The history is split in two: the last weeks and everything before. The model fitted to the old
part says which percentile each recent day falls on. While nothing changes, those percentiles
are uniform between 0 and 1, whatever the distribution, the weekday or the stock of each day.
Comparing raw sales instead (a plain KS test or PSI) would confuse weekday patterns and stockouts
with drift. Three checks on demand:

* ``demand_level``  mean of the percentiles, as normal scores: demand went up or down
* ``demand_shape``  Kolmogorov-Smirnov against the uniform: same level, different variability
* ``demand_peaks``  share of days above the upper limit of the 95% band (nominal: 2.5%)

and two on supplier lead times (the last orders against the earlier ones):

* ``lead_time_level``  Mann-Whitney test
* ``lead_time_overdue``  an order in transit is later than any order received so far

A day that ended without stock only says that demand was at least what was sold, so its
percentile is drawn between that point and 1, which stays uniform if nothing changed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats

from src.distributions import survival, tail_mean
from src.simulation import DemandModel, fit_demand

Status = Literal["ok", "warning", "retrain_needed"]

RECENT_DAYS = 56  # 8 weeks: enough to see a change, short enough to see it soon
RECENT_ORDERS = 8
MIN_REFERENCE_DAYS = 90
MIN_REFERENCE_ORDERS = 10
WARNING_P, RETRAIN_P = 0.005, 0.0005  # five checks per product: false alarms add up
MIN_CHANGE = 0.10  # a smaller change in the mean is real at most, but does not matter
PSI_BINS = 5
UPPER_TAIL = 0.025


class DriftSignal(BaseModel):
    """Result of one check."""

    name: str
    status: Status
    p_value: float | None = None  # probability of a gap this large if nothing had changed
    reference: float | None = None
    recent: float | None = None
    explanation: str


class DriftReport(BaseModel):
    """Verdict for one product."""

    product_id: str
    status: Status
    explanation: str
    recent_days: int  # days with data in the recent window
    reference_days: int
    recent_since: str | None = None  # first day of the recent window
    demand_change: float | None = None  # 0.2 = recent demand is 20% higher
    psi: float | None = None  # population stability index of the percentiles, for reference
    signals: list[DriftSignal] = []


# --------------------------------------------------------------------------
# Demand
# --------------------------------------------------------------------------

def _prob_at_least(model: DemandModel, weekdays: np.ndarray, k: np.ndarray) -> np.ndarray:
    """P(D >= k) under the model, one value per day."""
    if model.kind == "empirical":
        pools = [np.sort(pool) for pool in model.pools]
        return np.array([
            1 - np.searchsorted(pools[d], v, side="left") / len(pools[d])
            for d, v in zip(weekdays, k)
        ])
    return np.where(k <= 0, 1.0, survival(np.maximum(k, 0), model.mu[weekdays], model.r))


def demand_percentiles(
    model: DemandModel, sales: pd.Series, available: pd.Series | None = None, seed: int = 0
) -> np.ndarray:
    """Percentile of each day under the model, uniform if the model still holds.

    Demand is discrete, so the percentile is drawn at random within the step of its value.
    """
    x = sales.to_numpy(dtype=np.int64)
    limit = np.full(len(x), np.inf) if available is None else available.to_numpy(dtype=float)
    weekdays = sales.index.dayofweek.to_numpy()
    low = 1 - _prob_at_least(model, weekdays, x)
    high = np.where(x >= limit, 1.0, 1 - _prob_at_least(model, weekdays, x + 1))
    return low + np.random.default_rng(seed).random(len(x)) * np.maximum(high - low, 0)


def _expected_demand(model: DemandModel, sales: pd.Series, available: pd.Series) -> np.ndarray:
    """Recent demand, with the days cut by a stockout completed by the model."""
    x = sales.to_numpy(dtype=np.int64)
    weekdays = sales.index.dayofweek.to_numpy()
    hidden = x >= available.to_numpy(dtype=float)
    filled = x.astype(float)
    if hidden.any():
        filled[hidden] = tail_mean(x[hidden], model.mu[weekdays[hidden]], model.r)
    return filled


def population_stability_index(percentiles: np.ndarray, bins: int = PSI_BINS) -> float:
    """PSI against the uniform. Under 0.1 is usually read as stable and over 0.25 as a change.

    With few days it is noisy (about bins/days on average with no change at all), so it is
    reported but does not decide.
    """
    share = np.histogram(percentiles, bins, (0, 1))[0] / len(percentiles)
    share = np.maximum(share, 0.5 / len(percentiles))  # an empty bin would give infinity
    return float(((share - 1 / bins) * np.log(share * bins)).sum())


def _status(p_value: float, matters: bool = True) -> Status:
    if p_value >= WARNING_P:
        return "ok"
    return "retrain_needed" if p_value < RETRAIN_P and matters else "warning"


def _demand_signals(
    percentiles: np.ndarray, recent_mean: float, reference_mean: float
) -> list[DriftSignal]:
    n = len(percentiles)
    change = recent_mean / reference_mean - 1 if reference_mean > 0 else np.inf
    scores = stats.norm.ppf(np.clip(percentiles, 1e-9, 1 - 1e-9))
    level = float(2 * stats.norm.sf(abs(scores.mean()) * np.sqrt(n)))
    status = _status(level, abs(change) >= MIN_CHANGE)
    moved = "higher" if scores.mean() > 0 else "lower"
    signals = [DriftSignal(
        name="demand_level", status=status, p_value=level, reference=reference_mean,
        recent=recent_mean,
        explanation="Demand level is stable" if status == "ok" else
        f"Demand is {moved} than the model expects: {recent_mean:.2f} units a day against "
        f"{reference_mean:.2f} ({change:+.0%})",
    )]

    shape = float(stats.kstest(percentiles, "uniform").pvalue)
    status = _status(shape)
    signals.append(DriftSignal(
        name="demand_shape", status=status, p_value=shape,
        explanation="The distribution of demand is stable" if status == "ok" else
        "Demand no longer follows the distribution of the model",
    ))

    above = int((percentiles > 1 - UPPER_TAIL).sum())
    peaks = float(stats.binomtest(above, n, UPPER_TAIL, alternative="greater").pvalue)
    status = _status(peaks)
    signals.append(DriftSignal(
        name="demand_peaks", status=status, p_value=peaks, reference=UPPER_TAIL,
        recent=above / n,
        explanation="Peaks are as frequent as expected" if status == "ok" else
        f"Demand exceeded the upper 95% limit on {above / n:.1%} of the days, against "
        f"{UPPER_TAIL:.1%} expected: the risk of a stockout is underestimated",
    ))
    return signals


# --------------------------------------------------------------------------
# Lead time
# --------------------------------------------------------------------------

def _lead_time_signals(
    lead_times: Sequence[int], pending_ages: Sequence[int], recent_orders: int
) -> list[DriftSignal]:
    """``lead_times``: received orders, oldest first."""
    lead = np.asarray(lead_times, dtype=float)
    signals = []
    if len(lead) >= MIN_REFERENCE_ORDERS + recent_orders:
        old, new = lead[:-recent_orders], lead[-recent_orders:]
        p_value = 1.0
        if np.ptp(lead) > 0:
            p_value = float(stats.mannwhitneyu(old, new, method="asymptotic").pvalue)
        change = new.mean() / old.mean() - 1
        status = _status(p_value, abs(change) >= MIN_CHANGE)
        signals.append(DriftSignal(
            name="lead_time_level", status=status, p_value=p_value,
            reference=float(old.mean()), recent=float(new.mean()),
            explanation="Lead times are stable" if status == "ok" else
            f"The supplier is {'slower' if change > 0 else 'faster'}: the last "
            f"{recent_orders} orders took {new.mean():.1f} days on average, against "
            f"{old.mean():.1f} before",
        ))
    if len(lead) >= MIN_REFERENCE_ORDERS and len(pending_ages):
        oldest, longest = max(pending_ages), lead.max()
        late = oldest > longest
        signals.append(DriftSignal(
            name="lead_time_overdue", status="warning" if late else "ok",
            reference=float(longest), recent=float(oldest),
            explanation=f"An order has been in transit for {oldest} days, longer than any "
            f"received so far ({longest:.0f})" if late else "No order in transit is overdue",
        ))
    return signals


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def detect_drift(
    product_id: str, sales: pd.Series, *, available: pd.Series | None = None,
    lead_times: Sequence[int] = (), pending_ages: Sequence[int] = (),
    recent_days: int = RECENT_DAYS, recent_orders: int = RECENT_ORDERS, fit=fit_demand,
) -> DriftReport:
    """Compare the last ``recent_days`` days and ``recent_orders`` orders with the earlier ones.

    ``sales`` has a DatetimeIndex and only the days that are known; ``available`` holds the
    units that could have been sold. ``lead_times`` are those of received orders, oldest first.
    ``fit`` can be replaced by a cached version of ``fit_demand``.
    """
    if recent_days < 14 or recent_orders < 5:
        raise ValueError("recent_days >= 14 and recent_orders >= 5 are required")
    if available is None:
        available = pd.Series(np.inf, index=sales.index)
    start = sales.index[-1] - pd.Timedelta(days=recent_days - 1)
    old = sales.index < start
    # A day that opened without stock says nothing about demand.
    new = ~old & (available.to_numpy(dtype=float) > 0)
    report = DriftReport(
        product_id=product_id, status="ok", explanation="", recent_days=int(new.sum()),
        reference_days=int(old.sum()), recent_since=f"{start:%Y-%m-%d}",
    )
    signals = _lead_time_signals(lead_times, pending_ages, recent_orders)
    unchecked = []
    if old.sum() >= MIN_REFERENCE_DAYS and new.sum() >= recent_days / 2:
        model = fit(sales[old], available=available[old])
        percentiles = demand_percentiles(model, sales[new], available[new])
        if model.mean > 0:
            recent = float(_expected_demand(model, sales[new], available[new]).mean())
            report.demand_change = recent / model.mean - 1
            report.psi = population_stability_index(percentiles)
            signals = _demand_signals(percentiles, recent, model.mean) + signals
        elif sales[new].any():
            signals.insert(0, DriftSignal(
                name="demand_level", status="retrain_needed", reference=0.0,
                recent=float(sales[new].mean()),
                explanation="The product had no sales before and now it does",
            ))
    else:
        unchecked.append(
            f"Demand could not be checked: at least {MIN_REFERENCE_DAYS} days with data before "
            f"the last {recent_days}, and half of these, are needed"
        )
    report.signals = signals

    levels = ("ok", "warning", "retrain_needed")
    worst = max((levels.index(s.status) for s in signals), default=0)
    found = [s.explanation for s in signals if s.status != "ok"]
    if unchecked:
        worst = max(worst, 1)  # nobody is watching this product: worth knowing
    report.status = levels[worst]
    text = ". ".join(found + unchecked) or "No significant change since the model was fitted"
    if report.status == "retrain_needed":
        text += f". Fit the model again with data since the change (from about {start:%Y-%m-%d})"
    report.explanation = text + "."
    return report
