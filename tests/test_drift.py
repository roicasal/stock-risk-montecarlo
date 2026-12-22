"""Drift detection: quiet when nothing changes, clear when something does."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.drift import (
    RECENT_DAYS, demand_percentiles, detect_drift, population_stability_index,
)
from src.drift_experiment import SCENARIOS, run_history, summarize, write_report
from src.simulation import DemandModel

DAYS = pd.date_range("2024-01-01", periods=500)
WEEK = np.array([20, 20, 20, 25, 40, 60, 5.0])


def history(change=1.0, seed=0, week=WEEK):
    """Poisson demand with a weekly profile, multiplied by ``change`` in the recent window."""
    mean = week[DAYS.dayofweek] * np.where(np.arange(500) >= 500 - RECENT_DAYS, change, 1)
    return pd.Series(np.random.default_rng(seed).poisson(mean), index=DAYS)


def signal(report, name):
    return next(s for s in report.signals if s.name == name)


@pytest.mark.parametrize("model", [
    DemandModel("poisson", WEEK), DemandModel("negbin", WEEK, r=2.0),
    DemandModel("poisson", np.full(7, 0.05)),
], ids=["poisson", "negbin", "slow"])
@pytest.mark.parametrize("limited", [False, True])
def test_percentiles_are_uniform_without_drift(model, limited):
    days = pd.date_range("2000-01-01", periods=6000)
    rng = np.random.default_rng(1)
    demand = pd.Series(model.sample(days.dayofweek.to_numpy(), rng), index=days)
    # Independent of demand, and it hides a good part of it.
    stock = pd.Series(rng.integers(1, 60, len(days)) if limited else np.inf, index=days)
    sold = np.minimum(demand, stock).astype(int)
    percentiles = demand_percentiles(model, sold, stock)
    assert stats.kstest(percentiles, "uniform").pvalue > 0.01
    assert (percentiles > 0.975).mean() == pytest.approx(0.025, abs=0.007)


def test_stable_product_is_ok():
    report = detect_drift("A", history(), lead_times=[3, 4, 5] * 8, pending_ages=[2])
    assert report.status == "ok"
    assert report.explanation == "No significant change since the model was fitted."
    assert len(report.signals) == 5 and all(s.status == "ok" for s in report.signals)
    assert abs(report.demand_change) < 0.1
    assert (report.recent_days, report.reference_days) == (56, 444)


@pytest.mark.parametrize("change, word", [(1.5, "higher"), (0.6, "lower")])
def test_change_in_demand_asks_to_retrain(change, word):
    report = detect_drift("A", history(change))
    assert report.status == "retrain_needed"
    assert word in report.explanation and "Fit the model again" in report.explanation
    assert report.recent_since in report.explanation
    assert report.demand_change == pytest.approx(change - 1, abs=0.1)
    assert report.psi > 0.25


def test_small_change_never_asks_to_retrain():
    report = detect_drift("A", history(1.06, week=WEEK * 100))  # certain, but irrelevant
    level = signal(report, "demand_level")
    assert level.p_value < 1e-6 and level.status == "warning"


def test_more_variable_demand_with_the_same_mean():
    sales = history(week=np.full(7, 30.0))
    noisy = np.random.default_rng(3).negative_binomial(2, 2 / 32, RECENT_DAYS)
    sales.iloc[-RECENT_DAYS:] = np.rint(noisy * 30 / noisy.mean()).astype(int)
    report = detect_drift("A", sales)
    assert signal(report, "demand_shape").status == "retrain_needed"
    assert signal(report, "demand_peaks").status == "retrain_needed"
    assert "risk of a stockout is underestimated" in report.explanation


def test_stockouts_are_not_a_fall_in_demand():
    demand = history()
    stock = pd.Series(np.inf, index=DAYS)
    stock.iloc[-RECENT_DAYS::2] = 12  # every other recent day runs out early
    sold = np.minimum(demand, stock).astype(int)
    assert detect_drift("A", sold, available=stock).status == "ok"
    assert detect_drift("A", sold).status == "retrain_needed"  # what would happen otherwise


def test_days_without_stock_are_not_counted():
    stock = pd.Series(np.inf, index=DAYS)
    stock.iloc[-10:] = 0
    sold = np.minimum(history(), stock).astype(int)
    assert detect_drift("A", sold, available=stock).recent_days == RECENT_DAYS - 10


def test_slower_supplier():
    report = detect_drift("A", history(), lead_times=[3, 4, 5] * 10 + [8, 9, 7, 8, 9, 8, 7, 9])
    assert signal(report, "lead_time_level").status == "retrain_needed"
    assert "supplier is slower" in report.explanation


def test_constant_lead_times_are_stable():
    report = detect_drift("A", history(), lead_times=[4] * 30)
    assert signal(report, "lead_time_level").p_value == 1


def test_overdue_order_is_a_warning():
    report = detect_drift("A", history(), lead_times=[3, 4, 5] * 5, pending_ages=[1, 12])
    assert report.status == "warning" and "in transit for 12 days" in report.explanation


def test_short_history_is_reported_not_ignored():
    report = detect_drift("A", history().iloc[-100:])
    assert report.status == "warning" and "could not be checked" in report.explanation
    assert report.signals == []


def test_product_without_sales():
    sales = pd.Series(0, index=DAYS)
    assert detect_drift("A", sales).status == "ok"
    sales.iloc[-20:] = 3
    assert detect_drift("A", sales).status == "retrain_needed"


def test_reproducible_and_serializable():
    a, b = (detect_drift("A", history(1.2), lead_times=[2, 3] * 12) for _ in range(2))
    assert a == b
    assert type(a).model_validate_json(a.model_dump_json()) == a


def test_windows_are_validated():
    with pytest.raises(ValueError):
        detect_drift("A", history(), recent_days=3)


def test_psi():
    even = (np.arange(1000) + 0.5) / 1000
    assert population_stability_index(even) == pytest.approx(0)
    assert population_stability_index(even / 5) > 1


def test_experiment(tmp_path):
    summary = summarize(pd.DataFrame(run_history(0)))
    assert len(summary) == 5 * len(SCENARIOS)
    assert summary.loc[("up", "Whole milk 1L"), "retrain"] == 1
    write_report(summary, 1, tmp_path / "r.md")
    assert "| Demand +40% | 100% (100%)" in (tmp_path / "r.md").read_text()
