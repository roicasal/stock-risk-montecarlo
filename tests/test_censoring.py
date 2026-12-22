"""Detection and correction of demand hidden by stockouts."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.censoring import (
    available_units, detect_censored, fit_censored_counts, kaplan_meier_pool,
)
from src.censoring_experiment import compare_methods, run_experiment, summarize, write_report
from src.data_generator import PRODUCTS, generate_dataset, generate_stockout_dataset
from src.distributions import survival, tail_mean
from src.simulation import fit_demand

WEEKDAYS = np.arange(1400) % 7


def truncate(demand, seed=0, factor=1.1, share=0.5):
    """Sales when, on a share of the days, stock is close to mean demand."""
    rng = np.random.default_rng(seed)
    limit = np.full(len(demand), np.inf)
    short = rng.random(len(demand)) < share
    limit[short] = rng.poisson(factor * demand.mean(), short.sum())
    return np.minimum(demand, limit).astype(int), limit


def negbin(mean, r, seed=0, size=1400):
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.gamma(r, mean / r, size))


# --- distributions -----------------------------------------------------------------

@pytest.mark.parametrize("r", [np.inf, 0.4, 3.0])
def test_tail_formulas_match_scipy(r):
    mu, k = 6.0, np.arange(30)
    reference = stats.poisson(mu) if np.isinf(r) else stats.nbinom(r, r / (r + mu))
    np.testing.assert_allclose(survival(k, mu, r), reference.sf(k - 1), rtol=1e-8)
    values = np.arange(5000)
    pmf = reference.pmf(values)
    expected = [(values[c:] * pmf[c:]).sum() / pmf[c:].sum() for c in k]
    np.testing.assert_allclose(tail_mean(k, mu, r), expected, rtol=1e-6)


def test_tail_mean_is_finite_in_the_far_tail():
    assert tail_mean(5000, 1.0, np.inf) >= 5000 and tail_mean(3, 0.0, 2.0) == 3


# --- detection ---------------------------------------------------------------------

def test_detection_rules():
    sales = pd.DataFrame({
        "units_sold": [5, 5, 0, 7, 7, 2],
        "closing_stock": [3, 0, 0, np.nan, np.nan, np.nan],
        "available_stock": [np.nan, np.nan, np.nan, 7, 9, np.nan],
        "stockout_flag": pd.array([False, pd.NA, pd.NA, pd.NA, pd.NA, True], dtype="boolean"),
    })
    flags = detect_censored(sales)
    assert flags.tolist() == [False, True, True, True, False, True]
    assert not detect_censored(sales[["units_sold"]]).any()  # nothing known, nothing flagged
    limit = available_units(sales["units_sold"], sales["closing_stock"], flags)
    assert limit.tolist() == [8, 5, 0, 7, np.inf, 2]


def test_detection_finds_every_hidden_day():
    store = generate_stockout_dataset(400, seed=5)
    flags = detect_censored(store.sales)
    hidden = store.true_demand["demand"] > store.sales["units_sold"]
    assert hidden.any() and flags[hidden].all()
    seen = store.sales.loc[~flags, "units_sold"]
    np.testing.assert_array_equal(seen, store.true_demand.loc[~flags, "demand"])


# --- generator ---------------------------------------------------------------------

def test_stockout_store_is_consistent():
    store = generate_stockout_dataset(500, seed=2)
    pd.testing.assert_series_equal(
        store.true_demand["demand"], generate_dataset(500, seed=2)[0]["units_sold"],
        check_names=False,
    )
    assert (store.sales["closing_stock"] >= 0).all()
    assert store.orders["order_id"].is_unique
    for spec in PRODUCTS:  # units in = units out
        sales = store.sales[store.sales["product_id"] == spec.product_id].set_index("date")
        orders = store.orders[store.orders["product_id"] == spec.product_id]
        received = orders.groupby("receipt_date")["quantity"].sum()
        opening = sales["closing_stock"] + sales["units_sold"]
        moved = opening.shift(-1) - sales["closing_stock"]
        moved.iloc[-1] = store.products.set_index("product_id")["current_stock"][
            spec.product_id] - sales["closing_stock"].iloc[-1]
        np.testing.assert_array_equal(moved, received.reindex(sales.index, fill_value=0))


# --- correction ----------------------------------------------------------------------

def test_no_stockouts_changes_nothing():
    x = negbin(12, 3)
    plain, checked = fit_demand(x), fit_demand(x, available=np.full(len(x), 1e6))
    assert plain.kind == checked.kind and plain.r == checked.r
    np.testing.assert_array_equal(plain.mu, checked.mu)
    assert plain.warnings == checked.warnings


@pytest.mark.parametrize("poisson, r", [(True, np.inf), (False, 2.5)])
def test_censored_mle_is_the_maximum_likelihood(poisson, r):
    """EM must reach the optimum of the likelihood written directly with scipy."""
    demand = np.random.default_rng(1).poisson(8, 1400) if poisson else negbin(8, r)
    x, limit = truncate(demand)
    hidden = x >= limit
    fit = fit_censored_counts(x, hidden, WEEKDAYS, seasonal=False, poisson=poisson)

    def log_likelihood(mu, r):
        d = stats.poisson(mu) if np.isinf(r) else stats.nbinom(r, r / (r + mu))
        return d.logpmf(x[~hidden]).sum() + np.log(d.sf(x[hidden] - 1)).sum()

    best = log_likelihood(fit.mu[0], fit.r)
    assert best == pytest.approx(fit.log_likelihood, rel=1e-9)
    for scale in (0.99, 1.01):
        assert log_likelihood(fit.mu[0] * scale, fit.r) < best
        if not poisson:
            assert log_likelihood(fit.mu[0], fit.r * scale**3) < best + 1e-6


@pytest.mark.parametrize("name", ["poisson", "negbin", "seasonal"])
def test_bias_is_reduced(name):
    if name == "poisson":
        demand = np.random.default_rng(3).poisson(10, 1400)
    elif name == "negbin":
        demand = negbin(10, 2, seed=3)
    else:
        profile = np.array([0.5, 0.5, 0.7, 0.9, 1.6, 1.9, 0.9])
        demand = negbin(10 * profile[WEEKDAYS], 5, seed=3)
    x, limit = truncate(demand)
    error = {
        m: fit_demand(x, WEEKDAYS, available=limit, censoring=m).mean / demand.mean() - 1
        for m in ("ignore", "exclude", "mle")
    }
    assert error["ignore"] < -0.05 and error["exclude"] < -0.05
    assert abs(error["mle"]) < 0.03
    model = fit_demand(x, WEEKDAYS, available=limit)
    assert model.kind == ("poisson" if name == "poisson" else "negbin")
    assert model.seasonal == (name == "seasonal")
    assert any("hidden by stockouts" in w for w in model.warnings)


def test_flags_alone_are_enough():
    demand = negbin(10, 2, seed=4)
    x, limit = truncate(demand)
    flags_only = np.where(x >= limit, x, np.nan)  # NaN: stock unknown
    model = fit_demand(x, available=flags_only)
    assert model.kind == "negbin" and model.mean == pytest.approx(demand.mean(), rel=0.04)


def test_lumpy_demand_uses_kaplan_meier():
    rng = np.random.default_rng(6)
    demand = np.where(rng.random(1400) < 0.3, rng.choice([1, 6, 12], 1400), 0)
    x, limit = truncate(demand, factor=2.5)
    model = fit_demand(x, available=limit)
    naive = fit_demand(x, available=limit, censoring="ignore")
    assert model.kind == "empirical"
    assert abs(model.mean - demand.mean()) < 0.5 * abs(naive.mean - demand.mean())
    draws = model.sample(np.zeros(20_000, dtype=int), np.random.default_rng(0))
    assert draws.mean() == pytest.approx(model.mean, rel=0.05)


def test_kaplan_meier_by_hand():
    # 1, 2+, 3, 4 (2+ is censored): P(1) = 1/4 and the rest is split between 3 and 4.
    pool = kaplan_meier_pool(np.array([1, 2, 3, 4]), np.array([0, 1, 0, 0], bool), 2.0, 5.0, 800)
    values, counts = np.unique(pool, return_counts=True)
    assert values.tolist() == [1, 3, 4] and counts.tolist() == [200, 300, 300]
    tail = kaplan_meier_pool(np.array([1, 2, 5]), np.array([0, 0, 1], bool), 2.0, 5.0, 900)
    assert (tail >= 5).mean() == pytest.approx(1 / 3, abs=0.01)


def test_days_opened_without_stock_say_nothing():
    x = np.random.default_rng(7).poisson(6, 700)
    limit = np.full(700, 50.0)
    closed = np.arange(700) % 3 == 0
    sold, limit = np.where(closed, 0, x), np.where(closed, 0, limit)
    model = fit_demand(sold, available=limit)
    assert model.mean == pytest.approx(x[~closed].mean(), rel=1e-6)
    assert model.diagnostics["observed_mean"] < 0.8 * model.mean


def test_extreme_cases():
    always_out = fit_demand([3, 4, 5], available=[3, 4, 5])
    assert always_out.mean == 4 and any("Every day" in w for w in always_out.warnings)
    empty = fit_demand([0, 0, 0], available=[0, 0, 0])
    assert empty.mean == 0
    no_sales = fit_demand([0] * 30, available=[5] * 20 + [0] * 10)
    assert no_sales.mean == 0 and any("no sales" in w.lower() for w in no_sales.warnings)
    with pytest.raises(ValueError, match="length"):
        fit_demand([1, 2, 3], available=[5])
    with pytest.raises(ValueError, match="censoring"):
        fit_demand([1, 2, 3], censoring="guess")


# --- experiment --------------------------------------------------------------------

def test_experiment_recovers_demand_and_service():
    rows = [r for seed in range(3) for r in compare_methods(seed, 2, n_paths=1000)]
    table = summarize(pd.DataFrame(rows), n_boot=200).set_index("method")
    assert table.loc["ignore", "demand_bias"] < -0.05
    assert abs(table.loc["mle", "demand_bias"]) < 0.4 * abs(table.loc["ignore", "demand_bias"])
    assert table.loc["ignore", "reorder_point"] < table.loc["mle", "reorder_point"]
    assert table.loc["ignore", "service"] < table.loc["mle", "service"]


def test_experiment_report(tmp_path):
    options = {"n_days": 120, "reorder_factor": 0.5, "service_level": 0.95}
    summary = summarize(run_experiment(2, n_paths=100, **options), n_boot=50)
    text = write_report(summary, options, tmp_path).read_text("utf-8")
    assert "Craft beer" in text and (tmp_path / "plots" / "censoring_bias.png").stat().st_size
