"""Monte Carlo convergence, inventory dynamics and metrics."""

import numpy as np
import pytest
from scipy import stats

from src.data_generator import generate_dataset
from src.simulation import (
    DemandModel, analyze_catalog, analyze_product, economic_order_qty, fit_demand,
    fit_lead_time, make_scenarios, simulate_lead_time_demand, simulate_policy,
)


def poisson(mu):
    return DemandModel("poisson", np.full(7, float(mu)))


def constant(value):
    return DemandModel("empirical", np.full(7, float(value)), pools=[np.array([value])] * 7)


# --- convergence to theoretical results --------------------------------------

def test_converges_to_exact_poisson_distribution():
    """With fixed L, lead time demand is exactly Poisson(mu * L)."""
    ltd = simulate_lead_time_demand(poisson(3), fit_lead_time([5]), 10_000, seed=1)
    exact = stats.poisson(15)
    assert ltd.mean() == pytest.approx(15, abs=4 * np.sqrt(15 / 10_000))
    for stock in (12, 15, 20, 23):
        p = exact.sf(stock)
        se = np.sqrt(p * (1 - p) / 10_000)
        assert (ltd > stock).mean() == pytest.approx(p, abs=4 * se)


def test_random_lead_time_moments():
    """E = E[L]mu ; Var = E[L]Var(D) + mu^2 Var(L)."""
    lt = fit_lead_time([2, 4, 10])
    ltd = simulate_lead_time_demand(poisson(6), lt, 200_000, seed=2)
    assert ltd.mean() == pytest.approx(lt.mean * 6, rel=0.01)
    assert ltd.var() == pytest.approx(lt.mean * 6 + 36 * lt.std**2, rel=0.02)


def test_monte_carlo_error_shrinks_as_sqrt_n():
    lt = fit_lead_time([3, 5, 7])

    def spread(n):
        return np.std([
            (simulate_lead_time_demand(poisson(4), lt, n, seed) > 25).mean()
            for seed in range(200)
        ])
    # 16 times more paths -> 4 times less error
    assert spread(500) / spread(8000) == pytest.approx(4, rel=0.25)


def test_ten_thousand_paths_are_stable_across_seeds():
    lt = fit_lead_time([3, 5, 7])
    q = [np.quantile(simulate_lead_time_demand(poisson(20), lt, seed=s), 0.95) for s in range(20)]
    assert np.std(q) / np.mean(q) < 0.01


# --- inventory dynamics --------------------------------------------------------

def test_deterministic_policy_is_exact():
    """5 units/day and L = 3: s = 15 is just enough; s = 10 fails in every cycle."""
    sc = make_scenarios(constant(5), fit_lead_time([3]), horizon=100, n_paths=50)
    sc.start_u[:] = 0.999  # initial stock s + Q: a multiple of 5
    exact = simulate_policy(sc, 15, 20)
    assert exact.cycle_service_level == 1 and exact.fill_rate == 1
    # Cycle: 20 after receipt, down to 0 in 4 days -> mean 10
    assert exact.avg_on_hand == pytest.approx(10)
    assert simulate_policy(sc, 10, 20).cycle_service_level == 0


def test_overlapping_orders_supported():
    """Q far below lead time demand forces several orders in transit."""
    sc = make_scenarios(constant(5), fit_lead_time([10]), horizon=100, n_paths=50)
    sc.start_u[:] = 0.999
    res = simulate_policy(sc, 50, 5)
    assert res.fill_rate == 1
    assert res.n_cycles == 100 * 50


def test_service_and_stock_increase_with_reorder_point():
    sc = make_scenarios(poisson(8), fit_lead_time([3, 5, 9]), n_paths=2000)
    res = [simulate_policy(sc, s, 80) for s in (10, 30, 50, 70)]
    for attr in ("cycle_service_level", "fill_rate", "avg_on_hand"):
        values = [getattr(r, attr) for r in res]
        assert values == sorted(values)
    assert res[0].horizon_stockout_prob >= res[-1].horizon_stockout_prob


# --- metrics --------------------------------------------------------------------

@pytest.mark.parametrize("target", [0.90, 0.95, 0.99])
def test_recommended_policy_meets_target_out_of_sample(target):
    demand, lt = poisson(10), fit_lead_time([3, 4, 5, 8])
    m = analyze_product(demand, lt, unit_cost=5, service_level=target, seed=1)
    assert m.cycle_service_level >= target
    fresh = make_scenarios(demand, lt, seed=999)
    assert simulate_policy(fresh, m.reorder_point, m.order_qty).cycle_service_level == (
        pytest.approx(target, abs=0.01)
    )
    # Minimal: one unit less already misses the target on the same scenarios
    same = make_scenarios(demand, lt, seed=2)
    assert simulate_policy(same, m.reorder_point - 1, m.order_qty).cycle_service_level < target


def test_metrics_are_consistent():
    m = analyze_product(poisson(10), fit_lead_time([4, 6]), unit_cost=7, current_stock=40)
    assert m.safety_stock == pytest.approx(m.reorder_point - 50)
    assert m.capital_tied_up == pytest.approx(m.avg_inventory_units * 7)
    assert m.stockout_prob_cycle == pytest.approx(1 - m.cycle_service_level)
    assert m.order_now
    assert 0.5 < m.stockout_prob_current <= 1


def test_uncertain_lead_time_needs_more_safety_stock():
    fixed = analyze_product(poisson(10), fit_lead_time([6]), unit_cost=5)
    varying = analyze_product(poisson(10), fit_lead_time([2, 4, 6, 12]), unit_cost=5)
    assert varying.safety_stock > fixed.safety_stock


def test_eoq():
    assert economic_order_qty(1000, 50, 4) == 158
    assert economic_order_qty(0, 50, 4) == 1


# --- edge cases -----------------------------------------------------------------

def test_zero_demand():
    m = analyze_product(
        fit_demand(np.zeros(365, dtype=int)), fit_lead_time([5]), unit_cost=10, current_stock=3
    )
    assert (m.reorder_point, m.order_qty, m.stockout_prob_current) == (0, 0, 0)
    assert m.cycle_service_level == 1 and not m.order_now
    assert m.capital_tied_up == 30


def test_very_low_demand():
    history = np.zeros(730, dtype=int)
    history[[100, 350, 600]] = 1
    m = analyze_product(fit_demand(history), fit_lead_time([20, 30]), unit_cost=300)
    numbers = [v for v in vars(m).values() if isinstance(v, (int, float))]
    assert np.all(np.isfinite(numbers))
    assert 0 <= m.reorder_point <= 2
    assert m.cycle_service_level >= 0.95


@pytest.mark.parametrize("kwargs", [
    {"unit_cost": 0}, {"unit_cost": 5, "service_level": 1.0},
    {"unit_cost": 5, "current_stock": -1}, {"unit_cost": 5, "order_qty": 0},
])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        analyze_product(poisson(5), fit_lead_time([3]), n_paths=100, **kwargs)


def test_full_catalog_from_csv(tmp_path):
    names = ("sales_history.csv", "lead_times.csv", "products.csv")
    for name, df in zip(names, generate_dataset(365, seed=3)):
        df.to_csv(tmp_path / name, index=False)
    table = analyze_catalog(tmp_path, n_paths=1000)
    assert len(table) == 5
    assert (table["cycle_service_level"] >= 0.95).all()
    assert (table["capital_tied_up"] > 0).all()
