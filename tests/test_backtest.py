"""Backtest: no data leakage and a correct evaluation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig, _Product, backtest_product, lead_time_demand_actuals, make_forecast,
    realized_lead_times, rolling_origins, summarize_histories, training_slice,
)
from src.data_generator import generate_dataset
from src.reporting import break_even, num

CFG = BacktestConfig(window=120, refit_every=60, n_paths=500, phases=20)
PRODUCT = _Product("P002", "Craft beer", 1.6, 35, 0.25)


@pytest.fixture(scope="module")
def history():
    sales, leads, _ = generate_dataset(400, seed=5)
    series = sales[sales["product_id"] == "P002"].set_index("date")["units_sold"].asfreq("D")
    return series, leads[leads["product_id"] == "P002"].reset_index(drop=True)


def tamper_from(sales, leads, cutoff):
    """Radically change everything that was still unknown at ``cutoff``."""
    sales, leads = sales.copy(), leads.copy()
    sales[sales.index >= cutoff] = 9999
    leads.loc[leads["receipt_date"] >= cutoff, "lead_time_days"] = 300
    return sales, leads


# --- data leakage ----------------------------------------------------------------

def test_training_slice_excludes_cutoff_day_and_future(history):
    sales, leads = history
    cutoff = sales.index[300]
    past, _ = training_slice(sales, leads, cutoff)
    assert past.index.max() == cutoff - pd.Timedelta(days=1)
    assert len(past) == 300


def test_orders_in_transit_are_not_known():
    day = pd.Timestamp
    leads = pd.DataFrame({
        "order_date": [day("2024-01-01"), day("2024-01-05"), day("2024-01-08")],
        "receipt_date": [day("2024-01-04"), day("2024-01-10"), day("2024-01-30")],
        "lead_time_days": [3, 5, 22],
    })
    sales = pd.Series(1, index=pd.date_range("2024-01-01", periods=30))
    # By day 10 all three orders had been placed, but only the first had arrived.
    assert training_slice(sales, leads, day("2024-01-10"))[1].tolist() == [3]
    assert training_slice(sales, leads, day("2024-01-11"))[1].tolist() == [3, 5]


def test_forecast_ignores_the_future(history):
    sales, leads = history
    cutoff = sales.index[300]
    original = make_forecast(sales, leads, cutoff, PRODUCT, CFG)
    assert make_forecast(*tamper_from(sales, leads, cutoff), cutoff, PRODUCT, CFG) == original


def test_forecast_does_use_the_past(history):
    """Counter-check: the previous test does not pass just because nothing matters."""
    sales, leads = history
    cutoff = sales.index[300]
    changed = sales.copy()
    changed[changed.index < cutoff] *= 3
    assert (make_forecast(changed, leads, cutoff, PRODUCT, CFG).reorder_point
            != make_forecast(sales, leads, cutoff, PRODUCT, CFG).reorder_point)


def test_full_backtest_bands_ignore_later_data(history):
    """In the full backtest, changing the future only affects later forecasts."""
    sales, leads = history
    second = rolling_origins(sales.index, CFG.window, CFG.refit_every)[1]
    # A sales spike on the cutoff day itself can only affect later cutoffs.
    changed = sales.copy()
    changed[changed.index >= second] += 500
    bands = [c for m in ("montecarlo", "normal") for c in (f"{m}_lo90", f"{m}_hi95")]
    a = backtest_product(sales, leads, PRODUCT, CFG)[1][bands]
    b = backtest_product(changed, leads, PRODUCT, CFG)[1][bands]
    pd.testing.assert_frame_equal(a, b)
    earlier = sales.copy()
    earlier[second - pd.Timedelta(days=1)] += 5000  # one day earlier: known at cutoff 2
    c = backtest_product(earlier, leads, PRODUCT, CFG)[1][bands]
    pd.testing.assert_frame_equal(a[a.index < second], c[c.index < second])
    assert not a[a.index >= second].equals(c[c.index >= second])


# --- cutoffs and actuals -------------------------------------------------------

def test_rolling_origins():
    index = pd.date_range("2024-01-01", periods=100)
    origins = rolling_origins(index, 40, 15)
    assert origins.tolist() == [index[60], index[75], index[90]]
    for window in (0, 100):
        with pytest.raises(ValueError):
            rolling_origins(index, window, 15)


def test_actual_lead_time_demand_by_hand():
    sales = pd.Series(range(10), index=pd.date_range("2024-01-01", periods=10))
    leads = pd.DataFrame({
        "order_date": pd.to_datetime(["2024-01-06", "2024-01-03"]),
        "lead_time_days": [4, 2],
    })
    assert realized_lead_times(leads, sales.index).tolist() == [2, 2, 2] + [4] * 7
    actual = lead_time_demand_actuals(sales, leads, sales.index)["actual"]
    # Order on day 0 (L=2): days 1+2. On day 5 (L=4): days 6..9. Day 6 does not fit.
    assert actual.tolist() == [3, 5, 7, 22, 26, 30]


def test_insufficient_history_rejected(history):
    sales, leads = history
    with pytest.raises(ValueError, match="Not enough history"):
        make_forecast(sales, leads, sales.index[1], PRODUCT, CFG)


# --- results ----------------------------------------------------------------------

def test_summary_is_consistent_and_methods_share_conditions(history):
    summary, daily = backtest_product(*history, PRODUCT, CFG)
    s = summary.set_index("method")
    np.testing.assert_allclose(s["total_cost"], s["holding_cost"] + s["lost_sale_cost"])
    assert s["order_qty"].nunique() == 1 and s["n_windows"].nunique() == 1
    assert s[["fill_rate", "cycle_service", "coverage90", "coverage95"]].stack().between(0, 1).all()
    assert (s["coverage95"] >= s["coverage90"]).all()
    assert (s["above95"] <= 1 - s["coverage95"] + 1e-12).all()
    assert (daily["montecarlo_hi95"] >= daily["montecarlo_hi90"]).all()


def test_lost_sale_factor_only_scales_lost_sales(history):
    a = backtest_product(*history, PRODUCT, CFG)[0]
    b = backtest_product(*history, PRODUCT, replace(CFG, lost_sale_factor=1.0))[0]
    np.testing.assert_allclose(b["lost_sale_cost"], 2 * a["lost_sale_cost"])
    np.testing.assert_allclose(b["holding_cost"], a["holding_cost"])


def test_summarize_histories_uses_paired_differences():
    rows = [
        {"history": h, "product_id": "A", "name": "A", "method": m, "cycles": 10,
         "bad_cycles": bad, "coverage90": 0.9, "coverage95": 0.95, "above90": 0.05, "above95": 0.02, "stockouts": h + bad,
         "total_cost": 100 * h + bad, "lost_units": bad, "holding_cost": 5}
        for h in range(5) for m, bad in (("montecarlo", 1), ("normal", 3))
    ]
    r = summarize_histories(pd.DataFrame(rows), n_boot=200).loc["A"]
    # The large variation between histories cancels out by pairing
    assert r["stockouts_avoided"] == r["stockouts_avoided_lo"] == r["stockouts_avoided_hi"] == 2
    assert r["cycle_service_montecarlo"] == pytest.approx(0.9)
    assert r["cost_saving"] == 2


def test_break_even_and_number_format():
    assert break_even(extra_holding=10, lost_avoided=5, unit_cost=4) == "0.50×"
    assert break_even(10, 0, 4) == "never"
    assert break_even(-1, 5, 4) == "always"
    assert num(1234.56, 1) == "1,234.6"
    assert num(-0.3, 0, sign=True) == "+0"
