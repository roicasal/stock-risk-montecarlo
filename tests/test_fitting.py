"""Distribution selection, CSV loading and input validation."""

import numpy as np
import pandas as pd
import pytest

from src.simulation import fit_demand, fit_lead_time, load_sales_csv


def weekday(n):
    return np.arange(n) % 7


def test_selects_poisson():
    x = np.random.default_rng(0).poisson(6, 700)
    model = fit_demand(x)
    assert model.kind == "poisson"
    assert model.mean == pytest.approx(x.mean())
    assert model.std == pytest.approx(np.sqrt(6), rel=0.1)


def test_selects_negbin_and_recovers_parameters():
    # numpy: p = r / (r + mu), with mu = 8 and r = 2
    x = np.random.default_rng(1).negative_binomial(2, 0.2, 2000)
    model = fit_demand(x)
    assert model.kind == "negbin"
    assert model.mean == pytest.approx(8, rel=0.1)
    assert model.r == pytest.approx(2, rel=0.15)


def test_falls_back_to_empirical_when_no_parametric_fits():
    rng = np.random.default_rng(2)
    x = np.where(rng.random(700) < 0.3, 12, 0)  # boxes of 12: neither Poisson nor NB
    model = fit_demand(x)
    assert model.kind == "empirical"
    draws = model.sample(weekday(7000), np.random.default_rng(0))
    assert set(np.unique(draws)) == {0, 12}


def test_detects_weekly_seasonality():
    wd = weekday(700)
    mu = np.array([2, 2, 2, 4, 9, 12, 0.0])  # closed on Sundays
    x = np.random.default_rng(3).poisson(mu[wd])
    model = fit_demand(x, wd)
    assert model.seasonal
    assert model.kind == "poisson"  # without the weekly profile it would look overdispersed
    draws = model.sample(weekday(70_000), np.random.default_rng(0)).reshape(-1, 7)
    np.testing.assert_allclose(draws.mean(axis=0), model.mu, atol=0.12)
    assert draws[:, 6].max() == 0


def test_flat_demand_is_not_seasonal():
    assert not fit_demand(np.random.default_rng(4).poisson(5, 700)).seasonal


@pytest.mark.parametrize("kind_data", ["poisson", "negbin", "empirical"])
def test_model_std_matches_samples(kind_data):
    rng = np.random.default_rng(5)
    x = {
        "poisson": lambda: rng.poisson(4, 700),
        "negbin": lambda: rng.negative_binomial(2, 0.25, 700),
        "empirical": lambda: np.where(rng.random(700) < 0.3, 12, 0),
    }[kind_data]()
    model = fit_demand(x)
    assert model.kind == kind_data
    draws = model.sample(weekday(200_000), rng)
    assert draws.mean() == pytest.approx(model.mean, rel=0.03)
    assert draws.std() == pytest.approx(model.std, rel=0.03)


# --- edge cases -------------------------------------------------------------

def test_all_zeros():
    model = fit_demand(np.zeros(365, dtype=int))
    assert model.mean == 0 and model.warnings
    assert model.sample(weekday(100), np.random.default_rng(0)).sum() == 0


@pytest.mark.parametrize("x", [[1], [0, 0, 1], [0] * 364 + [1], [3] * 100, [0] * 99 + [500]])
def test_degenerate_histories_give_finite_model(x):
    model = fit_demand(x)
    draws = model.sample(weekday(1000), np.random.default_rng(0))
    assert np.isfinite(model.mean) and np.isfinite(model.std)
    assert model.mean == pytest.approx(np.mean(x))
    assert (draws >= 0).all()


def test_sparse_history_warns():
    x = np.zeros(365, dtype=int)
    x[[10, 200]] = 1
    assert any("days with sales" in w for w in fit_demand(x).warnings)


def test_autocorrelated_demand_warns():
    rng = np.random.default_rng(6)
    level = np.repeat(rng.gamma(2, 5, 25), 28)  # level that changes every 4 weeks
    assert any("autocorrelated" in w for w in fit_demand(rng.poisson(level)).warnings)


@pytest.mark.parametrize("bad", [[], [1, -1], [1.5, 2], [1, np.nan]])
def test_invalid_demand_rejected(bad):
    with pytest.raises(ValueError):
        fit_demand(bad)


@pytest.mark.parametrize("bad", [[], [0, 3], [-1], [2.5]])
def test_invalid_lead_time_rejected(bad):
    with pytest.raises(ValueError):
        fit_lead_time(bad)


def test_csv_fills_missing_days_with_zero(tmp_path):
    path = tmp_path / "s.csv"
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-05", "2024-01-03"],
        "product_id": ["001", "001", "001", "B"],
        "units_sold": [2, 3, 1, 7],
    }).to_csv(path, index=False)
    sales = load_sales_csv(path)
    assert sales["001"].tolist() == [5, 0, 0, 0, 1]
    assert sales["B"].tolist() == [0, 0, 7, 0, 0]


def test_csv_errors(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("date,product_id\n2024-01-01,A\n")
    with pytest.raises(ValueError, match="units_sold"):
        load_sales_csv(path)
    path.write_text("date,product_id,units_sold\n2024-01-01,A,\n")
    with pytest.raises(ValueError, match="null"):
        load_sales_csv(path)
