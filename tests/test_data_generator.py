import numpy as np
import pandas as pd
import pytest

from src.data_generator import PRODUCTS, generate_dataset


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_days=730, seed=1)


def series(dataset, pid):
    sales = dataset[0]
    return sales[sales["product_id"] == pid].set_index("date")["units_sold"]


def test_shape_and_validity(dataset):
    sales, leads, products = dataset
    assert len(products) == 5
    assert len(sales) == 5 * 730
    assert not sales.duplicated(["date", "product_id"]).any()
    assert (sales["units_sold"] >= 0).all()
    assert pd.api.types.is_integer_dtype(sales["units_sold"])
    assert set(leads["product_id"]) == set(products["product_id"])


def test_reproducible():
    for a, b in zip(generate_dataset(100, seed=7), generate_dataset(100, seed=7)):
        pd.testing.assert_frame_equal(a, b)
    assert not generate_dataset(100, seed=7)[0].equals(generate_dataset(100, seed=8)[0])


def test_weekly_seasonality(dataset):
    beer = series(dataset, "P002")
    by_day = beer.groupby(beer.index.dayofweek).mean()
    assert by_day[5] > 2 * by_day[0]  # Saturday >> Monday


def test_closed_sundays_and_intermittency(dataset):
    toner = series(dataset, "P003")
    assert (toner[toner.index.dayofweek == 6] == 0).all()
    assert (series(dataset, "P004") == 0).mean() > 0.7
    assert (series(dataset, "P005") == 0).mean() > 0.9


def test_lead_times_vary_and_match_dates(dataset):
    leads = dataset[1]
    elapsed = (leads["receipt_date"] - leads["order_date"]).dt.days
    np.testing.assert_array_equal(elapsed, leads["lead_time_days"])
    grouped = leads.groupby("product_id")["lead_time_days"]
    assert (grouped.nunique() > 1).all()
    for spec in PRODUCTS:
        assert grouped.min()[spec.product_id] >= spec.lt_min
