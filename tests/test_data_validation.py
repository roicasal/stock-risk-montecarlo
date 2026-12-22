"""Contracts, parsing and cleaning of dirty CSV files."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_dataset, generate_stockout_dataset, make_messy
from src.data_validation import (
    CleaningConfig, DataQualityReport, DataValidationError, OrderSchema, ProductSchema,
    SalesSchema, clean_orders, clean_products, clean_sales, enforce_contract, normalize_name,
    parse_dates, parse_number, read_raw_csv,
)


def csv(*lines, encoding="utf-8"):
    return "\n".join(lines).encode(encoding)


def sales_csv(rows, header="date,product,sales"):
    return csv(header, *rows)


def codes(result):
    return {issue.code: issue.count for issue in result.report.issues}


def value(result, date, column="units_sold", product="A"):
    data = result.data[result.data["product_id"] == product].set_index("date")
    return data.loc[pd.Timestamp(date), column]


# --- contracts -------------------------------------------------------------------

def valid_sales():
    return clean_sales(sales_csv(["2025-01-01,A,3", "2025-01-02,A,0"])).data


@pytest.mark.parametrize("change", [
    {"units_sold": [-1, 0]}, {"closing_stock": [-2.0, 0.0]}, {"product_id": ["", "A"]},
    {"date": pd.to_datetime(["2025-01-02", "2025-01-02"])},  # repeated key
    {"date": pd.to_datetime(["2025-01-01 10:30", "2025-01-02 00:00"])}, {"extra": [1, 2]},
    {"units_sold": [1.5, 2.0]},
])
def test_sales_contract_rejects(change):
    enforce_contract(valid_sales(), SalesSchema)
    with pytest.raises(DataValidationError, match="SalesSchema"):
        enforce_contract(valid_sales().assign(**change), SalesSchema)


def test_product_and_order_contracts_reject():
    products = clean_products(csv("sku,cost", "A,2")).data
    with pytest.raises(DataValidationError, match="unit_cost"):
        enforce_contract(products.assign(unit_cost=0.0), ProductSchema)
    with pytest.raises(DataValidationError, match="column|holding_rate"):
        enforce_contract(products.drop(columns="holding_rate"), ProductSchema)
    orders = clean_orders(csv("sku,order_date,receipt_date", "A,2025-01-05,2025-01-08")).data
    with pytest.raises(DataValidationError, match="received_after_ordered"):
        enforce_contract(orders.assign(received_date=pd.Timestamp("2025-01-01")), OrderSchema)


# --- reading -----------------------------------------------------------------------

@pytest.mark.parametrize("header", [
    "date,product,sales", "Fecha;Código producto;Unidades vendidas", "DATA\tProduto\tVendas",
    " Sale Date | SKU | Qty sold ",
])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_headers_separators_and_encodings(header, encoding):
    separator = next(s for s in ";\t|," if s in header)
    lines = [header, separator.join(["2025-01-01", "Café", "3"])]
    data = clean_sales(csv(*lines, encoding=encoding)).data
    assert data["product_id"].tolist() == ["Café"] and data["units_sold"].tolist() == [3]


def test_title_lines_and_row_numbers():
    content = csv("Sales report;;", "Store 12;;", "", "Fecha;Producto;Ventas",
                  "01/02/2025;A;5", ";;", "99/02/2025;A;5")
    result = clean_sales(content)
    assert value(result, "2025-02-01") == 5
    assert result.report.issues[0].rows == [7]  # the line number in the file
    assert result.discarded["row"].tolist() == [7]


@pytest.mark.parametrize("content, message", [
    (b"", "empty"), (b"  \n\n", "empty"), (csv("date,product,sales"), "no data rows"),
    (csv("date,sales", "2025-01-01,3"), "Missing columns: product_id"),
    (csv("foo,bar", "1,2"), "Missing columns"), (sales_csv(["x,A,3"]), "No usable rows"),
])
def test_unusable_files_raise(content, message):
    with pytest.raises(DataValidationError, match=message):
        clean_sales(content)


def test_short_and_long_rows_do_not_break_the_reader():
    raw = read_raw_csv(sales_csv(["2025-01-01,A", "2025-01-02,A,3,extra", '"2025-01-03","A","4"']))
    assert raw.shape == (3, 3) and raw.iloc[0, 2] == "" and raw.iloc[2, 2] == "4"


def test_normalize_name():
    assert normalize_name("  Código  Producto (*) ") == "codigo_producto"


# --- cells -------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("2025-03-04", "2025-03-04"), ("2025/3/4", "2025-03-04"), ("20250304", "2025-03-04"),
    ("2025-03-04T10:15:00Z", "2025-03-04"), ("04/03/2025 9:30", "2025-03-04"),
    ("4-3-25", "2025-03-04"), ("04.03.2025", "2025-03-04"), ("45720", "2025-03-04"),
    ("29/02/2024", "2024-02-29"), ("29/02/2025", None), ("yesterday", None), ("", None),
])
def test_date_formats(text, expected):
    parsed = parse_dates(pd.Series([text]))[0].iloc[0]
    assert parsed == pd.Timestamp(expected) if expected else pd.isna(parsed)


def test_month_first_files_are_recognized():
    result = clean_sales(sales_csv(["01/02/2025,A,1", "01/25/2025,A,2"]))
    assert value(result, "2025-01-02") == 1 and "month_first" in codes(result)
    forced = clean_sales(sales_csv(["01/02/2025,A,1"]), CleaningConfig(day_first=False))
    assert forced.report.first_date == "2025-01-02"


@pytest.mark.parametrize("text, expected", [
    ("12", 12), ("12.0", 12), ("12,0", 12), ("1.234,50", 1234.5), ("1,234.50", 1234.5),
    ("1 234", 1234), ("1.234.567", 1234567), ("(3)", -3), ("3-", -3), ("\u22123", -3),
    ("12 uds", 12), ("€ 5", 5), ("0.125", 0.125), ("abc", None), ("", None), (None, None),
    ("1.234", None),  # one or a thousand: not guessed
])
def test_number_formats(text, expected):
    parsed = parse_number(text)
    assert parsed == expected if expected is not None else np.isnan(parsed)
    if text == "1.234":
        assert parse_number(text, thousands=False) == 1.234


# --- cleaning rules ----------------------------------------------------------------

def test_exact_and_conflicting_duplicates():
    rows = [f"2025-01-{d:02d},A,{d}" for d in range(1, 21)]
    result = clean_sales(sales_csv([*rows, "2025-01-05,A,5", "2025-01-06,A,60"]))
    assert codes(result) == {"exact_duplicates": 1, "conflicting_duplicates": 1}
    assert result.report.duplicates_removed == 2
    assert value(result, "2025-01-05") == 5 and value(result, "2025-01-06") == 60
    assert len(result.data) == 20


def test_ticket_level_files_are_added_up():
    rows = ["2025-01-01,A,2", "2025-01-01,A,2", "2025-01-01,A,1", "2025-01-02,A,3",
            "2025-01-02,A,1"]
    assert value(clean_sales(sales_csv(rows)), "2025-01-01") == 5  # two equal customers
    tickets = [f"{row},T{i}" for i, row in enumerate(rows)] + [f"{rows[0]},T0"]
    result = clean_sales(sales_csv(tickets, "date,product,sales,ticket"))
    assert value(result, "2025-01-01") == 5 and result.report.duplicates_removed == 1


def test_returns_are_not_errors_nor_negative_demand():
    result = clean_sales(sales_csv([
        "2025-01-01,A,10", "2025-01-02,A,4", "2025-01-03,A,-3", "2025-01-03,A,5",
        "2025-01-04,A,-500", "2025-01-05,A,2",
    ]))
    assert codes(result)["returns"] == 1 and codes(result)["impossible_return"] == 1
    assert value(result, "2025-01-03") == 5 and value(result, "2025-01-03", "units_returned") == 3
    assert result.report.returns_units == 3 and result.report.rows_discarded == 1


def test_return_without_recent_sales_is_an_error():
    result = clean_sales(
        sales_csv(["2025-01-01,A,5", "2025-04-01,A,-2", "2025-04-02,A,1"])
    )
    assert "impossible_return" in codes(result)


def noisy_product(seed=0, n=120):
    units = np.random.default_rng(seed).poisson(20, n)
    dates = pd.date_range("2025-01-01", periods=n)
    return pd.DataFrame({"date": dates, "product_id": "A", "units_sold": units})


@pytest.mark.parametrize("method", ["mad", "iqr"])
def test_outlier_policies(method):
    df = noisy_product()
    df.loc[60, "units_sold"] = 2000
    day = df.loc[60, "date"]

    def run(action):
        return clean_sales(df, CleaningConfig(outlier_method=method, outlier_action=action))

    dropped = run("drop")
    assert dropped.report.outliers == 1 and "2000" in dropped.report.issues[0].message
    assert day not in set(dropped.data["date"])  # unknown, not 0
    assert 20 < value(run("cap"), day) < 200
    assert value(run("flag"), day) == 2000
    assert clean_sales(df, CleaningConfig(outlier_method="none")).report.outliers == 0


def test_genuine_peaks_are_rarely_outliers():
    for seed in range(5):
        assert clean_sales(generate_dataset(730, seed)[0]).report.outliers <= 1


def test_missing_days_mean_zero_only_in_sales_only_exports():
    only_sales = clean_sales(sales_csv(["2025-01-01,A,3", "2025-01-04,A,2", "2025-01-02,B,1"]))
    assert value(only_sales, "2025-01-02") == 0 and value(only_sales, "2025-01-02", "is_imputed")
    assert only_sales.report.missing_days_filled == 5

    with_zeros = clean_sales(sales_csv(["2025-01-01,A,3", "2025-01-02,A,0", "2025-01-04,A,2"]))
    assert with_zeros.report.missing_days_filled == 0
    assert with_zeros.report.missing_days_unknown == 1


def test_discarded_value_leaves_the_day_unknown():
    result = clean_sales(sales_csv(["2025-01-01,A,3", "2025-01-02,A,lots", "2025-01-03,A,4"]))
    assert pd.Timestamp("2025-01-02") not in set(result.data["date"])
    assert result.report.missing_days_unknown == 1 and result.report.missing_days_filled == 0


def test_long_gap_is_a_lost_export_and_late_products_start_late():
    first = [f"2025-01-{d:02d},A,3" for d in range(1, 11)]
    later = [f"2025-04-{d:02d},{p},3" for d in range(1, 11) for p in "AB"]
    result = clean_sales(sales_csv(first + later))
    assert codes(result)["long_gaps"] == 80 and result.report.missing_days_filled == 0
    assert codes(result)["late_products"] == 1
    assert result.data.query("product_id == 'B'")["date"].min() == pd.Timestamp("2025-04-01")


def test_empty_shelf_stays_empty_until_the_next_row():
    result = clean_sales(sales_csv(
        ["2025-01-01,A,3,4", "2025-01-02,A,4,0", "2025-01-05,A,2,8", "2025-01-07,A,1,7"],
        "date,product,sales,stock",
    ))
    closing = result.data.set_index("date")["closing_stock"]
    assert closing["2025-01-03"] == 0 and closing["2025-01-04"] == 0
    assert np.isnan(closing["2025-01-06"])


def test_product_codes_are_unified_and_bad_stock_is_unknown():
    result = clean_sales(sales_csv(
        ["2025-01-01,sku1,3,5", "2025-01-02,SKU1 ,2,-4", "2025-01-03, SKU1,2,?"],
        "date,product,sales,stock",
    ))
    assert set(result.data["product_id"]) == {"SKU1"}
    assert result.data["closing_stock"].isna().tolist() == [False, True, True]
    assert codes(result)["invalid_closing_stock"] == 1


def test_future_and_ancient_dates_are_rejected():
    rows = ["2025-01-01,A,1", "2125-01-01,A,1", "1925-01-01,A,1"]
    assert codes(clean_sales(sales_csv(rows)))["date_out_of_range"] == 2


def test_messy_export_recovers_the_original():
    store = generate_stockout_dataset(300, seed=3)
    result = clean_sales(make_messy(store.sales, seed=3))
    both = store.sales.merge(result.data, on=["product_id", "date"], suffixes=("", "_clean"))
    assert len(both) > 0.97 * len(store.sales)
    pd.testing.assert_series_equal(both["units_sold"], both["units_sold_clean"],
                                   check_names=False)
    assert result.report.rows_discarded and result.report.outliers and result.report.returns_units
    assert result.report.score < 100


def test_row_accounting_adds_up():
    r = clean_sales(make_messy(generate_dataset(200, 1)[0], seed=1)).report
    assert r.rows_read == r.rows_accepted + r.rows_discarded + r.duplicates_removed


def test_clean_data_scores_100():
    sales, leads, products = generate_dataset(200, seed=1)
    for result in (clean_products(products), clean_orders(leads)):
        assert result.report.score == 100 and result.report.rows_discarded == 0
    result = clean_sales(sales)
    assert result.report.score == 100 and result.report.grade == "good"
    np.testing.assert_array_equal(
        result.data["units_sold"], sales.sort_values(["product_id", "date"])["units_sold"]
    )


# --- products and orders -------------------------------------------------------------

def test_products_defaults_and_formats():
    result = clean_products(csv(
        "Código;Nombre;Coste;Stock actual;Holding rate", "A;Café;1,25 €;1.200,0;25%", "B;;3;;0,2",
        "C;Bad;-1;4;0.2", "B;Tea;4;2;0,3",
    ), CleaningConfig(default_order_cost=12))
    data = result.data.set_index("product_id")
    assert data.loc["A", "unit_cost"] == 1.25 and data.loc["A", "current_stock"] == 1200
    assert data.loc["B", ["name", "unit_cost"]].tolist() == ["Tea", 4]
    assert (data["order_cost"] == 12).all() and "C" not in data.index
    assert codes(result)["invalid_cost"] == 1 and codes(result)["repeated_products"] == 1


def test_orders_in_transit_and_errors():
    result = clean_orders(csv(
        "Product,Order date,Receipt date,Lead time,Qty", "A,2025-01-01,2025-01-05,4,10",
        "A,2025-01-01,2025-01-05,4,10", "A,2025-02-01,,,20", "A,2025-03-01,,6,5",
        "A,2025-03-10,2025-03-01,,5", "A,2025-03-12,2025-03-15,9,5", "A,2025-03-20,soon,,5",
    ))
    data = result.data
    assert len(data) == 5 and data["order_id"].is_unique
    assert data["received_date"].isna().sum() == 1  # the lead time completes the other one
    assert data.loc[data["order_date"] == "2025-03-01", "received_date"].item() == \
        pd.Timestamp("2025-03-07")
    assert codes(result) == {"received_before_ordered": 1, "invalid_receipt": 1,
                             "inconsistent_lead_time": 1, "in_transit": 1}


# --- report ------------------------------------------------------------------------

def test_report_json_and_markdown():
    report = clean_sales(sales_csv(["2025-01-01,A,3", "x|y,A,3", "2025-01-02,A,4"])).report
    assert DataQualityReport.model_validate_json(report.to_json()) == report
    assert json.loads(report.to_json())["rows_discarded"] == 1
    text = report.to_markdown()
    assert "| Rows discarded | 1 |" in text and "Missing or impossible dates" in text


def test_score_falls_with_damage():
    def score(bad):
        good = [f"2025-01-{d:02d},A,3" for d in range(1, 31)]
        return clean_sales(sales_csv(good[bad:] + ["?,A,3"] * bad)).report.score

    assert score(0) > score(1) > score(4) >= 0


def test_config_rejects_unknown_options():
    with pytest.raises(ValueError):
        CleaningConfig(outliers="mad")
