"""User CSV parsing, recommendation, projection and exports."""

import io

import numpy as np
import pandas as pd
import pytest

from app.charts import lead_time_demand, stock_fan
from src.i18n import Translator
from src.planning import (
    build_recommendation, cap_to_coverage, file_stem, headline, parse_sales_upload,
    project_stock, to_csv, to_html,
)
from src.simulation import (
    DemandModel, fit_demand, fit_lead_time, lead_time_from_moments, order_quantity,
)

DEMAND = DemandModel("poisson", np.full(7, 10.0))
LEAD = fit_lead_time([4, 5, 6])
BASE = dict(
    unit_cost=5.0, markup=0.5, current_stock=40, service_level=0.95, order_cost=30.0,
    holding_rate=0.25, n_paths=3000,
)


def recommend(demand=DEMAND, **changes):
    return build_recommendation("Café crème", pd.Timestamp("2025-06-30"), demand, LEAD,
                                **{**BASE, **changes})


def csv_text(rows, header="date,product,sales"):
    return "\n".join([header, *rows]).encode()


def days(n=20, value=3, sep=",", fmt="%Y-%m-%d"):
    return [f"{d:{fmt}}{sep}A{sep}{value}" for d in pd.date_range("2025-01-01", periods=n)]


# --- CSV ----------------------------------------------------------------------------

def test_parses_expected_format_and_fills_gaps():
    rows = days()
    del rows[4]
    series = parse_sales_upload(csv_text(rows))["A"]
    assert len(series) == 20 and series.iloc[4] == 0 and series.sum() == 57


@pytest.mark.parametrize("content", [
    csv_text(days(sep=";", fmt="%d/%m/%Y"), "Data;Produto;Vendas"),
    csv_text(days(sep="\t"), "date\tproduct_id\tunits_sold"),
    b"\xef\xbb\xbf" + csv_text(days()),
    csv_text([r + ",extra" for r in days()], "date,product,sales,notes"),
    csv_text(days(value="3,0", sep=";"), "fecha;producto;ventas"),
    csv_text(days() + ["", ""]),
])
def test_accepts_common_variants(content):
    series = parse_sales_upload(content)["A"]
    assert series.index[0] == pd.Timestamp("2025-01-01")
    assert series.index[-1] == pd.Timestamp("2025-01-20")  # day and month are not swapped
    assert (series == 3).all()


def test_accepts_windows_encoding():
    content = "\n".join(["data;produto;vendas"] + [
        f"{d:%d/%m/%Y};Té;1" for d in pd.date_range("2025-01-01", periods=15)
    ]).encode("cp1252")
    assert list(parse_sales_upload(content)) == ["Té"]


@pytest.mark.parametrize("content, message", [
    (b"", "empty"),
    (csv_text([]), "no data rows"),
    (csv_text(["2025-01-01,3"], "date,sales"), "Missing columns: product"),
    (csv_text(["2025-01-01,A,3", "2025-13-45,A,3"]), "Row 3: invalid date"),
    (csv_text(["2025-01-01,A,3", "", "2025-01-02,A,many"]), "Row 4: sales"),
    (csv_text(["2025-01-01,A,-2"]), "negative"),
    (csv_text(["2025-01-01,A,2.5"]), "whole number"),
    (csv_text(["2025-01-01,A,1.000"]), "thousands"),
    (csv_text(["2025-01-01,A,"]), "empty cells"),
    (csv_text(["2025-01-01,A,1", "2205-01-01,A,1"]), "20 years"),
    (csv_text(days(5)), "14 days"),
])
def test_rejects_bad_files_with_clear_message(content, message):
    with pytest.raises(ValueError, match=message):
        parse_sales_upload(content)


# --- lead time and lot ------------------------------------------------------------------

@pytest.mark.parametrize("mean, std", [(5, 2), (12, 4), (30, 15), (2, 1), (60, 20)])
def test_lead_time_from_moments(mean, std):
    lead = lead_time_from_moments(mean, std)
    assert lead.observed.min() >= 1
    assert lead.mean == pytest.approx(mean, rel=0.05)
    assert lead.std == pytest.approx(std, rel=0.1)


def test_lead_time_without_variability():
    assert lead_time_from_moments(7, 0).observed.tolist() == [7]
    with pytest.raises(ValueError):
        lead_time_from_moments(0, 1)


def test_order_quantity():
    assert order_quantity(51, 50, 20) == 0
    assert order_quantity(50, 50, 20) == 20
    assert order_quantity(5, 50, 20) == 60  # 5 + 40 does not exceed 50 yet


def test_coverage_cap():
    assert cap_to_coverage(500, 10, None) == 500
    assert cap_to_coverage(500, 10, 14) == 140
    assert cap_to_coverage(100, 10, 14) == 100
    assert cap_to_coverage(5, 0.05, 7) == 1
    capped = recommend(max_cover_days=14)
    assert capped.metrics.order_qty == 140 < capped.eoq
    assert capped.annual_holding_cost < recommend().annual_holding_cost
    assert any("safety stock" in w for w in capped.warnings)


# --- recommendation ----------------------------------------------------------------------

def test_orders_only_when_needed():
    low, high = recommend(current_stock=0), recommend(current_stock=500)
    assert low.order_today > low.metrics.reorder_point
    assert low.days_until_order is None and "Order" in headline(low)
    assert high.order_today == 0 and "No need to order" in headline(high)
    assert high.days_until_order == pytest.approx((500 - high.metrics.reorder_point) / 10)


def test_markup_only_values_lost_sales():
    a, b = recommend(markup=0.5), recommend(markup=1.0)
    assert b.annual_lost_margin == pytest.approx(2 * a.annual_lost_margin)
    assert a.metrics == b.metrics


def test_projection_starts_today_and_matches_current_risk():
    rec = recommend()
    proj = project_stock(DEMAND, LEAD, rec, n_paths=3000)
    assert proj.dates[0] == rec.data_until
    assert all(p[0] == rec.metrics.current_stock for p in proj.percentiles.values())
    assert (proj.percentiles[10] <= proj.percentiles[50]).all()
    assert (proj.percentiles[50] <= proj.percentiles[90]).all()
    # Ordered today with L >= 4: nobody receives it before the close of day 4
    assert proj.percentiles[90][4] < 40
    assert proj.percentiles[50][8] > rec.metrics.reorder_point


def test_projection_uses_the_right_weekday():
    mu = np.array([0, 0, 0, 0, 0, 70.0, 0])  # only sells on Saturdays
    rec = recommend(DemandModel("poisson", mu), current_stock=1000)
    proj = project_stock(DemandModel("poisson", mu), LEAD, rec, n_paths=500)
    drops = proj.dates[1:][np.diff(proj.percentiles[50]) < 0]
    assert len(drops) and set(drops.dayofweek) == {5}


def test_zero_demand():
    rec = recommend(fit_demand(np.zeros(60, dtype=int)))
    assert rec.order_today == 0 and not rec.has_demand
    assert "Do not order" in headline(rec)
    assert to_csv(rec) and to_html(rec)


# --- charts and exports ---------------------------------------------------------------

@pytest.mark.parametrize("threshold", [0, 40, 70])
@pytest.mark.parametrize("mean", [0.05, 10, 400])
def test_histogram_risk_zone_matches_probability(threshold, mean):
    rec = recommend(DemandModel("poisson", np.full(7, float(mean))))
    safe, risk = lead_time_demand(rec, threshold, "Current stock").data
    actual = 100 * (rec.lead_time_demand > threshold).mean()
    assert sum(risk.y) == pytest.approx(actual, abs=0.11)  # the axis cuts the extreme 0.1%
    assert sum(safe.y) == pytest.approx(100 - actual, abs=0.11)


def test_fan_chart_marks_reorder_point():
    rec = recommend()
    fig = stock_fan(project_stock(DEMAND, LEAD, rec, n_paths=500), rec)
    line = next(t for t in fig.data if (t.name or "").startswith("Reorder point"))
    assert set(line.y) == {rec.metrics.reorder_point}


def test_csv_export_in_english():
    df = pd.read_csv(io.BytesIO(to_csv(recommend())), encoding="utf-8-sig")
    values = df.set_index("item")["value"]
    assert values["Product"] == "Café crème"
    assert int(values["Quantity to order today"]) == recommend().order_today
    assert float(values["Safety stock"]) == round(recommend().metrics.safety_stock, 1)


def test_csv_export_for_iberian_excel():
    content = io.BytesIO(to_csv(recommend(), Translator("gl")))
    df = pd.read_csv(content, sep=";", encoding="utf-8-sig")
    values = df.set_index("concepto")["valor"]
    assert int(values["Cantidade a pedir hoxe"]) == recommend().order_today
    assert "," in values["Stock de seguridade"] and "." not in values["Stock de seguridade"]


@pytest.mark.parametrize("lang, text", [
    ("en", "Safety stock"), ("gl", "Stock de seguridade"), ("es", "Coste anual de almacenamiento"),
])
def test_html_export_follows_the_language(lang, text):
    page = to_html(recommend(max_cover_days=14), Translator(lang)).decode()
    assert f'<html lang="{lang}">' in page and text in page


def test_exports_neutralize_hostile_names():
    rec = recommend()
    rec.product = "=1+1<script>"
    assert "'=1+1" in to_csv(rec).decode("utf-8-sig")
    assert b"<script>" not in to_html(rec)
    assert file_stem("Té / Café 250g") == "recommendation-te-cafe-250g"
