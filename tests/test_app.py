"""The full app, run in memory with AppTest."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # paths must not depend on the current folder
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def units(text):
    return int(text.split()[0].replace(",", ""))


def test_default_page_shows_recommendation(app):
    assert units(metric(app, "Reorder point")) > 0
    assert len(app.get("plotly_chart")) == 2
    assert len(app.download_button) == 2


@pytest.mark.parametrize("pid", ["P002", "P003", "P004", "P005"])
def test_every_example_product_runs(app, pid):
    app.pills(key="example").set_value(pid).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2


def test_controls_change_the_result(app):
    base = units(metric(app, "Reorder point"))
    app.slider(key="service").set_value(99.5).run()
    assert units(metric(app, "Reorder point")) > base

    app.toggle(key="history-P001").set_value(False).run()  # enables the manual fields
    app.number_input(key="lead-mean-P001").set_value(10.0).run()
    assert units(metric(app, "Reorder point")) > 2 * base

    app.number_input(key="cover-P001").set_value(5).run()
    assert not app.exception
    assert any("Lot limited" in c.value for c in app.caption)


def test_no_order_needed_with_plenty_of_stock(app):
    app.number_input(key="stock-P001").set_value(5000).run()
    assert metric(app, "Order today") == "0 units"
    assert any("No need to order" in s.value for s in app.subheader)


def test_risk_threshold_selector(app):
    app.segmented_control(key="threshold").set_value("stock").run()
    assert not app.exception


def upload(at, content):
    at.segmented_control(key="source").set_value("upload").run()
    assert not at.exception
    return at.file_uploader(key="upload").upload("sales.csv", content, "text/csv").run()


def test_upload_valid_csv(app):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "date": np.tile(pd.date_range("2025-01-01", periods=90).strftime("%d/%m/%Y"), 2),
        "product": np.repeat(["Coffee", "Discontinued"], 90),
        "sales": np.r_[rng.poisson(6, 90), np.zeros(90, dtype=int)],
    })
    upload(app, df.to_csv(index=False, sep=";").encode())
    assert not app.exception and not app.error
    assert units(metric(app, "Order today")) > 0

    app.selectbox(key="uploaded_product").set_value("Discontinued").run()  # no sales
    assert not app.exception
    assert metric(app, "Order today") == "0 units"


def test_upload_invalid_csv_shows_error(app):
    upload(app, b"date,product,sales\n2025-01-01,A,many\n")
    assert not app.exception
    assert "Row 2" in app.error[0].value
    app.segmented_control(key="lang").set_value("gl").run()
    assert "Fila 2: vendas non é un número" in app.error[0].value


@pytest.mark.parametrize("lang, title, label, stem", [
    ("gl", "Simulador de risco de stock", "Pedir hoxe", "Válvula de recambio"),
    ("es", "Simulador de riesgo de stock", "Pedir hoy", "Válvula de recambio"),
])
def test_language_selector_keeps_the_state(app, lang, title, label, stem):
    app.pills(key="example").set_value("P005").run()
    app.number_input(key="stock-P005").set_value(4)
    app.slider(key="service").set_value(98.0).run()
    before = units(metric(app, "Order today"))
    app.segmented_control(key="lang").set_value(lang).run()
    assert not app.exception
    assert app.title[0].value == title
    assert units(metric(app, label)) == before
    assert app.slider(key="service").value == 98.0
    assert app.number_input(key="stock-P005").value == 4
    assert any(stem in m.value for m in app.markdown)
    assert any("14" in w.value and "observed" not in w.value for w in app.warning)


# --- quality, stockouts and portfolio ----------------------------------------------------

MESSY = "\n".join(
    ["Fecha;Producto;Ventas;Stock"]
    + [f"{d:02d}/01/2025;A;{3 + d % 4};{0 if d % 5 == 0 else 9}" for d in range(1, 32)]
    + ["31/02/2025;A;4;9", "03/01/2025;A;6;9", "04/01/2025;A;n/a;9"]
).encode()


def run_plan(at, **values):
    at.segmented_control(key="view").set_value("portfolio").run()
    for name, value in values.items():
        at.number_input(key=f"plan-{name}").set_value(value)
    at.button(key="plan-run").click().run()
    assert not at.exception
    return at


def test_dirty_upload_shows_the_quality_report(app):
    upload(app, MESSY)
    assert not app.exception and not app.error
    label = next(e.label for e in app.expander if "Data quality" in e.label)
    assert "/ 100" in label
    assert metric(app, "Discarded") == "2" and metric(app, "Duplicates removed") == "1"
    assert any("Stockouts hid demand on 6 of" in i.value for i in app.info)
    issues = next(d.value for d in app.dataframe if "severity" in d.value)
    assert "Missing or impossible dates" in issues["issue"].tolist()


def test_portfolio_runs_only_with_the_button(app):
    app.segmented_control(key="view").set_value("portfolio").run()
    assert not app.exception and not app.metric and app.info
    app.number_input(key="plan-budget").set_value(1500.0).run()
    assert not app.metric  # changing a value does not start anything

    run_plan(app, budget=1500.0)
    assert float(metric(app, "Spend today")[1:].replace(",", "")) <= 1500
    assert any("Missing for all of them" in w.value for w in app.warning)
    assert len(app.get("plotly_chart")) == 1
    orders = next(d.value for d in app.dataframe if "order" in d.value)
    assert len(orders) == 5 and orders["spend"].sum() <= 1500

    app.segmented_control(key="lang").set_value("es").run()  # the plan stays, translated
    assert not app.exception and metric(app, "Gasto de hoy")


def test_portfolio_of_the_store_with_stockouts(app):
    app.segmented_control(key="source").set_value("stockouts").run()
    assert not app.exception
    assert any("Stockouts hid demand" in i.value for i in app.info)
    run_plan(app, budget=1000.0, space=2.6, cover=30)
    corrected = next(d.value for d in app.dataframe if "corrected" in d.value)
    assert (corrected["corrected"] > corrected["observed"]).all()
    assert any("could be released" in w.value for w in app.warning)
    app.segmented_control(key="source").set_value("example").run()  # another store, no plan
    assert not app.exception and not app.metric


def test_portfolio_of_an_upload_without_costs(app):
    upload(app, MESSY)
    run_plan(app)
    assert any("Every product reaches" in s.value for s in app.success)


def test_values_survive_a_change_of_view(app):
    app.number_input(key="stock-P001").set_value(77).run()
    run_plan(app, budget=900.0)
    app.segmented_control(key="view").set_value("product").run()
    assert app.number_input(key="stock-P001").value == 77
    app.segmented_control(key="view").set_value("portfolio").run()
    assert app.number_input(key="plan-budget").value == 900 and metric(app, "Spend today")


def test_app_modules_import_and_draw_charts():
    from app.charts import resource_usage
    from src.optimizer import compare_policies, optimize_portfolio
    from src.portfolio import analyze_store, read_upload, store_products

    items = analyze_store(store_products(read_upload(MESSY)), n_paths=200)
    for limits in ({}, {"max_budget": 40}, {"max_budget": 40, "max_volume": 1}):
        plan = optimize_portfolio(items, **limits)
        assert resource_usage(plan, compare_policies(items, plan)).data


# --- database ---------------------------------------------------------------------

def test_database_source_only_with_a_database(app):
    assert "Store database" not in app.segmented_control(key="source").options


def test_database_source(monkeypatch, tmp_path):
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.segmented_control(key="source").set_value("database").run()
    assert not at.exception and any("no sales yet" in i.value for i in at.info)

    from src.database import get_engine
    from src.pipeline import ingest
    from sqlalchemy.orm import Session
    import streamlit as st
    folder = Path(APP).parents[1] / "data" / "stockouts"
    engine = get_engine(url)
    with Session(engine) as session, session.begin():
        ingest(session, sales=folder / "sales_history.csv", products=folder / "products.csv",
               orders=folder / "lead_times.csv")
    engine.dispose()
    st.cache_data.clear()  # instead of waiting for it to expire
    at.run()
    assert not at.exception and units(metric(at, "Reorder point")) > 0
    at.segmented_control(key="view").set_value("portfolio").run()
    assert not at.exception


def test_unreachable_database_does_not_break_the_app(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://a:hunter2@127.0.0.1:1/none")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.segmented_control(key="source").set_value("database").run()
    assert not at.exception
    assert "not available" in at.error[0].value and "hunter2" not in at.error[0].value
