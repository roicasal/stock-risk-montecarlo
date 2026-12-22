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
