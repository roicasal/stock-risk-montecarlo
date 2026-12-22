"""Web interface of the stock risk simulator.

Usage, from any folder:  streamlit run app/streamlit_app.py
"""

import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import portfolio_view
from app.charts import lead_time_demand, stock_fan
from src.database import get_engine
from src.i18n import LANGUAGES, Translator
from src.planning import (
    UploadError, build_recommendation, file_stem, headline, project_stock, to_csv, to_html,
)
from src.portfolio import load_products, read_upload, store_products
from src.simulation import GOF_ALPHA, fit_demand, fit_lead_time, lead_time_from_moments

DATA = ROOT / "data"
SAMPLES = {  # sales, products and orders
    "example": ("sales_history.csv", "products.csv", "lead_times.csv"),
    "stockouts": tuple(f"stockouts/{name}.csv" for name in (
        "sales_messy", "products", "lead_times")),
}

st.set_page_config(
    page_title="Stock risk simulator", page_icon=":material/inventory_2:", layout="wide"
)


# --- cached computation -------------------------------------------------------------

@st.cache_data(max_entries=20, show_spinner=False)
def load_store(sales: bytes, products: bytes | None, orders: bytes | None):
    """Validate, clean and split by product; also return the quality reports."""
    data = read_upload(sales, products, orders)
    discarded = pd.concat(
        [r.discarded.assign(file=r.report.dataset) for r in (data.sales, data.products, data.orders)
         if len(r.discarded)] or [pd.DataFrame()], ignore_index=True,
    )
    code = hashlib.sha256(b"|".join(part or b"" for part in (sales, products, orders)))
    return store_products(data), data.reports, data.score, discarded, code.hexdigest()[:12]


@st.cache_resource(show_spinner=False)
def database(url: str):
    return get_engine(url)


@st.cache_data(ttl=30, max_entries=2, show_spinner=False)  # new loads show within 30 seconds
def load_database(url: str):
    """The products stored in the database, and a code that changes with their data."""
    with Session(database(url)) as session:
        store, _ = load_products(session)
    code = hashlib.sha256()
    for product in store.values():
        code.update(repr((product.product, product.lead_times, product.pending)).encode())
        for series in (product.sales, product.available):
            code.update(pd.util.hash_pandas_object(series).to_numpy().tobytes())
    return store, code.hexdigest()[:12]


@st.cache_data(max_entries=50, show_spinner=False)
def fit(sales: pd.Series, available: pd.Series):
    return fit_demand(sales, available=available)


@st.cache_data(max_entries=50, show_spinner=False)
def recommend(sales: pd.Series, available: pd.Series, lead_params: tuple, **params):
    """``lead_params``: ("history", lead times...) or ("manual", mean, std).

    The product name is left out so that switching language does not simulate again.
    """
    kind, *values = lead_params
    lead = fit_lead_time(values) if kind == "history" else lead_time_from_moments(*values)
    demand = fit(sales, available)
    rec = build_recommendation("", sales.index[-1], demand, lead, **params)
    return rec, project_stock(demand, lead, rec) if rec.has_demand else None


def show_quality(reports, score, discarded):
    """Outcome of the cleaning, open only if something was wrong with the files."""
    problems = any(i.severity != "info" for report in reports for i in report.issues)
    grade = "good" if score >= 90 else "usable" if score >= 70 else "poor"
    label = t("quality.title", score=t.num(score, 1), grade=t(f"quality.{grade}"))
    with st.expander(label, expanded=problems, icon=":material/fact_check:", key="quality"):
        with st.container(horizontal=True):
            for key in ("rows_read", "rows_discarded", "duplicates_removed", "outliers",
                        "missing_days_unknown"):
                st.metric(t(f"quality.{key}"), t.num(sum(getattr(r, key) for r in reports)))
        issues = pd.DataFrame([
            {"severity": t(f"quality.severity.{i.severity}"), "file": t(f"quality.{r.dataset}"),
             "issue": t(f"quality.issue.{i.code}"), "count": i.count,
             "rows": ", ".join(map(str, i.rows))}
            for level in ("error", "warning", "info")
            for r in reports for i in r.issues if i.severity == level
        ])
        if issues.empty:
            st.caption(t("quality.none"))
            return
        st.dataframe(issues, hide_index=True, alt=t("quality.issues"), column_config={
            "severity": t("quality.severity"), "file": t("quality.file"),
            "issue": t("quality.issues"), "count": t("quality.count"), "rows": t("quality.rows"),
        })
        with st.container(horizontal=True):
            st.download_button(
                t("quality.download"), "\n".join(r.to_markdown() for r in reports),
                "data_quality.md", "text/markdown", icon=":material/description:",
                on_click="ignore", key="download-quality",
            )
            if len(discarded):
                st.download_button(
                    t("quality.download.rows"),
                    discarded.to_csv(index=False).encode("utf-8-sig"), "discarded_rows.csv",
                    "text/csv", icon=":material/table_view:", on_click="ignore",
                    key="download-discarded",
                )


# --- language and input data --------------------------------------------------------

with st.sidebar:
    t = Translator(st.segmented_control(
        "Language", LANGUAGES, default="en", required=True, format_func=str.upper, key="lang",
        label_visibility="collapsed",
    ))

st.title(t("app.title"))
st.caption(t("app.tagline"))

db_url = os.environ.get("DATABASE_URL")  # set by docker-compose.yml
source = st.segmented_control(
    t("app.source"), ["example", "stockouts", "upload", *(["database"] if db_url else [])],
    default="example", required=True, key="source",
    format_func=lambda option: t(f"app.source.{option}"),
)
if source == "upload":
    left, right = st.columns([3, 2], gap="large")
    with left:
        file = st.file_uploader(
            t("app.upload"), type="csv", max_upload_size=50, key="upload",
            help=t("app.upload.help"),
        )
        with st.expander(t("app.upload.more"), icon=":material/add:"):
            products_file = st.file_uploader(
                t("app.upload.products"), type="csv", max_upload_size=50, key="upload-products",
                help=t("app.upload.products.help"),
            )
            orders_file = st.file_uploader(
                t("app.upload.orders"), type="csv", max_upload_size=50, key="upload-orders",
                help=t("app.upload.orders.help"),
            )
    with right:
        coffee, tea = t("app.guide.coffee"), t("app.guide.tea")
        guide = pd.DataFrame({
            t("column.date"): ["2025-03-01", "2025-03-01", "2025-03-02"],
            t("column.product_id"): [coffee, tea, coffee],
            t("column.units_sold"): [12, 3, 9],
        })
        st.markdown(f"**{t('app.format')}**")
        st.dataframe(guide, hide_index=True, alt=t("app.format.alt"))
        st.caption(t("app.format.help"))
        st.download_button(
            t("app.template"), guide.to_csv(index=False).encode("utf-8-sig"),
            f"{t('file.template')}.csv", "text/csv", icon=":material/download:",
            on_click="ignore", key="template",
        )
    if file is None:
        st.info(t("app.upload.prompt"), icon=":material/upload_file:")
        st.stop()
    files = [f.getvalue() if f else None for f in (file, products_file, orders_file)]
elif source != "database":
    files = [(DATA / name).read_bytes() for name in SAMPLES[source]]
try:
    with st.spinner(t("app.reading")):
        if source == "database":
            store, data_code = load_database(db_url)
        else:
            store, reports, score, discarded, data_code = load_store(*files)
except UploadError as error:
    st.error(t.notice(error.notice), icon=":material/error:")
    st.stop()
except (SQLAlchemyError, ModuleNotFoundError):
    st.error(t("app.db.error"), icon=":material/error:")
    st.stop()
if not store:
    st.info(t("app.db.empty"), icon=":material/database:")
    st.stop()
if source in ("stockouts", "upload"):
    show_quality(reports, score, discarded)
names = {
    pid: p.product["name"] if source in ("upload", "database") else t(f"example.{pid}")
    for pid, p in store.items()
}

view = st.segmented_control(
    t("app.view"), ["product", "portfolio"], default="product", required=True, key="view",
    format_func=lambda option: t(f"app.view.{option}"),
)
if view == "portfolio":
    portfolio_view.render(store, names, data_code, t)
    st.stop()

if source in ("upload", "database"):
    pid = st.selectbox(
        t("app.product"), list(store), format_func=names.get, persist_state="session",
        key="uploaded_product" if source == "upload" else "stored_product",
    )
else:
    pid = st.pills(t("app.product"), list(store), default=next(iter(store)), required=True,
                   format_func=names.get, key="example", persist_state="session")
name, selected = names[pid], store[pid]
sales, available, history = selected.sales, selected.available, list(selected.lead_times)
defaults = selected.product
scope = {
    "example": pid, "stockouts": f"stockouts-{pid}", "upload": f"csv-{pid}",
    "database": f"db-{pid}",
}[source]
price = defaults["unit_price"]
has_price = pd.notna(price) and price >= defaults["unit_cost"]

# --- controls -----------------------------------------------------------------------
# Keys include the product, so each one starts from its own values.

observed = pd.Series(history or [7, 7])
margin = round(100 * (price / defaults["unit_cost"] - 1)) if has_price else 50
kept = {"persist_state": "session"}  # not lost when switching products or views

with st.sidebar:
    st.header(t("app.parameters"))
    service = st.slider(
        t("row.target"), 80.0, 99.5, 95.0, 0.5, format="%.1f%%", key="service", **kept,
        help=t("app.service.help"),
    )
    stock = st.number_input(
        t("app.stock"), 0, 10_000_000, int(defaults["current_stock"]), key=f"stock-{scope}", **kept,
        help=t("app.stock.help"),
    )

    st.subheader(t("app.lead"))
    use_history = bool(history) and st.toggle(
        t("app.lead.history"), True, key=f"history-{scope}", help=t("app.lead.history.help"),
        **kept,
    )
    lead_mean = st.number_input(
        t("app.lead.mean"), 1.0, 120.0, float(round(observed.mean(), 1)), 0.5, format="%.1f",
        disabled=use_history, key=f"lead-mean-{scope}", **kept,
    )
    lead_std = st.number_input(
        t("app.lead.std"), 0.0, 60.0,
        float(round(observed.std(ddof=0), 1)) if history else 2.0, 0.5, format="%.1f",
        disabled=use_history, key=f"lead-std-{scope}", help=t("app.lead.std.help"), **kept,
    )

    st.subheader(t("app.economics"))
    unit_cost = st.number_input(
        t("app.cost"), 0.01, 1_000_000.0, float(defaults["unit_cost"]), format="%.2f",
        key=f"cost-{scope}", **kept,
    )
    markup = st.number_input(
        t("app.markup"), 0, 1000, min(margin, 1000), 5, key=f"markup-{scope}",
        help=t("app.markup.help"), **kept,
    )
    max_cover = st.number_input(
        t("app.cover"), 1, 3650, None, key=f"cover-{scope}", **kept,
        placeholder=t("app.cover.none"), help=t("app.cover.help"),
    )
    with st.expander(t("app.costs")):
        order_cost = st.number_input(
            t("app.order_cost"), 0.0, 100_000.0, float(defaults["order_cost"]), format="%.2f",
            key=f"order-{scope}", **kept,
        )
        holding = st.number_input(
            t("app.holding"), 1.0, 200.0,
            min(max(float(100 * defaults["holding_rate"]), 1.0), 200.0),
            format="%.1f", key=f"holding-{scope}", **kept,
        )

# --- results ------------------------------------------------------------------------

lead_params = ("history", *history) if use_history else ("manual", lead_mean, lead_std)
with st.spinner(t("app.spinner")):
    rec, projection = recommend(
        sales, available, lead_params, unit_cost=unit_cost, markup=markup / 100,
        current_stock=stock,
        service_level=service / 100, order_cost=order_cost, holding_rate=holding / 100,
        max_cover_days=max_cover,
    )
rec = replace(rec, product=name)
m = rec.metrics
model = t(f"model.{m.demand_model}")

with st.container(border=True):
    icon = ":material/shopping_cart:" if rec.order_today else ":material/check_circle:"
    st.subheader(headline(rec, t), icon=icon)
    if rec.has_demand:
        st.markdown(t(
            "app.summary", name=name, risk=t.pct(m.stockout_prob_current),
            date=t.date(rec.data_until),
        ))
    with st.container(horizontal=True):
        st.metric(t("app.metric.order"), t("app.metric.units", n=rec.order_today), border=True)
        st.metric(t("row.reorder_point"), t("app.metric.units", n=m.reorder_point), border=True,
                  help=t("app.metric.reorder.help"))
        st.metric(t("row.safety_stock"), t("app.metric.units", n=round(m.safety_stock)),
                  border=True, help=t("app.metric.safety.help"))
        st.metric(t("app.metric.capital"), t.money(m.capital_tied_up), border=True,
                  help=t("app.metric.capital.help"))
    if rec.has_demand and m.order_qty < rec.eoq:
        st.caption(t("app.capped", lot=m.order_qty, eoq=rec.eoq))
    with st.container(horizontal=True):
        st.download_button(
            t("app.download.csv"), to_csv(rec, t), f"{file_stem(name, t)}.csv", "text/csv",
            icon=":material/table_view:", on_click="ignore", key="download-csv",
        )
        st.download_button(
            t("app.download.html"), to_html(rec, t), f"{file_stem(name, t)}.html", "text/html",
            icon=":material/print:", on_click="ignore", key="download-html",
        )

diagnostics = fit(sales, available).diagnostics
if selected.n_censored:
    corrected, plain = m.mean_daily_demand, float(sales.mean())
    st.info(t(
        "app.censored", n=selected.n_censored, days=len(sales), observed=t.num(plain, 2),
        corrected=t.num(corrected, 2), change=t.pct(corrected / max(plain, 1e-9) - 1),
    ), icon=":material/visibility_off:")
if selected.pending:
    st.info(t("app.transit", n=sum(units for _, units in selected.pending)),
            icon=":material/local_shipping:")
for warning in rec.warnings:
    if getattr(warning, "key", "") == "censored_days":
        continue  # already explained above
    st.warning(f"{t.notice(warning)}.", icon=":material/warning:")

if not rec.has_demand:
    st.stop()

with st.container(border=True):
    st.subheader(t("app.fan"))
    st.caption(t("app.fan.caption"))
    st.plotly_chart(
        stock_fan(projection, rec, t), key="fan", config={"displaylogo": False},
        alt=t("app.fan.alt", n=m.reorder_point),
    )

with st.container(border=True):
    st.subheader(t("app.ltd"))
    thresholds = {"reorder_point": m.reorder_point, "stock": m.current_stock}
    threshold = st.segmented_control(
        t("app.ltd.threshold"), list(thresholds), default="reorder_point", required=True,
        format_func=lambda option: t(f"row.{option}"), key="threshold",
    )
    st.plotly_chart(
        lead_time_demand(rec, thresholds[threshold], t(f"row.{threshold}"), t), key="ltd",
        config={"displaylogo": False}, alt=t("app.ltd.alt", model=model),
    )
    if threshold == "reorder_point":
        st.caption(t("app.ltd.caption", risk=t.pct(m.stockout_prob_cycle)))

with st.expander(t("app.details"), icon=":material/query_stats:"):
    with st.container(horizontal=True):
        st.metric(t("row.model"), model)
        st.metric(t("row.demand"), f"{t.num(m.mean_daily_demand, 2)} {t('unit.units')}")
        st.metric(t("app.metric.holding"), t.money(rec.annual_holding_cost))
        st.metric(t("app.metric.lost"), t.money(rec.annual_lost_margin),
                  help=t("app.metric.lost.help"))
    pvalue = diagnostics["gof_pvalue"].get(m.demand_model, 1.0)
    poor_fit = m.demand_model != "empirical" and pvalue < GOF_ALPHA
    st.markdown("\n".join(f"- {line}" for line in (
        t("app.history", days=len(sales), share=t.pct(diagnostics["zero_share"], 0)),
        t("app.weekly.yes" if m.seasonal else "app.weekly.no"),
        t("app.reason.poor" if poor_fit else f"app.reason.{m.demand_model}"),
    )))
