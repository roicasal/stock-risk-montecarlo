"""Web interface of the stock risk simulator.

Usage, from any folder:  streamlit run app/streamlit_app.py
"""

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.charts import lead_time_demand, stock_fan
from src.i18n import LANGUAGES, Translator
from src.planning import (
    UploadError, build_recommendation, file_stem, headline, parse_sales_upload, project_stock,
    to_csv, to_html,
)
from src.simulation import (
    GOF_ALPHA, fit_demand, fit_lead_time, lead_time_from_moments, load_sales_csv,
)

DATA = ROOT / "data"

st.set_page_config(
    page_title="Stock risk simulator", page_icon=":material/inventory_2:", layout="wide"
)


# --- cached computation -------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_examples():
    leads = pd.read_csv(DATA / "lead_times.csv", dtype={"product_id": str})
    products = pd.read_csv(DATA / "products.csv", dtype={"product_id": str})
    return load_sales_csv(DATA / "sales_history.csv"), leads, products.set_index("product_id")


@st.cache_data(max_entries=20, show_spinner=False)
def read_upload(content: bytes):
    return parse_sales_upload(content)


@st.cache_data(max_entries=50, show_spinner=False)
def fit(sales: pd.Series):
    return fit_demand(sales)


@st.cache_data(max_entries=50, show_spinner=False)
def recommend(sales: pd.Series, lead_params: tuple, **params):
    """``lead_params``: ("history", lead times...) or ("manual", mean, std).

    The product name is left out so that switching language does not simulate again.
    """
    kind, *values = lead_params
    lead = fit_lead_time(values) if kind == "history" else lead_time_from_moments(*values)
    demand = fit(sales)
    rec = build_recommendation("", sales.index[-1], demand, lead, **params)
    return rec, project_stock(demand, lead, rec) if rec.has_demand else None


# --- language and input data --------------------------------------------------------

with st.sidebar:
    t = Translator(st.segmented_control(
        "Language", LANGUAGES, default="en", required=True, format_func=str.upper, key="lang",
        label_visibility="collapsed",
    ))

st.title(t("app.title"))
st.caption(t("app.tagline"))

source = st.segmented_control(
    t("app.source"), ["example", "upload"], default="example", required=True, key="source",
    format_func=lambda option: t(f"app.source.{option}"),
)
if source == "example":
    catalog, leads, products = load_examples()
    pid = st.pills(
        t("app.product"), list(products.index), default=products.index[0], required=True,
        format_func=lambda option: t(f"example.{option}"), key="example",
    )
    name, sales, defaults = t(f"example.{pid}"), catalog[pid], products.loc[pid]
    history = leads.loc[leads["product_id"] == pid, "lead_time_days"].tolist()
    scope = pid
else:
    left, right = st.columns([3, 2], gap="large")
    with left:
        file = st.file_uploader(
            t("app.upload"), type="csv", max_upload_size=50, key="upload",
            help=t("app.upload.help"),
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
    try:
        catalog = read_upload(file.getvalue())
    except UploadError as error:
        st.error(t.notice(error.notice), icon=":material/error:")
        st.stop()
    name = left.selectbox(t("app.product"), list(catalog), key="uploaded_product")
    sales, history = catalog[name], None
    defaults = pd.Series({
        "unit_cost": 10.0, "order_cost": 30.0, "holding_rate": 0.25, "current_stock": 0,
    })
    scope = f"csv-{name}"

# --- controls -----------------------------------------------------------------------
# Keys include the product, so each one starts from its own values.

with st.sidebar:
    st.header(t("app.parameters"))
    service = st.slider(
        t("row.target"), 80.0, 99.5, 95.0, 0.5, format="%.1f%%", key="service",
        help=t("app.service.help"),
    )
    stock = st.number_input(
        t("app.stock"), 0, 10_000_000, int(defaults["current_stock"]), key=f"stock-{scope}",
        help=t("app.stock.help"),
    )

    st.subheader(t("app.lead"))
    use_history = history is not None and st.toggle(
        t("app.lead.history"), True, key=f"history-{scope}", help=t("app.lead.history.help"),
    )
    observed = pd.Series(history or [7, 7])
    lead_mean = st.number_input(
        t("app.lead.mean"), 1.0, 120.0, float(round(observed.mean(), 1)), 0.5, format="%.1f",
        disabled=use_history, key=f"lead-mean-{scope}",
    )
    lead_std = st.number_input(
        t("app.lead.std"), 0.0, 60.0,
        float(round(observed.std(ddof=0), 1)) if history else 2.0, 0.5, format="%.1f",
        disabled=use_history, key=f"lead-std-{scope}", help=t("app.lead.std.help"),
    )

    st.subheader(t("app.economics"))
    unit_cost = st.number_input(
        t("app.cost"), 0.01, 1_000_000.0, float(defaults["unit_cost"]), format="%.2f",
        key=f"cost-{scope}",
    )
    markup = st.number_input(
        t("app.markup"), 0, 1000, 50, 5, key=f"markup-{scope}", help=t("app.markup.help"),
    )
    max_cover = st.number_input(
        t("app.cover"), 1, 3650, None, key=f"cover-{scope}",
        placeholder=t("app.cover.none"), help=t("app.cover.help"),
    )
    with st.expander(t("app.costs")):
        order_cost = st.number_input(
            t("app.order_cost"), 0.0, 100_000.0, float(defaults["order_cost"]), format="%.2f",
            key=f"order-{scope}",
        )
        holding = st.number_input(
            t("app.holding"), 1.0, 200.0, float(100 * defaults["holding_rate"]), format="%.1f",
            key=f"holding-{scope}",
        )

# --- results ------------------------------------------------------------------------

lead_params = ("history", *history) if use_history else ("manual", lead_mean, lead_std)
with st.spinner(t("app.spinner")):
    rec, projection = recommend(
        sales, lead_params, unit_cost=unit_cost, markup=markup / 100, current_stock=stock,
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

for warning in rec.warnings:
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
    diagnostics = fit(sales).diagnostics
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
