"""Multi-product plan: one batch run for the whole store, started with a button."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import resource_usage
from src.i18n import Translator
from src.optimizer import (
    PlanItem, build_item, compare_policies, find_excess_stock, optimize_portfolio,
)
from src.portfolio import StoreProduct, plan_to_csv
from src.simulation import fit_demand, fit_lead_time, lead_time_from_moments

N_PATHS_BATCH = 4000  # per product; the single-product view uses 10,000
EDITABLE = ["unit_cost", "unit_price", "current_stock", "unit_volume", "min_order_qty",
            "order_multiple"]


@st.cache_data(max_entries=2000, show_spinner=False)
def analyze(
    sales: pd.Series, available: pd.Series, lead_times: tuple, default_lead: tuple,
    pending: tuple, weekday: int, product: dict, **options,
) -> PlanItem:
    """Fit and simulate one product; unchanged products are not simulated again."""
    lead = fit_lead_time(lead_times) if lead_times else lead_time_from_moments(*default_lead)
    return build_item(
        product, fit_demand(sales, available=available), lead, today_weekday=weekday,
        pending=pending, n_paths=N_PATHS_BATCH, **options,
    )


def _catalog(store: dict[str, StoreProduct], names: dict[str, str]) -> pd.DataFrame:
    rows = {pid: {"name": names[pid]} | {c: p.product[c] for c in EDITABLE}
            for pid, p in store.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    # Float columns let empty cells through; whole numbers are checked when they are used.
    return table.astype({c: float for c in EDITABLE})


def _settings_form(
    store: dict[str, StoreProduct], names: dict[str, str], source: str, t: Translator
) -> dict | None:
    """Everything the batch needs; ``None`` until the button is pressed."""
    state, kept = st.session_state, {"persist_state": "session"}
    saved = f"catalog/{source}"
    if saved not in state:
        state[saved] = _catalog(store, names)

    with st.form("plan-form"):
        first, second, third, fourth = st.columns(4)
        budget = first.number_input(
            t("plan.budget"), 0.0, step=100.0, format="%.2f", value=None, key="plan-budget", **kept,
            placeholder=t("app.cover.none"), help=t("plan.budget.help"),
        )
        space = second.number_input(
            t("plan.space"), 0.0, step=0.1, format="%.2f", value=None, key="plan-space", **kept,
            placeholder=t("app.cover.none"), help=t("plan.space.help"),
        )
        service = third.number_input(
            t("plan.service"), 80.0, 99.5, 95.0, 0.5, format="%.1f", key="plan-service",
            help=t("plan.service.help"), **kept,
        )
        review = fourth.number_input(
            t("plan.review"), 1, 90, 7, key="plan-review", help=t("plan.review.help"), **kept,
        )
        with st.expander(t("plan.catalog"), icon=":material/edit:"):
            st.caption(t("plan.catalog.help"))
            whole = {"min_value": 1, "step": 1, "format": "%d"}
            edited = st.data_editor(
                state[saved].assign(name=pd.Series(names)), hide_index=True, disabled=["name"],
                key=f"editor-{source}", alt=t("plan.catalog"),
                column_config={
                    "name": t("app.product"),
                    "unit_cost": st.column_config.NumberColumn(
                        t("app.cost"), min_value=0.01, format="%.2f", required=True),
                    "unit_price": st.column_config.NumberColumn(
                        t("plan.price"), min_value=0.01, format="%.2f"),
                    "current_stock": st.column_config.NumberColumn(
                        t("row.stock"), min_value=0, step=1, format="%d", required=True),
                    "unit_volume": st.column_config.NumberColumn(
                        t("plan.volume"), min_value=0.0, format="%.4f"),
                    "min_order_qty": st.column_config.NumberColumn(t("plan.moq"), **whole),
                    "order_multiple": st.column_config.NumberColumn(t("plan.multiple"), **whole),
                },
            )
            left, middle, right = st.columns(3)
            markup = left.number_input(
                t("app.markup"), 0, 1000, 50, 5, key="plan-markup", help=t("plan.markup.help"),
                **kept,
            )
            lead = (7.0, 2.0)
            if any(not p.lead_times for p in store.values()):
                lead = (
                    middle.number_input(t("plan.lead.mean"), 1.0, 120.0, 7.0, 0.5, format="%.1f",
                                        key="plan-lead-mean", help=t("plan.lead.help"), **kept),
                    right.number_input(t("plan.lead.std"), 0.0, 60.0, 2.0, 0.5, format="%.1f",
                                       key="plan-lead-std", help=t("app.lead.std.help"), **kept),
                )
            cover = st.number_input(
                t("plan.cover"), 1, 3650, 60, key="plan-cover", help=t("plan.cover.help"), **kept,
            )
        pressed = st.form_submit_button(
            t("plan.run"), type="primary", icon=":material/play_arrow:", key="plan-run",
        )
    if not pressed:
        return None
    state[saved] = edited
    return dict(budget=budget, space=space, service=service / 100, review=int(review),
                markup=markup / 100, lead=lead, cover=cover, catalog=edited)


def _run(store: dict[str, StoreProduct], settings: dict, t: Translator) -> dict:
    """Simulate every product, then solve the plan once."""
    items, bar = [], st.progress(0.0, t("plan.progress", done=0, total=len(store)))
    for done, (pid, p) in enumerate(store.items(), start=1):
        cells = {c: v for c, v in settings["catalog"].loc[pid, EDITABLE].items() if pd.notna(v)}
        optional = {c: None for c in EDITABLE}
        items.append(analyze(
            p.sales, p.available, p.lead_times, settings["lead"], p.pending, p.today.dayofweek,
            {**p.product, **optional, "unit_cost": p.product["unit_cost"],
             "current_stock": p.product["current_stock"], **cells},
            service_level=settings["service"], review_days=settings["review"],
            markup=settings["markup"],
        ))
        bar.progress(done / len(store), t("plan.progress", done=done, total=len(store)))
    bar.empty()
    plan = optimize_portfolio(items, max_budget=settings["budget"], max_volume=settings["space"],
                              service_level=settings["service"])
    return dict(items=items, plan=plan, policies=compare_policies(items, plan),
                excess=find_excess_stock(items, settings["cover"]), cover=settings["cover"])


def _verdict(plan, names: dict[str, str], t: Translator) -> None:
    target = t.pct(plan.service_level, 1)
    for warning in plan.warnings:
        st.warning(f"{t.notice(warning)}.", icon=":material/warning:")
    if not plan.is_optimal:
        st.warning(t("plan.not_optimal"), icon=":material/timer:")
    if plan.target_met:
        st.success(t("plan.met", target=target), icon=":material/check_circle:")
        return
    cuts = "; ".join(
        t("plan.cut.item", name=names[pid], given=int(row["order_qty"]),
          wanted=int(row["target_qty"]))
        for pid, row in plan.cut.iterrows()
    )
    missing = []
    if plan.extra_budget:
        amount = np.ceil(100 * plan.extra_budget - 1e-6) / 100  # what is shown must be enough
        missing.append(t("plan.extra.budget", amount=t.money(amount, 2)))
    if plan.extra_volume:
        amount = np.ceil(1000 * plan.extra_volume - 1e-6) / 1000
        missing.append(t("plan.extra.space", amount=t.num(amount, 3)))
    st.warning(
        t("plan.unmet", target=target, cuts=cuts, missing=t("plan.and").join(missing)),
        icon=":material/content_cut:",
    )


def _orders_table(plan, names: dict[str, str], t: Translator) -> None:
    table = plan.table
    shown = pd.DataFrame({
        "name": [names[pid] for pid in table.index],
        "order": table["order_qty"], "target": table["target_qty"],
        "status": [t(f"plan.status.{s}") for s in table["status"]],
        "spend": table["spend"], "before": 100 * table["risk_without"],
        "after": 100 * table["risk_after"],
        "margin": table["margin_at_risk"], "stock": table["on_hand"],
        "transit": table["on_order"],
    })
    number = st.column_config.NumberColumn
    st.dataframe(shown, hide_index=True, alt=t("plan.orders"), column_config={
        "name": t("app.product"),
        "order": number(t("app.metric.order"), format="localized"),
        "target": number(t("plan.col.target"), format="localized", help=t("plan.col.target.help")),
        "status": t("plan.col.status"),
        "spend": number(t("plan.col.spend"), format="euro"),
        "before": number(t("plan.col.before"), format="%.1f%%", help=t("plan.col.risk.help")),
        "after": number(t("plan.col.after"), format="%.1f%%", help=t("plan.col.risk.help")),
        "margin": number(t("plan.col.margin"), format="euro", help=t("plan.col.margin.help")),
        "stock": number(t("row.stock"), format="localized"),
        "transit": number(t("plan.col.transit"), format="localized"),
    })


def _policies_table(policies: pd.DataFrame, t: Translator) -> None:
    shown = policies.assign(
        policy=[t(f"plan.policy.{p}") for p in policies.index],
        fill_rate=100 * policies["fill_rate"],
        fits=[t("plan.yes" if ok else "plan.no") for ok in policies["fits"]],
    )[["policy", "spend", "fits", "fill_rate", "margin_saved", "below_target"]]
    number = st.column_config.NumberColumn
    st.dataframe(shown, hide_index=True, alt=t("plan.compare"), column_config={
        "policy": t("plan.col.policy"),
        "spend": number(t("plan.col.spend"), format="euro"),
        "fits": t("plan.col.fits"),
        "fill_rate": number(t("plan.col.fill"), format="%.1f%%", help=t("plan.col.fill.help")),
        "margin_saved": number(t("plan.col.saved"), format="euro"),
        "below_target": number(t("plan.col.below")),
    })


def _excess(result: dict, names: dict[str, str], t: Translator) -> None:
    excess = result["excess"]
    st.subheader(t("plan.excess"))
    if excess.empty:
        st.caption(t("plan.excess.none", days=result["cover"]))
        return
    st.warning(
        t("plan.excess.total", amount=t.money(excess["releasable_capital"].sum()),
          days=result["cover"], saving=t.money(excess["annual_holding_saving"].sum())),
        icon=":material/savings:",
    )
    number = st.column_config.NumberColumn
    shown = excess[["on_hand", "cover_days", "excess_units", "releasable_capital"]]
    shown = shown.assign(cover_days=shown["cover_days"].replace(np.inf, np.nan))
    shown.insert(0, "name", [names[pid] for pid in excess.index])
    st.dataframe(shown, hide_index=True, alt=t("plan.excess"), column_config={
        "name": t("app.product"),
        "on_hand": number(t("row.stock"), format="localized"),
        "cover_days": number(t("plan.col.cover"), format="%.0f", help=t("plan.col.cover.help")),
        "excess_units": number(t("plan.col.excess"), format="localized"),
        "releasable_capital": number(t("plan.col.release"), format="euro"),
    })


def _corrections(
    store: dict[str, StoreProduct], items: list[PlanItem], names: dict[str, str], t: Translator
) -> None:
    rows = [
        {"name": names[i.product_id], "days": store[i.product_id].n_censored,
         "observed": store[i.product_id].sales.mean(), "corrected": i.mean_demand,
         "change": 100 * (i.mean_demand / max(store[i.product_id].sales.mean(), 1e-9) - 1)}
        for i in items if store[i.product_id].n_censored
    ]
    if not rows:
        return
    number = st.column_config.NumberColumn
    with st.container(border=True):
        st.subheader(t("plan.hidden"))
        st.caption(t("plan.hidden.caption"))
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt=t("plan.hidden"), column_config={
            "name": t("app.product"), "days": number(t("plan.col.days")),
            "observed": number(t("plan.col.observed"), format="%.2f"),
            "corrected": number(t("plan.col.corrected"), format="%.2f"),
            "change": number(t("plan.col.change"), format="%.1f%%"),
        })


def render(
    store: dict[str, StoreProduct], names: dict[str, str], source: str, t: Translator
) -> None:
    """Form, results and downloads. ``source`` identifies the data: new data, new plan."""
    st.caption(t("plan.intro"))
    settings = _settings_form(store, names, source, t)
    if settings is not None:
        st.session_state["plan-result"] = _run(store, settings, t) | {"source": source}
    result = st.session_state.get("plan-result")
    if result is None or result["source"] != source:
        st.info(t("plan.prompt"), icon=":material/play_arrow:")
        return

    plan, policies = result["plan"], result["policies"]
    own, independent = policies.loc["optimized"], policies.loc["independent"]
    with st.container(border=True):
        st.subheader(t("plan.orders"))
        _verdict(plan, names, t)
        with st.container(horizontal=True):
            st.metric(t("plan.metric.spend"), t.money(plan.spend), border=True)
            st.metric(t("plan.metric.saving"), t.money(independent["spend"] - own["spend"]),
                      border=True, help=t("plan.metric.saving.help"))
            st.metric(t("plan.col.fill"), t.pct(own["fill_rate"]), border=True,
                      help=t("plan.col.fill.help"))
            st.metric(t("plan.col.saved"), t.money(own["margin_saved"]), border=True,
                      help=t("plan.metric.saved.help"))
        _orders_table(plan, names, t)
        st.download_button(
            t("plan.download"), plan_to_csv(plan, names, t), f"{t('file.plan')}.csv", "text/csv",
            icon=":material/table_view:", on_click="ignore", key="download-plan",
        )

    with st.container(border=True):
        st.subheader(t("plan.usage"))
        st.plotly_chart(
            resource_usage(plan, policies, t), key="usage", config={"displaylogo": False},
            alt=t("plan.usage.alt", spend=t.money(plan.spend)),
        )
        st.subheader(t("plan.compare"))
        _policies_table(policies, t)
        st.caption(t("plan.compare.caption"))

    with st.container(border=True):
        _excess(result, names, t)
    _corrections(store, result["items"], names, t)
