"""Plotly charts of the app. They return figures and never call Streamlit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.i18n import Translator
from src.optimizer import PurchasePlan
from src.planning import ENGLISH, Recommendation, StockProjection

# Colors that read well on light and dark backgrounds: the theme reported by Streamlit may
# not match what is on screen, so the charts do not depend on it.
SERIES, RISK, MUTED = "#257de0", "#dc3c3d", "#7a7a7a"
BAND, FAINT = "rgba(37,125,224,0.20)", "rgba(37,125,224,0.45)"
REFERENCE_LINE = dict(color=MUTED, width=1.5, dash="6px,4px")


def _layout(fig: go.Figure, height: int, t: Translator, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8),
        separators=".," if t.lang == "en" else ",.",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"), **kwargs,
    )
    return fig


def stock_fan(
    projection: StockProjection, rec: Recommendation, t: Translator = ENGLISH
) -> go.Figure:
    """P10-P90 fan of future stock with the reorder point marked."""
    x, p = projection.dates, projection.percentiles
    fig = go.Figure()
    fig.add_scatter(x=x, y=p[90], line=dict(width=0), hoverinfo="skip", showlegend=False,
                    legendgroup="band")
    fig.add_scatter(x=x, y=p[10], line=dict(width=0), fill="tonexty", fillcolor=BAND,
                    name=t("chart.band"), hoverinfo="skip", legendgroup="band")
    for i, path in enumerate(projection.examples.T):
        fig.add_scatter(x=x, y=path, line=dict(width=1, color=FAINT), hoverinfo="skip",
                        name=t("chart.examples"), legendgroup="examples",
                        showlegend=i == 0, visible="legendonly")
    fig.add_scatter(
        x=x, y=p[50], line=dict(width=2.5, color=SERIES), name=t("chart.median"),
        customdata=np.column_stack([p[10], p[90], 100 * projection.prob_empty]),
        hovertemplate=(
            "P90: %{customdata[1]:,.0f}<br>P50: %{y:,.0f}<br>P10: %{customdata[0]:,.0f}<br>"
            + t("chart.prob_empty") + ": %{customdata[2]:.1f}%<extra></extra>"
        ),
    )
    s = rec.metrics.reorder_point
    fig.add_scatter(x=x[[0, -1]], y=[s, s], mode="lines", line=REFERENCE_LINE, hoverinfo="skip",
                    name=f"{t('row.reorder_point')}: {t.num(s)}")
    fig.update_xaxes(
        title=None, showgrid=False, tickformat="%d %b" if t.lang == "en" else "%d/%m",
        hoverformat="%d %b %Y" if t.lang == "en" else "%d/%m/%Y",
    )
    fig.update_yaxes(title=t("chart.stock_axis"), rangemode="tozero")
    return _layout(fig, 420, t, hovermode="x unified")


def lead_time_demand(
    rec: Recommendation, threshold: int, threshold_name: str, t: Translator = ENGLISH
) -> go.Figure:
    """Simulated lead time demand distribution; whatever exceeds the threshold is red."""
    ltd = rec.lead_time_demand
    # The axis cuts the most extreme 0.1% so it does not squash the rest; the probability
    # does not.
    top = int(max(np.quantile(ltd, 0.999), threshold)) + 1
    width = max(1, int(np.ceil((top + 1) / 60)))
    # Edges aligned with the threshold: no bar mixes the safe and risk zones.
    first = (threshold + 1) % width - width
    edges = np.arange(first, top + width + 1, width)
    share = 100 * np.histogram(ltd, bins=edges - 0.5)[0] / len(ltd)
    low, high = np.maximum(edges[:-1], 0), edges[1:] - 1
    keep = high >= 0
    share, low, high = share[keep], low[keep], high[keep]
    centers = (edges[:-1][keep] + high) / 2
    text = [
        t.num(a) if a == b else t("chart.range", a=int(a), b=int(b)) for a, b in zip(low, high)
    ]
    risky = low > threshold

    fig = go.Figure()
    for mask, color, name in (
        (~risky, SERIES, t("chart.covered")),
        (risky, RISK, f"{t('chart.risk')}: {t.pct((ltd > threshold).mean())}"),
    ):
        fig.add_bar(
            x=centers[mask], y=share[mask], width=0.9 * width, name=name, showlegend=True,
            marker=dict(color=color, line=dict(width=0)), customdata=np.array(text)[mask],
            hovertemplate="%{customdata} " + t("unit.units") + ": %{y:.1f}%<extra></extra>",
        )
    fig.add_vline(
        x=threshold + 0.5, line=REFERENCE_LINE,
        annotation=dict(text=f"{threshold_name}: {t.num(threshold)}", font=dict(color=MUTED)),
        annotation_position="top right" if threshold < 0.7 * top else "top left",
    )
    model = t(f"model.{rec.metrics.demand_model}")
    fig.update_xaxes(title=t("chart.demand_axis", model=model), showgrid=False)
    fig.update_yaxes(title=t("chart.share_axis"), rangemode="tozero")
    return _layout(fig, 380, t, barmode="overlay", bargap=0)


def resource_usage(
    plan: PurchasePlan, policies: pd.DataFrame, t: Translator = ENGLISH
) -> go.Figure:
    """Money and space used by each policy, against their limits."""
    names = ["independent", "trimmed", "optimized"]  # bottom to top
    panels = [(t("plan.chart.budget"), policies.loc[names, "spend"], 0.0, plan.max_budget,
               lambda v: t.money(v))]
    volume = policies.loc[names, "volume_used"]
    if volume.max() > 0:
        panels.append((t("plan.chart.space"), volume - plan.volume_before, plan.volume_before,
                       plan.max_volume, lambda v: f"{t.num(v, 2)} m³"))
    fig = make_subplots(
        rows=len(panels), cols=1, subplot_titles=[p[0] for p in panels], vertical_spacing=0.24,
    )
    over_shown = False
    for row, (_, order, base, limit, show) in enumerate(panels, start=1):
        total = order + base
        # The figure goes with the name: next to the bar it would collide with the limit.
        labels = [f"{t(f'plan.policy.{n}')}: <b>{show(v)}</b>" for n, v in total.items()]
        over = total > (np.inf if limit is None else limit) + 1e-9
        if base:
            fig.add_bar(
                y=labels, x=[base] * len(names), orientation="h", row=row, col=1,
                marker_color="rgba(122,122,122,0.45)", name=t("plan.chart.stored"),
                hovertemplate=f"{t('plan.chart.stored')}: {show(base)}<extra></extra>",
            )
        for mask, color, name, legend in (
            (~over, SERIES, t("plan.chart.order"), row == 1),
            (over, RISK, t("plan.chart.over"), bool(over.any()) and not over_shown),
        ):
            mask = mask.to_numpy()
            if not mask.any() and not legend:
                continue
            fig.add_bar(
                y=np.array(labels)[mask], x=order[mask], orientation="h", row=row, col=1,
                marker_color=color, name=name, legendgroup=name, showlegend=legend,
                text=[show(v) for v in order[mask]], textposition="none",
                hovertemplate=t("plan.chart.order") + ": %{text}<extra></extra>",
            )
        over_shown |= bool(over.any())
        reach = max(total.max(), limit or 0, 1e-9)
        fig.update_xaxes(range=[0, 1.12 * reach], showgrid=False, tickformat=",", row=row, col=1)
        fig.update_yaxes(categoryorder="array", categoryarray=labels, row=row, col=1)
        if limit is not None:
            fig.add_vline(
                x=limit, line=REFERENCE_LINE, row=row, col=1, annotation_position="top",
                annotation=dict(text=f"{t('plan.chart.limit')}: {show(limit)}",
                                font=dict(color=MUTED)),
            )
    fig.update_annotations(selector=dict(xanchor="center", showarrow=False, yanchor="bottom"),
                           font_size=13)
    fig = _layout(fig, 90 + 200 * len(panels), t, barmode="stack", bargap=0.35)
    fig.update_layout(legend=dict(y=-0.12, yanchor="top"), margin=dict(t=48))
    # Panel titles at the left, away from the label of the limit.
    for annotation, _ in zip(fig.layout.annotations, panels):
        annotation.update(x=0, xanchor="left")
    return fig
