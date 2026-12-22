"""Plotly charts of the app. They return figures and never call Streamlit."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.i18n import Translator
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
