"""Layer between the engine and the interface: CSV uploads, recommendation and exports.

It does not depend on Streamlit, so it can be tested and reused on its own.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from dataclasses import dataclass, field
from html import escape

import numpy as np
import pandas as pd

from src.i18n import Notice, Translator
from src.simulation import (
    N_PATHS, DemandModel, LeadTimeModel, RiskMetrics, analyze_product, daily_series,
    economic_order_qty, make_scenarios, order_quantity, simulate_lead_time_demand,
    simulate_policy,
)

MAX_YEARS = 20
MIN_DAYS = 14
ENGLISH = Translator("en")

# --------------------------------------------------------------------------
# User CSV
# --------------------------------------------------------------------------

COLUMN_ALIASES = {
    "date": ("date", "data", "fecha"),
    "product_id": ("product", "product_id", "produto", "producto"),
    "units_sold": ("sales", "units_sold", "vendas", "ventas"),
}


class UploadError(ValueError):
    """Problem with the user's file; ``notice`` can be translated."""

    def __init__(self, key: str, **params):
        self.notice = Notice(key, **params)
        super().__init__(self.notice)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return text.strip().lower()


def parse_sales_upload(content: bytes) -> dict[str, pd.Series]:
    """Read a CSV with date, product and sales columns into one daily series per product.

    Accepts commas, semicolons or tabs, UTF-8 or Windows-1252 (Excel), dates as
    YYYY-MM-DD or DD/MM/YYYY and column names in English, Galician or Spanish.
    Raises ``UploadError`` with a message meant for the user.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252", errors="replace")
    if not text.strip():
        raise UploadError("csv.empty")
    header = text.lstrip().splitlines()[0]
    separator = max(";,\t", key=header.count)
    try:
        raw = pd.read_csv(
            io.StringIO(text), sep=separator, dtype=str, skipinitialspace=True,
            index_col=False, skip_blank_lines=False,
        )
    except (pd.errors.ParserError, csv.Error) as error:
        raise UploadError("csv.unreadable") from error

    columns = {_normalize(c): c for c in raw.columns}
    found = {
        target: next((columns[a] for a in aliases if a in columns), None)
        for target, aliases in COLUMN_ALIASES.items()
    }
    missing = tuple(target for target, column in found.items() if column is None)
    if missing:
        raise UploadError("csv.columns", columns=missing)
    df = pd.DataFrame({t: raw[c].str.strip() for t, c in found.items()}).replace("", np.nan)
    df = df.dropna(how="all")  # blank lines; the index keeps the original row number
    if df.empty:
        raise UploadError("csv.no_rows")

    def reject(mask: pd.Series, key: str) -> None:
        if mask.any():
            raise UploadError(key, row=int(mask.index[mask][0]) + 2)  # +1 header, +1 base 1

    reject(df.isna().any(axis=1), "csv.blank")
    iso = df["date"].str.match(r"\d{4}-")
    dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    dates[iso] = pd.to_datetime(df.loc[iso, "date"], format="ISO8601", errors="coerce")
    for pattern in ("%d/%m/%Y", "%d-%m-%Y"):
        pending = dates.isna() & ~iso
        dates[pending] = pd.to_datetime(df.loc[pending, "date"], format=pattern, errors="coerce")
    reject(dates.isna(), "csv.date")

    # "1.000" could be a thousand or one: better to ask than to be silently wrong.
    reject(df["units_sold"].str.fullmatch(r"-?\d{1,3}([.,]\d{3})+"), "csv.thousands")
    units = pd.to_numeric(df["units_sold"].str.replace(",", ".", regex=False), errors="coerce")
    reject(~np.isfinite(units), "csv.number")
    reject(units < 0, "csv.negative")
    reject(units != units.round(), "csv.integer")
    if (dates.max() - dates.min()).days > 366 * MAX_YEARS:
        raise UploadError("csv.span", years=MAX_YEARS)

    clean = pd.DataFrame({
        "date": dates.dt.normalize(), "product_id": df["product_id"],
        "units_sold": units.astype(np.int64),
    })
    series = daily_series(clean)
    if len(next(iter(series.values()))) < MIN_DAYS:
        raise UploadError("csv.short", days=MIN_DAYS)
    return series


# --------------------------------------------------------------------------
# Recommendation
# --------------------------------------------------------------------------

@dataclass
class Recommendation:
    """What to do today and what the policy costs."""

    product: str
    data_until: pd.Timestamp
    service_level: float
    metrics: RiskMetrics
    order_today: int
    eoq: int  # economic order quantity before applying the cover limit
    days_until_order: float | None  # estimate, if no order is due today
    unit_cost: float
    annual_holding_cost: float
    annual_lost_margin: float
    lead_time_demand: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def has_demand(self) -> bool:
        return self.metrics.mean_daily_demand > 0


def cap_to_coverage(quantity: int, mean_daily_demand: float, max_days: float | None) -> int:
    """Limit a lot to what sells in ``max_days`` days (at least 1 unit)."""
    if max_days is None:
        return quantity
    if max_days <= 0:
        raise ValueError("maximum days of cover must be > 0")
    return max(1, min(quantity, int(mean_daily_demand * max_days)))


def build_recommendation(
    product: str, data_until: pd.Timestamp, demand: DemandModel, lead_time: LeadTimeModel, *,
    unit_cost: float, markup: float, current_stock: int, service_level: float,
    order_cost: float, holding_rate: float, max_cover_days: float | None = None,
    n_paths: int = N_PATHS, seed: int = 0,
) -> Recommendation:
    """Full recommendation for today, assuming no orders are in transit.

    ``markup`` is the margin over cost (0.5 = sold at 1.5 times cost). It only values lost
    sales: the policy is set by the service level.
    """
    if markup < 0:
        raise ValueError("markup cannot be negative")
    mean = demand.mean
    eoq = economic_order_qty(mean * 365, order_cost, holding_rate * unit_cost)
    lot = cap_to_coverage(eoq, mean, max_cover_days)
    m = analyze_product(
        demand, lead_time, unit_cost=unit_cost, order_cost=order_cost, holding_rate=holding_rate,
        current_stock=current_stock, service_level=service_level, order_qty=lot,
        n_paths=n_paths, seed=seed,
    )
    has_demand = mean > 0
    order_today = int(order_quantity(current_stock, m.reorder_point, lot)) if has_demand else 0
    waiting = has_demand and order_today == 0

    warnings = list(m.warnings)
    if has_demand and max_cover_days is not None:
        # On average, a receipt leaves safety stock plus the lot on the shelf.
        cover = (max(m.safety_stock, 0) + lot) / mean
        if cover > max_cover_days:
            warnings.append(Notice("cover_exceeded", cover=round(cover), limit=max_cover_days))
    return Recommendation(
        product=product, data_until=pd.Timestamp(data_until), service_level=service_level,
        metrics=m, order_today=order_today, eoq=eoq,
        days_until_order=(current_stock - m.reorder_point) / mean if waiting else None,
        unit_cost=unit_cost,
        annual_holding_cost=m.capital_tied_up * holding_rate,
        annual_lost_margin=(1 - m.fill_rate) * mean * 365 * unit_cost * markup,
        lead_time_demand=(
            simulate_lead_time_demand(demand, lead_time, n_paths, seed)
            if has_demand else np.zeros(n_paths, dtype=np.int64)
        ),
        warnings=warnings,
    )


@dataclass
class StockProjection:
    """Simulated future stock, summarized by day."""

    dates: pd.DatetimeIndex
    percentiles: dict[int, np.ndarray]
    examples: np.ndarray  # (days, examples)
    prob_empty: np.ndarray  # probability of closing each day without stock


def project_stock(
    demand: DemandModel, lead_time: LeadTimeModel, rec: Recommendation,
    n_paths: int = N_PATHS, n_examples: int = 8, seed: int = 0,
) -> StockProjection:
    """Project stock from today on, following the recommended policy.

    Day 0 is the close of the last day with data: it has no demand, and today's order, if
    due, is already placed on it.
    """
    if not rec.has_demand:
        raise ValueError("without demand there is nothing to project")
    m = rec.metrics
    cycle = m.mean_lead_time + m.order_qty / m.mean_daily_demand + (rec.days_until_order or 0)
    horizon = int(np.clip(np.ceil(1.5 * cycle), 30, 180))
    scenarios = make_scenarios(
        demand, lead_time, horizon + 1, n_paths, seed + 2, warmup=0,
        start_weekday=rec.data_until.dayofweek,
    )
    scenarios.demand[0] = 0
    paths = simulate_policy(
        scenarios, m.reorder_point, m.order_qty, initial_stock=m.current_stock, record=True
    ).stock_paths
    levels = (10, 50, 90)
    return StockProjection(
        dates=pd.date_range(rec.data_until, periods=horizon + 1),
        percentiles=dict(zip(levels, np.percentile(paths, levels, axis=1))),
        examples=paths[:, :n_examples],
        prob_empty=(paths == 0).mean(axis=1),
    )


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------

def headline(rec: Recommendation, t: Translator = ENGLISH) -> str:
    """One-sentence recommendation."""
    if not rec.has_demand:
        return t("headline.none")
    if rec.order_today:
        return t("headline.order", n=rec.order_today)
    days = max(1, round(rec.days_until_order))
    return t("headline.wait_one") if days == 1 else t("headline.wait", n=days)


def summary_rows(
    rec: Recommendation, t: Translator = ENGLISH
) -> list[tuple[str, float | int | str, str]]:
    """(row key, value, unit key): the single source of every export."""
    m = rec.metrics
    return [
        ("order_today", rec.order_today, "units"),
        ("reorder_point", m.reorder_point, "units"),
        ("safety_stock", round(m.safety_stock, 1), "units"),
        ("capital", round(m.capital_tied_up, 2), "eur"),
        ("lot", m.order_qty, "units"),
        ("stock", m.current_stock, "units"),
        ("risk", round(100 * m.stockout_prob_current, 1), "pct"),
        ("target", round(100 * rec.service_level, 1), "pct"),
        ("service", round(100 * m.cycle_service_level, 1), "pct"),
        ("fill_rate", round(100 * m.fill_rate, 2), "pct"),
        ("holding", round(rec.annual_holding_cost, 2), "eur_year"),
        ("lost_margin", round(rec.annual_lost_margin, 2), "eur_year"),
        ("demand", round(m.mean_daily_demand, 2), "units_day"),
        ("lead_time", round(m.mean_lead_time, 1), "days"),
        ("model", t(f"model.{m.demand_model}"), "none"),
    ]


def safe_text(text: str) -> str:
    """A cell starting with = + - @ would run as a formula when opened in Excel."""
    return "'" + text if text[:1] in "=+-@" and text else text


def csv_bytes(df: pd.DataFrame, t: Translator) -> bytes:
    """CSV with the separators Excel expects in the language of ``t``."""
    decimal = "." if t.lang == "en" else ","
    df = df.apply(lambda column: column.map(
        lambda v: str(v).replace(".", decimal) if isinstance(v, float) else v
    ))
    return df.to_csv(index=False, sep="," if t.lang == "en" else ";").encode("utf-8-sig")


def to_csv(rec: Recommendation, t: Translator = ENGLISH) -> bytes:
    """CSV that Excel opens directly: semicolons and decimal commas in Galician and Spanish."""
    rows = [("product", safe_text(rec.product), "none"), ("data_until", f"{rec.data_until:%Y-%m-%d}", "none")]
    rows += summary_rows(rec, t)
    return csv_bytes(pd.DataFrame({
        t("csv_export.item"): [t(f"row.{key}") for key, _, _ in rows],
        t("csv_export.value"): pd.Series([value for _, value, _ in rows], dtype=object),
        t("csv_export.unit"): [t(f"unit.{unit}") for _, _, unit in rows],
    }), t)


def _display(value, unit: str, t: Translator) -> str:
    if isinstance(value, str):
        return value
    if unit == "eur":
        return t.money(value, 2)
    if unit == "pct":
        return t.pct(value / 100)
    if unit == "eur_year":
        return f"{t.money(value, 2)}{t('unit.eur_year')[1:]}"
    decimals = 0 if isinstance(value, int) else 2 if unit == "units_day" else 1
    return f"{t.num(value, decimals)} {t(f'unit.{unit}')}"


def to_html(rec: Recommendation, t: Translator = ENGLISH) -> bytes:
    """Self-contained page with no external resources, ready to print."""
    rows = [
        (escape(t(f"row.{key}")), escape(_display(value, unit, t)))
        for key, value, unit in summary_rows(rec, t)
    ]
    cards = "".join(f"<div><span>{label}</span><b>{value}</b></div>" for label, value in rows[:4])
    details = "".join(
        f"<tr><th scope='row'>{label}</th><td>{value}</td></tr>" for label, value in rows[4:]
    )
    notes = "".join(f"<li>{escape(t.notice(w))}.</li>" for w in rec.warnings)
    notes = f"<h2>{t('html.warnings')}</h2><ul>{notes}</ul>" if notes else ""
    return f"""<!DOCTYPE html>
<html lang="{t.lang}"><head><meta charset="utf-8">
<title>{t("html.title")}: {escape(rec.product)}</title>
<style>
@page {{ size: A4; margin: 18mm; }}
body {{ font: 15px/1.5 "Segoe UI", system-ui, sans-serif; color: #191919; max-width: 720px;
  margin: 32px auto; padding: 0 16px; }}
h1 {{ font-size: 26px; margin: 0; }} h2 {{ font-size: 17px; margin: 28px 0 8px; }}
p {{ color: #555; margin: 4px 0; }}
.action {{ font-size: 20px; font-weight: 600; color: #191919; border-left: 4px solid #2370cd;
  padding: 4px 0 4px 14px; margin: 22px 0; }}
.cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
.cards div {{ border: 1px solid #ddd; border-radius: 8px; padding: 12px 14px; break-inside: avoid; }}
.cards span {{ display: block; color: #555; }} .cards b {{ font-size: 21px; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ text-align: left; padding: 7px 0; border-bottom: 1px solid #e4e4e4; font-weight: 400; }}
td {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style></head><body>
<h1>{escape(rec.product)}</h1>
<p>{t("html.subtitle", date=t.date(rec.data_until))}</p>
<p class="action">{escape(headline(rec, t))}</p>
<div class="cards">{cards}</div>
<h2>{t("html.details")}</h2><table>{details}</table>
{notes}
<p style="margin-top:24px">{t("html.footer", n=len(rec.lead_time_demand))}</p>
</body></html>""".encode("utf-8")


def file_stem(product: str, t: Translator = ENGLISH) -> str:
    """Safe file name, without extension, for the exports."""
    slug = re.sub(r"[^a-z0-9]+", "-", _normalize(product)).strip("-")
    return f"{t('file.recommendation')}-{slug or 'product'}"
