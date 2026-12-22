"""Data contracts and cleaning of real-world CSV files.

Raw text goes in; a table that satisfies a strict pandera contract and a
``DataQualityReport`` come out. Rules:

* Only unusable files raise ``DataValidationError``. Bad rows are set aside, with the reason.
* Nothing is changed silently: every correction is counted in the report.
* A day whose value is unknown is left out, never recorded as 0 sales. Zeros are only filled
  in when the file is an export that skips days without sales.

Row numbers in the report are those of the original file, header included.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing.pandas import Series
from pydantic import BaseModel, ConfigDict, Field


class DataValidationError(ValueError):
    """The file as a whole cannot be used."""


# --------------------------------------------------------------------------
# Contracts
# --------------------------------------------------------------------------

class _Contract(pa.DataFrameModel):
    class Config:
        strict = True  # no unexpected columns
        coerce = False  # converting types here could hide errors: 1.5 units would become 1


class SalesSchema(_Contract):
    """Clean daily sales: one row per product and day."""

    date: Series[pd.Timestamp]
    product_id: Series[str] = pa.Field(str_length={"min_value": 1})
    units_sold: Series[np.int64] = pa.Field(ge=0)
    units_returned: Series[np.int64] = pa.Field(ge=0)
    closing_stock: Series[float] = pa.Field(ge=0, nullable=True)
    available_stock: Series[float] = pa.Field(ge=0, nullable=True)
    stockout_flag: Series[pd.BooleanDtype] = pa.Field(nullable=True)
    is_imputed: Series[bool]  # day without a row in the file, filled with 0 sales

    class Config:
        unique = ["product_id", "date"]

    @pa.check("date")
    def without_time(cls, dates: Series[pd.Timestamp]) -> Series[bool]:
        """Dates carry no time of day."""
        return dates == dates.dt.normalize()


class ProductSchema(_Contract):
    """Clean product master."""

    product_id: Series[str] = pa.Field(unique=True, str_length={"min_value": 1})
    name: Series[str] = pa.Field(str_length={"min_value": 1})
    unit_cost: Series[float] = pa.Field(gt=0)
    order_cost: Series[float] = pa.Field(ge=0)
    holding_rate: Series[float] = pa.Field(gt=0, le=5)
    current_stock: Series[np.int64] = pa.Field(ge=0)
    # Optional attributes for the multi-product plan; empty if the file does not give them.
    unit_price: Series[float] = pa.Field(gt=0, nullable=True)
    unit_volume: Series[float] = pa.Field(ge=0, nullable=True)  # cubic metres
    min_order_qty: Series[pd.Int64Dtype] = pa.Field(ge=1, nullable=True)
    order_multiple: Series[pd.Int64Dtype] = pa.Field(ge=1, nullable=True)  # units per box


class OrderSchema(_Contract):
    """Clean supplier orders; ``received_date`` is empty while in transit."""

    order_id: Series[str] = pa.Field(unique=True, str_length={"min_value": 1})
    product_id: Series[str] = pa.Field(str_length={"min_value": 1})
    order_date: Series[pd.Timestamp]
    received_date: Series[pd.Timestamp] = pa.Field(nullable=True)
    quantity: Series[pd.Int64Dtype] = pa.Field(gt=0, nullable=True)

    @pa.dataframe_check
    def received_after_ordered(cls, df: pd.DataFrame) -> pd.Series:
        """An order cannot arrive before it is placed."""
        return df["received_date"].isna() | (df["received_date"] >= df["order_date"])


def enforce_contract(df: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
    """Validate every rule at once; raise ``DataValidationError`` with a short summary."""
    try:
        return schema.validate(df, lazy=True)
    except (pa.errors.SchemaErrors, pa.errors.SchemaError) as error:
        cases = getattr(error, "failure_cases", None)
        detail = str(error)
        if isinstance(cases, pd.DataFrame):
            grouped = cases.fillna({"column": "table"}).groupby(["column", "check"], dropna=False)
            detail = "; ".join(f"{c}: {k} ({len(g)} cases)" for (c, k), g in grouped)
        raise DataValidationError(f"{schema.__name__} contract violated: {detail}") from error


# --------------------------------------------------------------------------
# Configuration and report
# --------------------------------------------------------------------------

class CleaningConfig(BaseModel):
    """Options of the cleaning pipeline; the defaults suit a daily store export."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day_first: bool | None = None  # None: inferred from the file
    min_date: date = date(2000, 1, 1)
    max_date: date | None = None  # None: today
    duplicates: Literal["auto", "last", "sum"] = "auto"
    missing_days: Literal["auto", "zero", "unknown"] = "auto"
    long_gap_days: int = Field(14, ge=2)  # store-wide gap that means a lost export
    return_window_days: int = Field(30, ge=1)
    outlier_method: Literal["mad", "iqr", "none"] = "mad"
    outlier_action: Literal["cap", "drop", "flag"] = "drop"
    outlier_threshold: float = Field(10.0, gt=0)  # robust standard deviations (or IQRs)
    default_order_cost: float = Field(30.0, ge=0)
    default_holding_rate: float = Field(0.25, gt=0)


Severity = Literal["info", "warning", "error"]
# Points lost when an issue affects 100% of the rows. Small shares matter: 1% of wrong
# values costs 3 points.
SEVERITY_WEIGHT: dict[str, float] = {"info": 0.0, "warning": 100.0, "error": 300.0}
MAX_PENALTY = 40.0  # per issue


class QualityIssue(BaseModel):
    """One kind of problem and how often it was found."""

    code: str
    severity: Severity
    count: int
    message: str
    rows: list[int] = []  # first affected rows of the file


class DataQualityReport(BaseModel):
    """Outcome of cleaning one file."""

    dataset: str
    source: str
    rows_read: int = 0
    rows_accepted: int = 0  # rows of the file that made it into the clean table
    rows_discarded: int = 0  # unusable values
    duplicates_removed: int = 0
    rows_clean: int = 0  # rows of the clean table, filled days included
    products: int = 0
    first_date: str | None = None
    last_date: str | None = None
    returns_units: int = 0
    outliers: int = 0
    missing_days_filled: int = 0
    missing_days_unknown: int = 0
    issues: list[QualityIssue] = []
    score: float = 100.0

    @property
    def grade(self) -> str:
        """Plain-language reading of the score."""
        return "good" if self.score >= 90 else "usable" if self.score >= 70 else "poor"

    def add(self, code: str, severity: Severity, count: int, message: str, rows=()) -> None:
        """Record an issue; nothing happens if ``count`` is 0."""
        if count:
            self.issues.append(QualityIssue(
                code=code, severity=severity, count=int(count), message=message,
                rows=[int(r) for r in list(rows)[:5]],
            ))

    def finish(self) -> DataQualityReport:
        """Compute the score: 100 minus a penalty per issue, by severity and share of rows."""
        base = max(self.rows_read, 1)
        lost = sum(
            min(MAX_PENALTY, SEVERITY_WEIGHT[i.severity] * i.count / base) for i in self.issues
        )
        self.score = round(max(0.0, 100.0 - lost), 1)
        return self

    def to_json(self) -> str:
        """Indented JSON; ``DataQualityReport.model_validate_json`` reads it back."""
        return self.model_dump_json(indent=2)

    def to_markdown(self) -> str:
        """Readable summary with one table of figures and one of issues."""
        figures = [
            ("Rows read", self.rows_read), ("Rows accepted", self.rows_accepted),
            ("Rows discarded", self.rows_discarded),
            ("Duplicates removed", self.duplicates_removed),
            ("Rows in the clean table", self.rows_clean), ("Products", self.products),
        ]
        if self.dataset == "sales":
            figures += [
                ("Period", f"{self.first_date} to {self.last_date}"),
                ("Units returned", self.returns_units), ("Outliers", self.outliers),
                ("Missing days filled with 0", self.missing_days_filled),
                ("Missing days left as unknown", self.missing_days_unknown),
            ]
        lines = [
            f"## Data quality: {self.dataset}", "",
            f"Source: `{self.source}`. Score: **{self.score:.1f} / 100** ({self.grade}).", "",
            "| Figure | Value |", "| --- | ---: |",
            *(f"| {name} | {value} |" for name, value in figures), "",
        ]
        if not self.issues:
            return "\n".join([*lines, "No issues found.", ""])
        lines += ["| Severity | Issue | Count | First rows |", "| --- | --- | ---: | --- |"]
        order = {"error": 0, "warning": 1, "info": 2}
        for i in sorted(self.issues, key=lambda issue: order[issue.severity]):
            rows = ", ".join(map(str, i.rows)) or "-"
            message = i.message.replace("|", "\\|")
            lines.append(f"| {i.severity} | {message} | {i.count} | {rows} |")
        return "\n".join([*lines, ""])


@dataclass
class CleaningResult:
    """Clean table, its report and the rows that were set aside."""

    data: pd.DataFrame
    report: DataQualityReport
    discarded: pd.DataFrame = field(default_factory=pd.DataFrame)  # raw text + row + reason


# --------------------------------------------------------------------------
# Reading and column names
# --------------------------------------------------------------------------

# Already normalized: no accents, lower case, single underscores.
SALES_ALIASES = {
    "date": ("date", "day", "sale_date", "fecha", "fecha_venta", "dia", "data", "data_venda"),
    "product_id": (
        "product_id", "product", "sku", "item", "item_id", "product_code", "producto",
        "id_producto", "codigo", "codigo_producto", "cod_producto", "articulo", "referencia",
        "produto", "id_produto", "codigo_produto", "cod_produto", "artigo",
    ),
    "units_sold": (
        "units_sold", "sales", "units", "quantity", "qty", "qty_sold", "quantity_sold",
        "ventas", "unidades", "unidades_vendidas", "cantidad", "uds", "vendas", "cantidade",
    ),
    "closing_stock": (
        "closing_stock", "stock", "ending_stock", "end_stock", "stock_on_hand", "on_hand",
        "stock_final", "stock_cierre", "existencias", "stock_peche", "existencias_finais",
    ),
    "available_stock": (
        "available_stock", "available", "opening_stock", "stock_disponible", "stock_inicial",
        "disponible", "stock_dispoñible", "stock_disponible_dia", "dispoñible",
    ),
    "stockout_flag": (
        "stockout_flag", "stockout", "out_of_stock", "rotura", "rotura_stock", "sin_stock",
        "sen_stock", "agotado", "esgotado",
    ),
    "transaction_id": (
        "transaction_id", "ticket", "ticket_id", "receipt", "receipt_id", "invoice",
        "id_ticket", "num_ticket", "factura", "tique",
    ),
}
PRODUCT_ALIASES = {
    "product_id": SALES_ALIASES["product_id"],
    "name": (
        "name", "product_name", "description", "nombre", "descripcion", "nombre_producto",
        "nome", "descricion", "nome_produto",
    ),
    "unit_cost": (
        "unit_cost", "cost", "purchase_price", "coste", "coste_unitario", "precio_compra",
        "custo", "custo_unitario", "prezo_compra",
    ),
    "order_cost": ("order_cost", "ordering_cost", "coste_pedido", "custo_pedido"),
    "holding_rate": (
        "holding_rate", "holding_cost_rate", "tasa_almacenamiento", "taxa_almacenamento",
    ),
    "current_stock": (
        "current_stock", "stock", "stock_on_hand", "on_hand", "stock_actual", "existencias",
    ),
    "unit_price": (
        "unit_price", "price", "sale_price", "selling_price", "precio", "precio_venta", "pvp",
        "prezo", "prezo_venda",
    ),
    "unit_volume": (
        "unit_volume", "unit_volume_m3", "volume_m3", "volume", "volumen", "volumen_m3",
        "volumen_unitario", "volume_unitario",
    ),
    "min_order_qty": (
        "min_order_qty", "moq", "minimum_order", "min_order", "pedido_minimo",
        "cantidad_minima", "cantidade_minima",
    ),
    "order_multiple": (
        "order_multiple", "pack_size", "case_size", "units_per_box", "box_size",
        "unidades_caja", "unidades_por_caja", "unidades_caixa", "unidades_por_caixa", "multiplo",
    ),
}
ORDER_ALIASES = {
    "order_id": (
        "order_id", "po", "po_number", "purchase_order", "id_pedido", "num_pedido", "pedido",
    ),
    "product_id": SALES_ALIASES["product_id"],
    "order_date": (
        "order_date", "ordered", "ordered_date", "fecha_pedido", "data_pedido",
    ),
    "received_date": (
        "received_date", "receipt_date", "delivery_date", "received", "fecha_recepcion",
        "fecha_entrega", "data_recepcion", "data_entrega",
    ),
    "lead_time_days": (
        "lead_time_days", "lead_time", "plazo", "plazo_entrega", "plazo_dias", "prazo",
        "prazo_entrega", "prazo_dias",
    ),
    "quantity": ("quantity", "qty", "units", "cantidad", "unidades", "cantidade"),
}
MISSING_MARKS = ("", "-", "--", "na", "n/a", "nan", "null", "none", "nat", "s/d", "#n/a", "?")


def normalize_name(text: object) -> str:
    """``" Código  Producto (*) "`` -> ``"codigo_producto"``."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")


def read_raw_csv(source: str | Path | bytes) -> pd.DataFrame:
    """Read any reasonable CSV as text, keeping file line numbers in the index.

    Copes with UTF-8, UTF-16 and Windows-1252, with commas, semicolons, tabs or bars, and
    with title lines above the header. Rows with too many cells keep the first ones.
    """
    content = source if isinstance(source, bytes) else Path(source).read_bytes()
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = content.decode("utf-16", errors="replace")
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("cp1252", errors="replace")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not any(line.strip() for line in lines):
        raise DataValidationError("The file is empty")

    known = {
        normalize_name(alias)
        for table in (SALES_ALIASES, PRODUCT_ALIASES, ORDER_ALIASES)
        for aliases in table.values() for alias in aliases
    }

    def score(line: str, separator: str) -> int:
        return sum(normalize_name(cell) in known for cell in line.split(separator))

    options = [(score(line, s), -i, s) for i, line in enumerate(lines[:20]) for s in ",;\t|"]
    best, position, separator = max(options, key=lambda option: option[:2])
    if best == 0:  # let the caller report which columns are missing
        position = -next(i for i, line in enumerate(lines) if line.strip())
        separator = max(",;\t|", key=lines[-position].count)
    first = -position

    rows, numbers = [], []
    reader = csv.reader(io.StringIO("\n".join(lines[first:])), delimiter=separator,
                        skipinitialspace=True)
    try:
        for row in reader:
            rows.append(row)
            numbers.append(first + reader.line_num)
    except csv.Error as error:
        raise DataValidationError(f"The file cannot be read as CSV: {error}") from error
    header = [cell.strip() for cell in rows[0]]
    width = len(header)
    table = [(row + [""] * width)[:width] for row in rows[1:]]
    return pd.DataFrame(table, columns=header, index=numbers[1:], dtype=object)


def _standard_columns(
    raw: pd.DataFrame, aliases: dict[str, tuple[str, ...]], required: tuple[str, ...],
    report: DataQualityReport,
) -> pd.DataFrame:
    """Rename known columns, drop the rest and turn missing-value marks into NaN."""
    names = [normalize_name(c) for c in raw.columns]
    columns, used = {}, set()
    for target, options in aliases.items():
        for option in map(normalize_name, options):  # in order of preference
            if option in names and names.index(option) not in used:
                used.add(names.index(option))
                columns[target] = raw.iloc[:, names.index(option)]
                break
    missing = [c for c in required if c not in columns]
    if missing:
        raise DataValidationError(
            f"Missing columns: {', '.join(missing)}. Found: {', '.join(map(str, raw.columns))}"
        )
    extra = [str(c) for i, c in enumerate(raw.columns) if i not in used and str(c).strip()]
    report.add("unused_columns", "info", len(extra), f"Columns not used: {', '.join(extra)}")

    df = pd.DataFrame(columns).astype("string").apply(lambda c: c.str.strip())
    df = df.mask(df.apply(lambda c: c.str.lower().isin(MISSING_MARKS).fillna(False)))
    return df.dropna(how="all")  # blank lines are not data


# --------------------------------------------------------------------------
# Parsing of cells
# --------------------------------------------------------------------------

def parse_dates(
    text: pd.Series, day_first: bool | None = None
) -> tuple[pd.Series, bool | None]:
    """Parse mixed date formats; return the dates (NaT if invalid) and the order used.

    Accepts ISO dates (with or without time), day-first and month-first dates with ``/``,
    ``-`` or ``.``, two-digit years and Excel serial numbers. With ``day_first=None`` the
    order comes from the dates that admit only one reading, by majority; day-first if there
    are none. The order is ``None`` when no date depended on it.
    """
    text = text.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    # A trailing time of day is irrelevant for daily data.
    text = text.str.replace(r"[T ]+\d{1,2}:\d{2}.*$", "", regex=True)

    def assign(parts: pd.DataFrame, order: tuple[int, int, int]) -> None:
        year = pd.to_numeric(parts[order[0]])
        frame = pd.DataFrame({
            "year": year.where(year >= 100, year + 2000), "month": pd.to_numeric(parts[order[1]]),
            "day": pd.to_numeric(parts[order[2]]),
        })
        out.loc[parts.index] = pd.to_datetime(frame, errors="coerce")

    iso = text.str.extract(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$").dropna()
    if len(iso):
        assign(iso, (0, 1, 2))
    compact = text.str.extract(r"^(20\d{2})(\d{2})(\d{2})$").dropna()
    if len(compact):
        assign(compact, (0, 1, 2))
    serial = text[text.str.fullmatch(r"[2-6]\d{4}(\.0+)?").fillna(False).astype(bool)]
    if len(serial):  # days since 1899-12-30, as Excel stores them
        days = pd.to_numeric(serial).astype(float)
        out.loc[serial.index] = pd.Timestamp("1899-12-30") + pd.to_timedelta(days, unit="D")

    local = text.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})$").dropna()
    used = None
    if len(local):
        first, second = pd.to_numeric(local[0]), pd.to_numeric(local[1])
        used = day_first
        if used is None:
            used = bool((first > 12).sum() >= (second > 12).sum())
        assign(local, (2, 1, 0) if used else (2, 0, 1))
    return out, used


_NUMBER = re.compile(r"[-+]?\d+(\.\d+)?")


def parse_number(text: object, thousands: bool = True) -> float:
    """Parse a number written by hand or by a spreadsheet; NaN if it is not clear.

    Understands decimal commas, both thousands styles, currency and unit suffixes,
    ``(3)`` and ``3-`` as negatives. With ``thousands``, ``1.234`` and ``1,234`` are
    ambiguous (one or a thousand) and return NaN; otherwise they are read as decimals.
    """
    if text is None or text is pd.NA or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    s = str(text).strip().replace("\u2212", "-").replace("\u00a0", " ")
    s = re.sub(r"^(€|\$|eur)\s*|\s*(€|\$|eur|units?|uds?\.?|unidades|u)$", "", s, flags=re.I)
    if re.fullmatch(r"\(.+\)", s) or re.fullmatch(r"[\d.,]+-", s):
        s = "-" + s.strip("()-")
    s = re.sub(r"(?<=\d)[ '](?=\d{3}\b)", "", s)
    if "," in s and "." in s:
        decimal = max(",.", key=s.rfind)
        s = s.replace("." if decimal == "," else ",", "").replace(",", ".")
    elif re.fullmatch(r"[-+]?\d{1,3}([.,]\d{3}){2,}", s):
        s = re.sub(r"[.,]", "", s)
    elif thousands and re.fullmatch(r"[-+]?[1-9]\d{0,2}[.,]\d{3}", s):
        return np.nan
    else:
        s = s.replace(",", ".")
    return float(s) if _NUMBER.fullmatch(s) else np.nan


def _numbers(text: pd.Series, thousands: bool = True) -> pd.Series:
    return text.map(lambda v: parse_number(v, thousands), na_action=None).astype(float)


def _parse_flags(text: pd.Series) -> pd.Series:
    yes, no = {"1", "true", "yes", "y", "si", "s", "x"}, {"0", "false", "no", "n", "non"}
    plain = text.map(normalize_name, na_action="ignore")
    return plain.map(lambda v: True if v in yes else False if v in no else pd.NA,
                     na_action="ignore").astype("boolean")


def _clean_ids(ids: pd.Series) -> pd.Series:
    """Collapse spaces and unify case variants of an identifier into the most common one."""
    ids = ids.str.replace(r"\s+", " ", regex=True)
    key = ids.str.casefold()
    common = ids.groupby(key).agg(lambda v: v.value_counts().index[0])
    return key.map(common).astype(object)


class _Rows:
    """Rows still in play, plus a log of the ones set aside."""

    def __init__(self, raw: pd.DataFrame, df: pd.DataFrame, report: DataQualityReport):
        self.raw, self.df, self.report = raw, df, report
        self.log: list[pd.DataFrame] = []
        report.rows_read = len(df)

    def discard(self, mask: pd.Series, code: str, message: str) -> pd.DataFrame:
        """Set aside the rows in ``mask`` and return them."""
        bad = self.df[mask.astype(bool)]
        self.report.add(code, "error", len(bad), message, bad.index)
        self.report.rows_discarded += len(bad)
        self.log.append(self.raw.loc[bad.index].assign(row=bad.index, reason=code))
        self.df = self.df.drop(index=bad.index)
        return bad

    @property
    def discarded(self) -> pd.DataFrame:
        found = [part for part in self.log if len(part)]
        return pd.concat(found, ignore_index=True) if found else pd.DataFrame()


def _load(source, name: str | None) -> tuple[pd.DataFrame, str]:
    if isinstance(source, pd.DataFrame):
        # Whole numbers stay "12" instead of "12.0" when the column has gaps.
        text = source.reset_index(drop=True).astype(object).map(
            lambda v: None if pd.isna(v)
            else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        )
        text.index += 2
        return text, name or "table"
    return read_raw_csv(source), name or ("upload" if isinstance(source, bytes) else str(source))


# --------------------------------------------------------------------------
# Sales
# --------------------------------------------------------------------------

def _split_returns(rows: _Rows, config: CleaningConfig) -> pd.DataFrame:
    """Set returns apart from input errors among the negative quantities.

    A return is plausible if the product had sold at least that many units in the previous
    ``return_window_days`` (net of earlier returns). Anything else is an error.
    """
    df = rows.df
    negative = df[df["units_sold"] < 0].sort_values("date", kind="stable")
    window = pd.Timedelta(days=config.return_window_days)
    impossible = []
    for pid, returns in negative.groupby("product_id"):
        sold = df[(df["product_id"] == pid) & (df["units_sold"] > 0)]
        accepted: list[tuple[pd.Timestamp, float]] = []
        for row, date, units in returns[["date", "units_sold"]].itertuples():
            recent = sold.loc[(sold["date"] <= date) & (sold["date"] >= date - window)]
            earlier = sum(u for d, u in accepted if d >= date - window)
            if -units <= recent["units_sold"].sum() - earlier:
                accepted.append((date, -units))
            else:
                impossible.append(row)
    rows.discard(
        pd.Series(rows.df.index.isin(impossible), index=rows.df.index), "impossible_return",
        "Negative quantity larger than recent sales: input error",
    )
    negative = rows.df["units_sold"] < 0
    returns = rows.df[negative]
    rows.df = rows.df[~negative]
    units = int(-returns["units_sold"].sum())
    rows.report.returns_units = units
    rows.report.add("returns", "info", len(returns),
                    f"Returns kept apart from sales ({units} units)", returns.index)
    return returns


def _merge_duplicates(rows: _Rows, config: CleaningConfig) -> pd.DataFrame:
    """Leave one row per product and day."""
    df, report, key = rows.df, rows.report, ["product_id", "date"]
    if "transaction_id" in df:
        repeated = df["transaction_id"].notna() & df.duplicated(
            ["transaction_id", *key, "units_sold"]
        )
        mode = "sum" if config.duplicates == "auto" else config.duplicates
    else:
        # Many days with several rows: the file lists single sales, and two equal rows are
        # two customers. Otherwise it is a daily file and equal rows are copies.
        several = df.groupby(key).size().gt(1).mean() if len(df) else 0.0
        by_sale = several > 0.2 and not df.duplicated().sum() > 0.8 * df.duplicated(key).sum()
        mode = config.duplicates
        if mode == "auto":
            mode = "sum" if by_sale else "last"
        columns = [c for c in df.columns if c != "transaction_id"]
        repeated = df.duplicated(columns) if mode == "last" else pd.Series(False, index=df.index)
    report.add("exact_duplicates", "warning", repeated.sum(), "Repeated rows removed",
               df.index[repeated])
    report.duplicates_removed += int(repeated.sum())
    df = df[~repeated]

    conflict = df.duplicated(key, keep="last")
    if mode == "last":
        report.add("conflicting_duplicates", "warning", conflict.sum(),
                   "Different rows for the same product and day: the last one is kept",
                   df.index[conflict])
        report.duplicates_removed += int(conflict.sum())
        return df[~conflict]
    report.add("rows_added_up", "info", conflict.sum(),
               "Several sales of the same product and day added up", df.index[conflict])
    how = {"units_sold": "sum", "closing_stock": "last", "available_stock": "max",
           "stockout_flag": "max"}
    return df.groupby(key, as_index=False).agg({c: f for c, f in how.items() if c in df})


def _outlier_limit(units: pd.Series, config: CleaningConfig) -> float:
    """Largest credible daily sale of one product, from its days with sales."""
    sold = units[units > 0]
    if len(sold) < 10:
        return np.inf
    q1, median, q3 = sold.quantile([0.25, 0.5, 0.75])
    floor = max(np.sqrt(median), 1.0)  # Poisson noise: the MAD of slow movers is often 0
    if config.outlier_method == "iqr":
        return q3 + config.outlier_threshold * max(q3 - q1, floor)
    mad = 1.4826 * (sold - median).abs().median()
    return median + config.outlier_threshold * max(mad, floor)


def _treat_outliers(df: pd.DataFrame, config: CleaningConfig, report: DataQualityReport,
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the table after the outlier policy, and the rows that were dropped."""
    if config.outlier_method == "none" or df.empty:
        return df, df.iloc[:0]
    limit = df.groupby("product_id")["units_sold"].transform(_outlier_limit, config=config)
    extreme = df["units_sold"] > limit
    report.outliers = int(extreme.sum())
    action = {"cap": "lowered to the largest credible value", "drop": "discarded, day unknown",
              "flag": "kept as they are"}[config.outlier_action]
    found = ", ".join(
        f"{r.product_id} {r.date:%Y-%m-%d}: {r.units_sold:.0f}"
        for r in df[extreme].head(5).itertuples()
    )
    report.add("outliers", "warning", report.outliers, f"Extreme sales {action} ({found})")
    if config.outlier_action == "drop":
        return df[~extreme], df[extreme]
    if config.outlier_action == "cap":
        df = df.assign(units_sold=df["units_sold"].where(~extreme, np.floor(limit)))
    return df, df.iloc[:0]


def _fill_missing_days(
    df: pd.DataFrame, unknown: set[tuple[str, pd.Timestamp]], config: CleaningConfig,
    report: DataQualityReport,
) -> pd.DataFrame:
    """Add the days without a row that really mean 0 sales; count the rest as unknown."""
    calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    mode = config.missing_days
    if mode == "auto":  # a file that writes zeros has no reason to skip a day
        mode = "unknown" if (df["units_sold"] == 0).any() else "zero"

    open_days = pd.DatetimeIndex(df["date"].unique()).sort_values()
    lost = pd.DatetimeIndex([])  # store-wide gaps: a missing export rather than no sales
    for start, stop in zip(open_days[:-1], open_days[1:]):
        if (stop - start).days > config.long_gap_days:
            lost = lost.append(pd.date_range(start, stop, inclusive="neither"))
    report.add("long_gaps", "warning", len(lost),
               f"Days inside gaps of more than {config.long_gap_days} days without any sale "
               "in the store: treated as unknown")

    parts, late, n_unknown = [df.assign(is_imputed=False)], [], 0
    for pid, rows in df.groupby("product_id"):
        seen = pd.DatetimeIndex(rows["date"]).sort_values()
        start = calendar[0]
        lead_in = (seen[0] - start).days
        longest = int(pd.Series(seen).diff().dt.days.max()) if len(seen) > 1 else 0
        if lead_in >= 30 and lead_in > 3 * longest:  # launched later: no zeros before it
            start = seen[0]
            late.append(str(pid))
        absent = calendar[calendar >= start].difference(seen)
        bad = [d for d in absent if (pid, d) in unknown]
        fill = absent.difference(lost).difference(pd.DatetimeIndex(bad))
        if mode == "unknown":
            fill = fill[:0]
        n_unknown += len(absent) - len(fill)
        if len(fill):
            zeros = pd.DataFrame({"product_id": pid, "date": fill, "units_sold": 0.0,
                                  "is_imputed": True})
            if "closing_stock" in rows:
                # Without sales the shelf does not change: an empty one stays empty.
                stock = rows.set_index("date")["closing_stock"].sort_index()
                before = stock.reindex(fill, method="ffill").to_numpy()
                zeros["closing_stock"] = np.where(before == 0, 0.0, np.nan)
            parts.append(zeros)
    report.add("late_products", "info", len(late),
               f"Products that start later than the file: {', '.join(late[:5])}")
    report.missing_days_filled = sum(len(p) for p in parts[1:])
    report.missing_days_unknown = n_unknown
    report.add("days_filled", "info", report.missing_days_filled,
               "Days without a row filled with 0 sales")
    report.add("days_unknown", "warning", n_unknown,
               "Days without a usable value, left out instead of counted as 0 sales")
    return pd.concat(parts, ignore_index=True)


def clean_sales(
    source, config: CleaningConfig | None = None, name: str | None = None
) -> CleaningResult:
    """Clean daily or per-ticket sales. ``source``: path, bytes or DataFrame."""
    config = config or CleaningConfig()
    raw, name = _load(source, name)
    report = DataQualityReport(dataset="sales", source=name)
    df = _standard_columns(raw, SALES_ALIASES, ("date", "product_id", "units_sold"), report)
    if df.empty:
        raise DataValidationError("The file has no data rows")
    rows = _Rows(raw, df, report)

    # Dates and identifiers first: a row with a bad quantity still tells which day is unknown.
    dates, order = parse_dates(df["date"], config.day_first)
    if order is False and config.day_first is None:
        report.add("month_first", "info", 1, "Dates read as month/day/year")
    blank = df["product_id"].isna()
    rows.df = df.assign(date=dates, product_id=_clean_ids(df["product_id"].fillna("?")))
    rows.discard(blank, "missing_product", "Rows without a product")
    rows.discard(rows.df["date"].isna(), "invalid_date", "Missing or impossible dates")
    last = pd.Timestamp(config.max_date) if config.max_date else pd.Timestamp.now()
    inside = rows.df["date"].between(pd.Timestamp(config.min_date), last.normalize())
    rows.discard(~inside, "date_out_of_range",
                 f"Dates before {pd.Timestamp(config.min_date):%Y-%m-%d} or in the future")

    rows.df = rows.df.assign(units_sold=_numbers(rows.df["units_sold"]))
    bad = rows.discard(
        rows.df["units_sold"].isna() | (rows.df["units_sold"] % 1 != 0), "invalid_quantity",
        "Quantities that are missing, not a whole number or ambiguous (1.234)",
    )
    for column in ("closing_stock", "available_stock"):
        if column in rows.df:
            text = rows.df[column]
            stock = _numbers(text)
            wrong = text.notna() & ~(stock >= 0)
            report.add(f"invalid_{column}", "warning", wrong.sum(),
                       f"Unreadable or negative {column}, treated as unknown", df.index[:0])
            rows.df = rows.df.assign(**{column: stock.where(stock >= 0)})
    if "stockout_flag" in rows.df:
        rows.df = rows.df.assign(stockout_flag=_parse_flags(rows.df["stockout_flag"]))

    returns = _split_returns(rows, config)
    n_before = len(rows.df)
    daily = _merge_duplicates(rows, config)
    report.rows_accepted = n_before + len(returns) - report.duplicates_removed
    daily, dropped = _treat_outliers(daily, config, report)
    if daily.empty:
        raise DataValidationError("No usable rows are left after cleaning")

    unknown = set(zip(bad["product_id"], bad["date"])) | set(
        zip(dropped["product_id"], dropped["date"])
    )
    clean = _fill_missing_days(daily, unknown, config, report)
    if len(returns):
        back = (-returns["units_sold"]).groupby([returns["product_id"], returns["date"]]).sum()
        clean = clean.merge(back.rename("units_returned").reset_index(), "left",
                            ["product_id", "date"])
    for column, default in (("units_returned", 0), ("closing_stock", np.nan),
                            ("available_stock", np.nan), ("stockout_flag", pd.NA)):
        if column not in clean:
            clean[column] = default
    clean["units_returned"] = clean["units_returned"].fillna(0)
    clean["stockout_flag"] = clean["stockout_flag"].astype("boolean")
    clean = clean.astype({"units_sold": np.int64, "units_returned": np.int64,
                          "closing_stock": float, "available_stock": float})
    clean = clean[list(SalesSchema.to_schema().columns)]
    clean = clean.sort_values(["product_id", "date"], ignore_index=True)
    clean = enforce_contract(clean, SalesSchema)

    report.rows_clean = len(clean)
    report.products = clean["product_id"].nunique()
    report.first_date, report.last_date = (
        f"{d:%Y-%m-%d}" for d in (clean["date"].min(), clean["date"].max())
    )
    return CleaningResult(clean, report.finish(), rows.discarded)


# --------------------------------------------------------------------------
# Products and orders
# --------------------------------------------------------------------------

def clean_products(
    source, config: CleaningConfig | None = None, name: str | None = None
) -> CleaningResult:
    """Clean the product master; optional costs get the defaults of ``config``."""
    config = config or CleaningConfig()
    raw, name = _load(source, name)
    report = DataQualityReport(dataset="products", source=name)
    df = _standard_columns(raw, PRODUCT_ALIASES, ("product_id", "unit_cost"), report)
    if df.empty:
        raise DataValidationError("The file has no data rows")
    rows = _Rows(raw, df, report)
    rows.df = df.assign(product_id=_clean_ids(df["product_id"].fillna("?")),
                        unit_cost=_numbers(df["unit_cost"], thousands=False))
    rows.discard(df["product_id"].isna(), "missing_product", "Rows without a product")
    rows.discard(~(rows.df["unit_cost"] > 0), "invalid_cost", "Unit cost missing or not positive")

    clean = rows.df.copy()
    defaults = (("order_cost", config.default_order_cost, 0.0),
                ("holding_rate", config.default_holding_rate, 1e-9), ("current_stock", 0, 0.0))
    for column, default, minimum in defaults:
        values = (
            _numbers(clean[column], thousands=column == "current_stock")
            if column in clean else pd.Series(np.nan, index=clean.index)
        )
        if column == "holding_rate":  # 25 or "25%" mean 0.25
            values = values.where(~(values > 5), values / 100)
        missing = ~(values >= minimum)
        severity = "warning" if column == "current_stock" else "info"
        report.add(f"default_{column}", severity, missing.sum(),
                   f"Missing or invalid {column}: {default} assumed", clean.index[missing])
        clean[column] = values.mask(missing, default).astype(float)
    clean["current_stock"] = np.floor(clean["current_stock"]).astype(np.int64)
    for column in ("unit_price", "unit_volume", "min_order_qty", "order_multiple"):
        whole = column in ("min_order_qty", "order_multiple")
        text = clean[column] if column in clean else pd.Series(pd.NA, index=clean.index)
        values = _numbers(text, thousands=whole)
        valid = values >= 0 if column == "unit_volume" else values > 0
        if whole:
            valid &= values % 1 == 0
        wrong = text.notna() & ~valid
        report.add(f"invalid_{column}", "warning", wrong.sum(),
                   f"Invalid {column}, ignored", clean.index[wrong])
        clean[column] = values.where(valid).astype("Int64" if whole else float)
    names = clean["name"] if "name" in clean else pd.Series(pd.NA, index=clean.index)
    clean["name"] = names.astype(object).where(names.notna(), clean["product_id"]).astype(str)

    repeated = clean.duplicated("product_id", keep="last")
    report.add("repeated_products", "warning", repeated.sum(),
               "Products listed more than once: the last row is kept", clean.index[repeated])
    report.duplicates_removed = int(repeated.sum())
    clean = clean[~repeated]
    if clean.empty:
        raise DataValidationError("No usable rows are left after cleaning")
    clean = clean[list(ProductSchema.to_schema().columns)]
    clean = enforce_contract(
        clean.sort_values("product_id", ignore_index=True), ProductSchema
    )
    report.rows_accepted = report.rows_clean = report.products = len(clean)
    return CleaningResult(clean, report.finish(), rows.discarded)


def clean_orders(
    source, config: CleaningConfig | None = None, name: str | None = None
) -> CleaningResult:
    """Clean the supplier order history; orders without a receipt are still in transit.

    Files without ``order_id`` get a stable one (product, date and position among equal
    orders), so loading the same file twice gives the same identifiers.
    """
    config = config or CleaningConfig()
    raw, name = _load(source, name)
    report = DataQualityReport(dataset="orders", source=name)
    df = _standard_columns(raw, ORDER_ALIASES, ("product_id", "order_date"), report)
    if df.empty:
        raise DataValidationError("The file has no data rows")
    if "received_date" not in df and "lead_time_days" not in df:
        raise DataValidationError("Missing columns: received_date or lead_time_days")
    for column in ("received_date", "lead_time_days"):
        if column not in df:
            df[column] = pd.Series(pd.NA, index=df.index, dtype="string")

    rows = _Rows(raw, df, report)
    # Both columns come from the same system: infer day/month order from them together.
    _, order = parse_dates(pd.concat([df["order_date"], df["received_date"]], ignore_index=True),
                           config.day_first)
    ordered, received = (parse_dates(df[c], order)[0] for c in ("order_date", "received_date"))
    days = _numbers(df["lead_time_days"])
    unreadable = df["received_date"].notna() & received.isna()
    rows.df = df.assign(
        product_id=_clean_ids(df["product_id"].fillna("?")), order_date=ordered,
        received_date=received.fillna(ordered + pd.to_timedelta(days, unit="D")),
        days=days, unreadable=unreadable,
    )
    rows.discard(df["product_id"].isna(), "missing_product", "Rows without a product")
    rows.discard(rows.df["order_date"].isna(), "invalid_date", "Missing or impossible order dates")
    rows.discard(rows.df["unreadable"] & rows.df["received_date"].isna(), "invalid_receipt",
                 "Receipt dates that cannot be read")
    rows.discard(rows.df["received_date"] < rows.df["order_date"], "received_before_ordered",
                 "Orders received before they were placed")

    clean = rows.df.copy()
    elapsed = (clean["received_date"] - clean["order_date"]).dt.days
    differs = clean["days"].notna() & elapsed.notna() & (elapsed != clean["days"])
    report.add("inconsistent_lead_time", "warning", differs.sum(),
               "Lead time does not match the dates: the dates are used", clean.index[differs])
    quantity = _numbers(clean["quantity"]) if "quantity" in clean else pd.Series(
        np.nan, index=clean.index)
    clean["quantity"] = quantity.where((quantity > 0) & (quantity % 1 == 0)).astype("Int64")

    position = clean.groupby(["product_id", "order_date"]).cumcount() + 1
    made_up = (clean["product_id"] + "-" + clean["order_date"].dt.strftime("%Y%m%d") + "-"
               + position.astype(str))
    given = clean["order_id"] if "order_id" in clean else pd.Series(pd.NA, index=clean.index)
    clean["order_id"] = given.astype(object).where(given.notna(), made_up).astype(str)
    repeated = clean.duplicated("order_id", keep="last")
    report.add("repeated_orders", "warning", repeated.sum(),
               "Orders listed more than once: the last row is kept", clean.index[repeated])
    report.duplicates_removed = int(repeated.sum())
    clean = clean[~repeated]
    if clean.empty:
        raise DataValidationError("No usable rows are left after cleaning")
    report.add("in_transit", "info", clean["received_date"].isna().sum(), "Orders in transit")
    unknown = clean["received_date"].isna() & clean["quantity"].isna()
    report.add("in_transit_without_quantity", "warning", unknown.sum(),
               "Orders in transit without a quantity: they cannot be counted as incoming stock",
               clean.index[unknown])

    clean = clean[list(OrderSchema.to_schema().columns)]
    clean = enforce_contract(clean.sort_values(
        ["product_id", "order_date", "order_id"], ignore_index=True), OrderSchema)
    report.rows_accepted = report.rows_clean = len(clean)
    report.products = clean["product_id"].nunique()
    return CleaningResult(clean, report.finish(), rows.discarded)
