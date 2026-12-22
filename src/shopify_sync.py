"""Copy the products and the sales history of a shop from the GraphQL Admin API.

Everything is read first and written in one transaction, so a failure halfway leaves the previous
data untouched. Running it again gives the same result: each run replaces the orders of the
period with what Shopify says now, cancellations included.

How a day of sales is understood:

* A day without orders is a day with 0 sales, since the order history is complete.
* Today is not over, so its sales are only a lower bound of demand (``is_censored``).
* Shopify does not keep past stock. If a product is out of stock when the sync runs, that day is
  recorded with ``closing_stock = 0`` and is censored too. Days between two syncs are not known
  to be stockouts, so it should run at least once a day.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from sqlalchemy import and_, case, delete, func, select
from sqlalchemy.orm import Session

from src.data_validation import (
    CleaningConfig, DataQualityReport, clean_products, clean_sales,
)
from src.database import (
    DailySale, Product, Shop, ShopifyOrderLine, ShopifyVariant, insert_rows, list_products,
    lock_shop, upsert_products,
)
from src.optimizer import DEFAULT_MARKUP
from src.pipeline import DEFAULT_UNIT_COST
from src.shopify_auth import (
    ShopifyConnectionError, ShopifyUnavailableError, get_valid_access_token,
)

logger = logging.getLogger(__name__)
API_VERSION = "2026-10"  # supported until October 2027
DEFAULT_HISTORY_DAYS = 365
RECENT_ORDERS_DAYS = 60  # all that Shopify shows without the read_all_orders scope
WINDOW_DAYS = 7  # orders are read by weeks: a single list cannot exceed 25,000
MAX_ATTEMPTS = 8
MAX_WAIT = 30.0  # seconds
VARIANTS_PAGE, ORDERS_PAGE, LINES_PAGE = 100, 50, 25


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

class ShopifyAPIError(RuntimeError):
    """Shopify refused a query, for instance because of a missing permission."""

    def __init__(self, codes: Iterable[str]):
        self.codes = tuple(codes)
        super().__init__(f"Shopify refused the query ({', '.join(self.codes) or 'no code'})")


class ShopifyClient:
    """GraphQL Admin API of one shop, with retries and pagination. Only for reading.

    ``get_token(force)`` returns a valid access token; ``force`` asks for a new one.
    """

    def __init__(self, http: httpx.Client, shop_domain: str, get_token: Callable[[bool], str]):
        self._http, self._get_token = http, get_token
        self._url = f"https://{shop_domain}/admin/api/{API_VERSION}/graphql.json"

    def execute(self, query: str, variables: dict | None = None) -> dict:
        """Run a query and return its ``data``.

        Waits and tries again when throttled (as long as Shopify says it takes to have enough
        points, or with exponential backoff) and after network and server errors.
        """
        renewed = False
        for attempt in range(MAX_ATTEMPTS):
            backoff = min(2.0**attempt, MAX_WAIT) * random.uniform(0.75, 1.25)
            try:
                response = self._http.post(
                    self._url, json={"query": query, "variables": variables or {}},
                    headers={"X-Shopify-Access-Token": self._get_token(False)},
                )
            except httpx.TransportError as error:
                logger.warning("Shopify query failed: %s", type(error).__name__)
                time.sleep(backoff)
                continue
            if response.status_code == 401:
                if renewed:
                    raise ShopifyConnectionError(
                        "Shopify refused the access token: the app must be installed again"
                    )
                self._get_token(True)
                renewed = True
                continue
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(max(backoff, _retry_after(response)))
                continue
            if response.status_code != 200:
                raise ShopifyAPIError([f"HTTP {response.status_code}"])
            try:
                body = response.json()
                errors = body.get("errors") or []
                codes = [_error_code(e) for e in errors] if isinstance(errors, list) else [""]
            except (ValueError, AttributeError):
                raise ShopifyUnavailableError("Shopify gave an unreadable answer") from None
            if "THROTTLED" in codes:
                time.sleep(max(backoff, _time_to_refill(body)))
                continue
            if "INTERNAL_SERVER_ERROR" in codes:
                time.sleep(backoff)
                continue
            if errors or not isinstance(body.get("data"), dict):
                raise ShopifyAPIError(code for code in codes if code)
            return body["data"]
        raise ShopifyUnavailableError(f"Shopify did not answer after {MAX_ATTEMPTS} attempts")

    def pages(self, query: str, field: str, size: int, **variables) -> Iterator[dict]:
        """Every node of the connection ``field``, following its cursors.

        The query takes ``$first`` and ``$after``. Pages get smaller if they cost too much.
        """
        cursor = None
        while True:
            try:
                data = self.execute(query, {**variables, "first": size, "after": cursor})
            except ShopifyAPIError as error:
                if "MAX_COST_EXCEEDED" in error.codes and size > 1:
                    size //= 2
                    continue
                raise
            connection = data[field]
            yield from connection["nodes"]
            info = connection["pageInfo"]
            if not info["hasNextPage"]:
                return
            if not info["endCursor"] or info["endCursor"] == cursor:
                raise ShopifyUnavailableError("Shopify repeated a page")  # would never end
            cursor = info["endCursor"]


def _error_code(error: dict) -> str:
    return str((error.get("extensions") or {}).get("code") or "")


def _retry_after(response: httpx.Response) -> float:
    try:
        return min(max(float(response.headers.get("Retry-After", 0)), 0.0), MAX_WAIT)
    except ValueError:
        return 0.0


def _time_to_refill(body: dict) -> float:
    """Seconds until the bucket has the points that the query needs."""
    try:
        cost = body["extensions"]["cost"]
        status = cost["throttleStatus"]
        missing = cost["requestedQueryCost"] - status["currentlyAvailable"]
        return min(max(missing / status["restoreRate"], 0.0), MAX_WAIT)
    except (KeyError, TypeError, ZeroDivisionError):
        return 0.0


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

SHOP_QUERY = "query { shop { ianaTimezone } }"
VARIANTS_QUERY = """
query Variants($first: Int!, $after: String) {
  productVariants(first: $first, after: $after, query: "product_status:active") {
    nodes {
      id sku title price createdAt inventoryQuantity inventoryPolicy
      product { title }
      inventoryItem { tracked unitCost { amount } }
    }
    pageInfo { hasNextPage endCursor }
  }
}"""
ORDERS_QUERY = """
query Orders($first: Int!, $after: String, $filter: String!, $lines: Int!) {
  orders(first: $first, after: $after, query: $filter, sortKey: PROCESSED_AT) {
    nodes {
      id processedAt cancelledAt test
      lineItems(first: $lines) {
        nodes { quantity currentQuantity sku variant { id } }
        pageInfo { hasNextPage endCursor }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}"""
LINES_QUERY = """
query Lines($id: ID!, $first: Int!, $after: String) {
  order(id: $id) {
    lineItems(first: $first, after: $after) {
      nodes { quantity currentQuantity sku variant { id } }
      pageInfo { hasNextPage endCursor }
    }
  }
}"""


@dataclass(frozen=True)
class Line:
    """Units of one order line."""

    variant_id: str | None  # None if the variant was deleted
    sku: str
    units: int
    units_returned: int


@dataclass(frozen=True)
class Order:
    """A valid order: neither cancelled nor a test."""

    order_id: str
    day: date  # in the time zone of the shop
    lines: tuple[Line, ...]


def numeric_id(gid: object) -> str:
    """``gid://shopify/Order/123`` and ``123`` are the same order: ``"123"``."""
    return str(gid).rsplit("/", 1)[-1]


def _moment(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _read_orders(
    client: ShopifyClient, zone: ZoneInfo, first_day: date, today: date
) -> Iterator[Order]:
    start = first_day
    while start <= today:
        end = min(start + timedelta(days=WINDOW_DAYS), today + timedelta(days=1))
        limits = (
            datetime(d.year, d.month, d.day, tzinfo=zone).astimezone(timezone.utc)
            for d in (start, end)
        )
        since, until = (f"{moment:%Y-%m-%dT%H:%M:%SZ}" for moment in limits)
        for node in client.pages(
            ORDERS_QUERY, "orders", ORDERS_PAGE, lines=LINES_PAGE,
            filter=f"processed_at:>='{since}' processed_at:<'{until}'",
        ):
            if node["cancelledAt"] or node["test"]:
                continue
            yield Order(
                numeric_id(node["id"]), _moment(node["processedAt"]).astimezone(zone).date(),
                tuple(
                    Line(numeric_id(line["variant"]["id"]) if line["variant"] else None,
                         line["sku"] or "", line["quantity"],
                         max(0, line["quantity"] - line["currentQuantity"]))
                    for line in _all_lines(client, node)
                ),
            )
        start = end


def _all_lines(client: ShopifyClient, order: dict) -> Iterator[dict]:
    connection = order["lineItems"]
    yield from connection["nodes"]
    while connection["pageInfo"]["hasNextPage"]:
        data = client.execute(LINES_QUERY, {
            "id": order["id"], "first": 100, "after": connection["pageInfo"]["endCursor"],
        })
        if data["order"] is None:
            return  # deleted in the meantime
        connection = data["order"]["lineItems"]
        yield from connection["nodes"]


# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------

def _clean_sku(sku: str | None) -> str:
    return re.sub(r"\s+", " ", sku or "").strip()


def assign_products(
    variants: list[dict], mapped: dict[str, str]
) -> tuple[dict[str, str], int, int]:
    """Product identifier of every variant, and how many had no SKU or a repeated one.

    ``mapped`` holds the variants of earlier runs, which keep theirs. A new one takes its SKU,
    unless another variant for sale has it: then, or without a SKU, it is ``shopify-<id>``. The
    result does not depend on the order in which Shopify lists them.
    """
    variants = sorted(variants, key=lambda v: int(numeric_id(v["id"])))
    current = {numeric_id(v["id"]) for v in variants}
    result = {vid: pid for vid, pid in mapped.items() if vid in current}
    taken = {pid.casefold() for pid in result.values()}
    missing = repeated = 0
    for variant in variants:
        vid, sku = numeric_id(variant["id"]), _clean_sku(variant["sku"])
        missing += not sku
        if vid in result:
            continue
        clash = sku.casefold() in taken
        repeated += bool(sku) and clash
        result[vid] = sku if sku and not clash and len(sku) <= 64 else f"shopify-{vid}"
        taken.add(result[vid].casefold())
    return result, missing, repeated


def _money(value: object) -> float:
    try:
        return float(value)  # Shopify sends amounts as text
    except (TypeError, ValueError):
        return 0.0


def _product_rows(
    variants: list[dict], ids: dict[str, str], known: dict[str, Product]
) -> tuple[list[dict], int]:
    """Rows for ``clean_products``, and how many costs had to be estimated.

    What the merchant loaded by other means (order and holding costs) is kept.
    """
    rows, estimated = [], 0
    for variant in variants:
        pid = ids[numeric_id(variant["id"])]
        old = known.get(pid)
        price = _money(variant["price"])
        cost = _money((variant["inventoryItem"]["unitCost"] or {}).get("amount"))
        if cost <= 0:
            estimated += 1
            cost = old.unit_cost if old else price / (1 + DEFAULT_MARKUP) or DEFAULT_UNIT_COST
        title = variant["product"]["title"]
        if variant["title"] and variant["title"] != "Default Title":
            title = f"{title} - {variant['title']}"
        rows.append({
            "product_id": pid, "name": title[:255], "unit_cost": cost,
            "unit_price": price if price > 0 else None,
            "current_stock": max(0, variant["inventoryQuantity"] or 0),  # negative: oversold
            "order_cost": old.order_cost if old else None,
            "holding_rate": old.holding_rate if old else None,
        })
    return rows, estimated


# --------------------------------------------------------------------------
# Sales
# --------------------------------------------------------------------------

def save_order(
    session: Session, shop_id: int, order: Order, products: Callable[[Line], str | None],
    recorded_at: datetime,
) -> int:
    """Record the lines of an order in place of any earlier version; return lines ignored."""
    totals: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    ignored = 0
    for line in order.lines:
        product_id = products(line)
        if product_id is None:
            ignored += 1
        elif line.units > 0:
            totals[product_id][0] += line.units
            totals[product_id][1] += line.units_returned
    session.execute(delete(ShopifyOrderLine).where(
        ShopifyOrderLine.shop_id == shop_id, ShopifyOrderLine.order_id == order.order_id
    ))
    insert_rows(session, ShopifyOrderLine, [
        {"shop_id": shop_id, "order_id": order.order_id, "product_id": pid, "day": order.day,
         "units": units, "units_returned": returned, "recorded_at": recorded_at}
        for pid, (units, returned) in totals.items()
    ])
    return ignored


def product_finder(session: Session, shop_id: int) -> Callable[[Line], str | None]:
    """Function that says which product an order line is, by variant or else by SKU."""
    by_variant = dict(session.execute(
        select(ShopifyVariant.variant_id, ShopifyVariant.product_id)
        .where(ShopifyVariant.shop_id == shop_id)
    ).tuples().all())
    by_sku = {pid.casefold(): pid for pid in by_variant.values()}

    def find(line: Line) -> str | None:
        if line.variant_id is not None:
            return by_variant.get(line.variant_id)
        return by_sku.get(_clean_sku(line.sku).casefold())  # the variant was deleted

    return find


def day_totals(session: Session, shop_id: int, since: date) -> pd.DataFrame:
    """Units per product and day since a date, added up from the orders."""
    rows = session.execute(
        select(ShopifyOrderLine.product_id, ShopifyOrderLine.day,
               func.sum(ShopifyOrderLine.units), func.sum(ShopifyOrderLine.units_returned))
        .where(ShopifyOrderLine.shop_id == shop_id, ShopifyOrderLine.day >= since)
        .group_by(ShopifyOrderLine.product_id, ShopifyOrderLine.day)
    ).all()
    return pd.DataFrame(rows, columns=["product_id", "date", "units_sold", "units_returned"])


def save_days(session: Session, shop_id: int, days: Iterable[dict]) -> None:
    """Write days of sales in place of the ones stored.

    ``days`` have ``product_id``, ``date``, ``units_sold``, ``units_returned``, ``is_censored``
    and ``closing_stock`` (0 or None). A stockout seen on that day is remembered while its sales
    do not change; if they do, stock had arrived.
    """
    def update(new):
        same = and_(new.closing_stock.is_(None), new.units_sold == DailySale.units_sold)
        return {
            "units_sold": new.units_sold, "units_returned": new.units_returned,
            "is_imputed": new.is_imputed,
            "closing_stock": case((same, DailySale.closing_stock), else_=new.closing_stock),
            "is_censored": case(
                (new.is_censored, True), (and_(same, DailySale.closing_stock == 0), True),
                else_=False,
            ),
        }

    insert_rows(session, DailySale, [
        {**day, "shop_id": shop_id, "is_imputed": False} for day in days
    ], [DailySale.shop_id, DailySale.product_id, DailySale.date], update)


# --------------------------------------------------------------------------
# Sync
# --------------------------------------------------------------------------

@dataclass
class SyncResult:
    """What one run did."""

    new_products: int
    updated_products: int
    new_days: int
    orders: int
    history_since: date
    seconds: float
    reports: list[DataQualityReport]
    warnings: list[str]


def sync_shop(
    db: Session, shop_id: int, http: httpx.Client, *, history_days: int = DEFAULT_HISTORY_DAYS
) -> SyncResult:
    """Bring the products and the last ``history_days`` of sales of a shop up to date.

    Call it outside a transaction. Raises ``ShopifyConnectionError``, ``ShopifyAPIError`` or
    ``ShopifyUnavailableError``, and then nothing is written.
    """
    clock = time.monotonic()
    started_at = datetime.now(timezone.utc)
    get_valid_access_token(db, shop_id, http)  # fails now if the shop is not connected
    with db.begin():
        shop = db.get(Shop, shop_id)
        domain, scopes = shop.shop_domain, set((shop.scopes or "").split(","))
    warnings = []
    if "read_all_orders" not in scopes and history_days >= RECENT_ORDERS_DAYS:
        # Days that Shopify hides would look like days without sales.
        history_days = RECENT_ORDERS_DAYS - 1
        warnings.append(f"Only the last {history_days} days of orders are available: a longer "
                        "history needs the read_all_orders permission")

    client = ShopifyClient(http, domain,
                           lambda force: get_valid_access_token(db, shop_id, http, force=force))
    zone = ZoneInfo(client.execute(SHOP_QUERY)["shop"]["ianaTimezone"])
    today = started_at.astimezone(zone).date()
    first_day = today - timedelta(days=history_days - 1)
    listed = list(client.pages(VARIANTS_QUERY, "productVariants", VARIANTS_PAGE))
    variants = [v for v in listed if v["inventoryItem"]["tracked"]]
    if len(variants) < len(listed):
        warnings.append(f"{len(listed) - len(variants)} variants without inventory tracking were "
                        "not imported: their stock is unknown")
    orders = list(_read_orders(client, zone, first_day, today))

    with db.begin():
        shop = lock_shop(db, shop_id)
        if shop is None or not shop.is_active:
            raise ShopifyConnectionError("The app was uninstalled during the sync")
        reports, ids, new_products = _save_products(db, shop_id, variants, warnings)
        find = product_finder(db, shop_id)
        # Orders that a webhook recorded after the start may be missing in what was read.
        db.execute(delete(ShopifyOrderLine).where(
            ShopifyOrderLine.shop_id == shop_id, ShopifyOrderLine.day >= first_day,
            ShopifyOrderLine.recorded_at < started_at,
        ))
        ignored = sum(save_order(db, shop_id, order, find, started_at) for order in orders)
        if ignored:
            warnings.append(f"{ignored} order lines of products that are not imported were ignored")
        report, new_days = _save_sales(db, shop_id, variants, ids, zone, first_day, today)
        reports += report
    return SyncResult(
        new_products=new_products, updated_products=len(variants) - new_products,
        new_days=new_days, orders=len(orders), history_since=first_day,
        seconds=time.monotonic() - clock, reports=reports, warnings=warnings,
    )


def _save_products(
    db: Session, shop_id: int, variants: list[dict], warnings: list[str]
) -> tuple[list[DataQualityReport], dict[str, str], int]:
    mapped = dict(db.execute(
        select(ShopifyVariant.variant_id, ShopifyVariant.product_id)
        .where(ShopifyVariant.shop_id == shop_id)
    ).tuples().all())
    known = {product.product_id: product for product in list_products(db, shop_id)}
    ids, missing, repeated = assign_products(variants, mapped)
    # A product loaded from a file may have the same code in another case.
    by_case = {pid.casefold(): pid for pid in known}
    ids = {vid: by_case.get(pid.casefold(), pid) for vid, pid in ids.items()}
    reports, new_products = [], 0
    if variants:
        rows, estimated = _product_rows(variants, ids, known)
        result = clean_products(pd.DataFrame(rows), name="shopify products")
        new_products = upsert_products(db, result.data, shop_id)
        reports.append(result.report)
        for count, text in (
            (missing, "variants have no SKU and are identified as shopify-<variant id>"),
            (repeated, "variants repeat the SKU of another one and are identified as "
                       "shopify-<variant id>"),
            (estimated, "variants have no cost in Shopify: the one already stored, or an "
                        "estimate from the price, is used"),
        ):
            if count:
                warnings.append(f"{count} {text}")
    else:
        warnings.append("The shop has no active products with inventory tracking")
    rows = [{"shop_id": shop_id, "variant_id": vid, "product_id": mapped[vid], "is_active": False}
            for vid in mapped.keys() - ids.keys()]
    rows += [{"shop_id": shop_id, "variant_id": vid, "product_id": pid, "is_active": True}
             for vid, pid in ids.items()]
    insert_rows(db, ShopifyVariant, rows, [ShopifyVariant.shop_id, ShopifyVariant.variant_id],
                lambda new: {"is_active": new.is_active})
    return reports, ids, new_products


def _save_sales(
    db: Session, shop_id: int, variants: list[dict], ids: dict[str, str], zone: ZoneInfo,
    first_day: date, today: date,
) -> tuple[list[DataQualityReport], int]:
    """Rebuild every day of the period, with 0 on the days without orders."""
    totals = day_totals(db, shop_id, first_day)
    if totals.empty and not variants:
        return [], 0
    sold = {(row.product_id, row.date): row for row in totals.itertuples(index=False)}
    starts = {pid: min(group) for pid, group in totals.groupby("product_id")["date"]}
    out_of_stock = set()
    for variant in variants:
        pid = ids[numeric_id(variant["id"])]
        created = _moment(variant["createdAt"]).astimezone(zone).date()
        starts[pid] = max(first_day, min(created, starts.get(pid, created)))
        # With the policy CONTINUE it is sold anyway, so nothing is hidden.
        if (variant["inventoryQuantity"] or 0) <= 0 and variant["inventoryPolicy"] == "DENY":
            out_of_stock.add(pid)

    days = []
    for pid, start in starts.items():
        for offset in range((today - start).days + 1):
            day = start + timedelta(days=offset)
            row = sold.get((pid, day))
            stockout = day == today and pid in out_of_stock
            if day == today and row is None and not stockout:
                continue  # nothing is known about today yet
            days.append({
                "product_id": pid, "date": day, "units_sold": int(row.units_sold) if row else 0,
                "units_returned": int(row.units_returned) if row else 0,
                "is_censored": day == today, "closing_stock": 0.0 if stockout else None,
            })
    if not days:
        return [], 0
    # The contract and the report of any other source. Unusual days are only reported: these
    # are real orders, not typing errors.
    frame = pd.DataFrame(days)[["product_id", "date", "units_sold"]]
    report = clean_sales(
        frame, CleaningConfig(outlier_action="flag", missing_days="unknown", max_date=today),
        "shopify orders",
    ).report
    count = select(func.count()).select_from(DailySale).where(DailySale.shop_id == shop_id)
    before = db.scalar(count)
    save_days(db, shop_id, days)
    return [report], db.scalar(count) - before
