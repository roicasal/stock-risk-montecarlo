"""Synchronization with a fake Shopify."""

from datetime import timedelta

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select

from src.api import create_app
from src.database import (
    DailySale, Product, ShopifyOrderLine, clear_tokens, load_history, mark_uninstalled,
    upsert_products,
)
from src.data_validation import clean_products
from src.portfolio import load_products
from src.shopify_auth import (
    ShopifyConnectionError, ShopifyUnavailableError, _now, get_http_client,
)
from src.shopify_sync import (
    SHOP_QUERY, VARIANTS_QUERY, ShopifyAPIError, ShopifyClient, assign_products, sync_shop,
)
from tests.fake_shopify import days_ago, refused, throttled
from tests.shopify_fixtures import (  # noqa: F401
    OTHER, SHOP, configured, connect, db, shop_id, shopify, waits,
)
from tests.test_shopify_auth import bearer
from tests.test_shops import url  # noqa: F401

TODAY = _now().date()


def client(shopify):  # noqa: F811
    return ShopifyClient(shopify.http(), SHOP, lambda force: "access-0")


def rows(db, shop_id, table=DailySale):  # noqa: F811
    columns = [c for c in table.__table__.columns if c.name != "recorded_at"]
    with db.begin():
        return db.execute(
            select(*columns).where(table.shop_id == shop_id).order_by(*table.__table__.primary_key)
        ).all()


def sale(db, shop_id, pid, days):  # noqa: F811
    with db.begin():
        row = db.get(DailySale, (shop_id, pid, TODAY - timedelta(days=days)),
                     populate_existing=True)
        if row is not None:
            db.expunge(row)
    return row


# --- client ---------------------------------------------------------------------

def test_every_page_is_read(shopify):  # noqa: F811
    for number in range(25):
        shopify.add_variant(number)
    nodes = list(client(shopify).pages(VARIANTS_QUERY, "productVariants", 10))
    assert [n["product"]["title"] for n in nodes] == [f"Product {n}" for n in range(25)]
    assert [q["variables"]["after"] for q in shopify.queries] == [None, "10", "20"]


def test_throttled_query_waits_and_tries_again(shopify, waits):  # noqa: F811
    shopify.failures = [throttled(missing=900), throttled(missing=10), throttled(missing=10)]
    assert client(shopify).execute(SHOP_QUERY) == {"shop": {"ianaTimezone": "UTC"}}
    assert waits[0] == 9  # 900 points at 100 per second
    assert 1.5 <= waits[1] <= 2.5 and 3 <= waits[2] <= 5  # exponential backoff
    assert len(shopify.queries) == 4


def test_server_errors_are_retried(shopify, waits):  # noqa: F811
    shopify.failures = [
        httpx.ConnectError("down"), httpx.Response(502), refused("INTERNAL_SERVER_ERROR"),
        httpx.Response(429, headers={"Retry-After": "20"}),
    ]
    client(shopify).execute(SHOP_QUERY)
    assert len(waits) == 4 and waits[3] == 20


def test_it_gives_up_in_the_end(shopify, waits):  # noqa: F811
    shopify.failures = [throttled()] * 50
    with pytest.raises(ShopifyUnavailableError, match="8 attempts"):
        client(shopify).execute(SHOP_QUERY)
    assert len(shopify.queries) == 8 and max(waits) <= 40


def test_refused_queries_are_not_repeated(shopify, waits):  # noqa: F811
    shopify.failures = [refused("ACCESS_DENIED")]
    with pytest.raises(ShopifyAPIError, match="ACCESS_DENIED"):
        client(shopify).execute(SHOP_QUERY)
    assert len(shopify.queries) == 1 and waits == []


def test_expensive_pages_are_made_smaller(shopify):  # noqa: F811
    for number in range(8):
        shopify.add_variant(number)
    shopify.failures = [refused("MAX_COST_EXCEEDED")]
    assert len(list(client(shopify).pages(VARIANTS_QUERY, "productVariants", 10))) == 8
    assert [q["variables"]["first"] for q in shopify.queries] == [10, 5, 5]


# --- products -------------------------------------------------------------------

def variant(number, sku):
    return {"id": f"gid://shopify/ProductVariant/{number}", "sku": sku}


def test_identifiers_are_deterministic_and_stable():
    variants = [variant(30, "MUG"), variant(4, "mug "), variant(5, ""), variant(6, None)]
    ids, missing, repeated = assign_products(variants, {})
    assert ids == {"4": "mug", "30": "shopify-30", "5": "shopify-5", "6": "shopify-6"}
    assert (missing, repeated) == (2, 1)
    assert assign_products(variants[::-1], {})[0] == ids
    renamed = [variant(4, "CUP"), variant(5, "NEW")]
    assert assign_products(renamed, ids)[0] == {"4": "mug", "5": "shopify-5"}


def test_recreated_product_inherits_the_history():
    assert assign_products([variant(9, "MUG")], {"4": "MUG"})[0] == {"9": "MUG"}


def test_products(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A", stock=7)
    shopify.add_variant(2, None, stock=-3, title="Red", product={"title": "Shirt"},
                        inventoryItem={"tracked": True, "unitCost": None})
    shopify.add_variant(3, "GIFT", inventoryItem={"tracked": False, "unitCost": None})
    result = sync_shop(db, shop_id, shopify.http())
    assert (result.new_products, result.updated_products) == (2, 0)
    assert any("1 variants have no SKU" in w for w in result.warnings)
    assert any("1 variants have no cost" in w for w in result.warnings)
    assert any("without inventory tracking" in w for w in result.warnings)
    a, shirt = rows(db, shop_id, Product)
    assert (a.product_id, a.unit_cost, a.unit_price, a.current_stock) == ("A", 10, 15, 7)
    assert (shirt.product_id, shirt.name, shirt.current_stock) == ("shopify-2", "Shirt - Red", 0)
    assert shirt.unit_cost == pytest.approx(10)  # 15 / 1.5


def test_what_the_merchant_loaded_is_kept(db, shopify, shop_id):  # noqa: F811
    with db.begin():
        upsert_products(db, clean_products(
            b"sku,cost,order_cost,holding_rate,volume,moq\na,4,99,0.4,0.2,6").data, shop_id)
    shopify.add_variant(1, "A", inventoryItem={"tracked": True, "unitCost": None})
    result = sync_shop(db, shop_id, shopify.http())
    assert (result.new_products, result.updated_products) == (0, 1)
    product, = rows(db, shop_id, Product)
    assert (product.product_id, product.unit_cost, product.unit_price) == ("a", 4, 15)
    assert (product.order_cost, product.holding_rate) == (99, 0.4)
    assert (product.unit_volume, product.min_order_qty) == (0.2, 6)


def test_product_no_longer_for_sale_is_not_planned(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")
    shopify.add_variant(2, "B")
    sync_shop(db, shop_id, shopify.http())
    del shopify.variants[1]
    sync_shop(db, shop_id, shopify.http())
    with db.begin():
        found, skipped = load_products(db, shop_id=shop_id)
        assert list(found) == ["A"] and "no longer for sale" in skipped["B"]
        assert list(load_products(db, {"B"}, shop_id)[0]) == ["B"]  # its history can be seen


# --- sales ----------------------------------------------------------------------

def test_orders_become_daily_sales(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")
    shopify.add_variant(2, "B", createdAt=days_ago(5).isoformat())
    shopify.add_order(1, days_ago(3), (1, 2), (1, 1), (2, 4))
    shopify.add_order(2, days_ago(3), (1, 5))
    shopify.add_order(3, days_ago(2), (1, 50), cancelledAt="2026-01-01T00:00:00Z")
    shopify.add_order(4, days_ago(2), (1, 50), test=True)
    shopify.add_order(5, days_ago(4), (None, 6, "a"), (None, 9, "?"), (77, 1))
    shopify.orders[1]["lines"][0]["currentQuantity"] = 3  # 2 were returned: still demand
    result = sync_shop(db, shop_id, shopify.http())
    assert result.orders == 3 and any("2 order lines" in w for w in result.warnings)
    day = sale(db, shop_id, "A", 3)
    assert (day.units_sold, day.units_returned, day.is_censored) == (8, 2, False)
    assert sale(db, shop_id, "A", 2).units_sold == 0
    assert sale(db, shop_id, "A", 4).units_sold == 6
    assert sale(db, shop_id, "B", 3).units_sold == 4
    with db.begin():
        assert len(load_history(db, "A", shop_id).sales) == 364  # a year, without today
        assert len(load_history(db, "B", shop_id).sales) == 5  # since it was created
    assert result.new_days == 369 and len(result.reports) == 2


def test_syncing_twice_changes_nothing(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A", stock=0)
    for number in range(120):  # more than a page, several in the same week
        shopify.add_order(number, days_ago(number % 9), (1, 1 + number % 4))
    first = sync_shop(db, shop_id, shopify.http())
    tables = (Product, DailySale, ShopifyOrderLine)
    before = [rows(db, shop_id, t) for t in tables]
    assert first.new_products == 1 and len(before[2]) == 120
    assert sum(r.units_sold for r in before[1]) == sum(1 + n % 4 for n in range(120))
    again = sync_shop(db, shop_id, shopify.http())
    assert (again.new_products, again.new_days) == (0, 0)
    assert [rows(db, shop_id, t) for t in tables] == before


def test_later_cancellation_is_corrected(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")
    shopify.add_order(1, days_ago(3), (1, 5))
    sync_shop(db, shop_id, shopify.http())
    shopify.orders[0]["cancelledAt"] = "2026-01-01T00:00:00Z"
    sync_shop(db, shop_id, shopify.http())
    assert sale(db, shop_id, "A", 3).units_sold == 0


def test_orders_with_many_lines(db, shopify, shop_id):  # noqa: F811
    for number in range(1, 141):
        shopify.add_variant(number, f"S{number}")
    shopify.add_order(1, days_ago(2), *[(n, n) for n in range(1, 141)])
    sync_shop(db, shop_id, shopify.http())
    assert sum(r.units for r in rows(db, shop_id, ShopifyOrderLine)) == sum(range(1, 141))


def test_days_are_those_of_the_shop(db, shopify, shop_id):  # noqa: F811
    shopify.timezone = "Pacific/Auckland"  # at 12:00 UTC it is already tomorrow there
    shopify.add_variant(1, "A")
    shopify.add_order(1, days_ago(5, hour=13), (1, 3))
    sync_shop(db, shop_id, shopify.http())
    line, = rows(db, shop_id, ShopifyOrderLine)
    assert line.day == days_ago(4).date()


def test_only_recent_orders_without_the_permission(db, shopify):  # noqa: F811
    shop_id = connect(db, SHOP, scopes="read_products,read_orders")  # noqa: F811
    shopify.add_variant(1, "A")
    result = sync_shop(db, shop_id, shopify.http())
    assert result.history_since == TODAY - timedelta(days=58)
    assert any("read_all_orders" in w for w in result.warnings)
    assert len(rows(db, shop_id)) == 58  # hidden days are unknown, not 0


# --- stockouts ------------------------------------------------------------------

def test_stockouts_and_today_are_censored(db, shopify, shop_id):  # noqa: F811
    now = _now()
    shopify.add_variant(1, "OUT", stock=0)
    shopify.add_variant(2, "BACKORDER", stock=-4, inventoryPolicy="CONTINUE")
    shopify.add_variant(3, "SELLS", stock=9)
    shopify.add_order(1, now, (3, 2))
    sync_shop(db, shop_id, shopify.http())
    out = sale(db, shop_id, "OUT", 0)
    assert (out.units_sold, out.closing_stock, out.is_censored) == (0, 0, True)
    assert sale(db, shop_id, "BACKORDER", 0) is None  # nothing is known about today yet
    sells = sale(db, shop_id, "SELLS", 0)
    assert (sells.units_sold, sells.closing_stock, sells.is_censored) == (2, None, True)


@pytest.mark.parametrize("sold_later, censored", [(0, True), (3, False)])
def test_stockout_is_remembered_the_next_day(
    db, shopify, shop_id, monkeypatch, sold_later, censored  # noqa: F811
):
    shopify.add_variant(1, "A", stock=0)
    shopify.add_variant(2, "B", stock=5)
    shopify.add_order(1, days_ago(0, _now().hour), (2, 1))
    sync_shop(db, shop_id, shopify.http())
    if sold_later:  # stock arrived in the afternoon
        shopify.add_order(2, days_ago(0, _now().hour), (1, sold_later))

    import src.shopify_sync as module

    class Tomorrow(module.datetime):
        @classmethod
        def now(cls, tz=None):
            return super().now(tz) + timedelta(days=1)

    monkeypatch.setattr(module, "datetime", Tomorrow)
    shopify.variants[0]["inventoryQuantity"] = 5
    sync_shop(db, shop_id, shopify.http())
    day = sale(db, shop_id, "A", 0)
    assert day.is_censored is censored and day.units_sold == sold_later
    assert not sale(db, shop_id, "B", 0).is_censored  # that day is over


# --- failures -------------------------------------------------------------------

def test_failure_halfway_writes_nothing(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")
    sync_shop(db, shop_id, shopify.http())
    before = rows(db, shop_id)
    shopify.add_order(1, days_ago(2), (1, 5))
    shopify.add_variant(2, "B")

    def fail_at_the_end():
        if len(shopify.queries) > 90:
            shopify.failures = [refused("ACCESS_DENIED")]

    shopify.before_answer = fail_at_the_end
    with pytest.raises(ShopifyAPIError):
        sync_shop(db, shop_id, shopify.http())
    assert rows(db, shop_id) == before and len(rows(db, shop_id, Product)) == 1


def test_token_refused_during_the_sync_is_renewed(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")
    shopify.valid_tokens = set()
    assert sync_shop(db, shop_id, shopify.http()).new_products == 1
    assert len(shopify.token_requests) == 1


def test_uninstalled_during_the_sync(db, shopify, shop_id):  # noqa: F811
    shopify.add_variant(1, "A")

    def uninstall():
        if "orders(" in shopify.queries[-1]["query"] and not db.in_transaction():
            with db.begin():
                mark_uninstalled(db, shop_id, _now())
            shopify.before_answer = lambda: None

    shopify.before_answer = uninstall
    with pytest.raises(ShopifyConnectionError):
        sync_shop(db, shop_id, shopify.http())
    assert rows(db, shop_id, Product) == []


def test_every_statement_of_a_sync_names_the_shop(db, shopify, shop_id):  # noqa: F811
    seen = []
    engine = db.get_bind()

    def record(_connection, _cursor, statement, *_args):
        seen.append(statement)

    shopify.add_variant(1, "A")
    shopify.add_order(1, days_ago(2), (1, 5))
    event.listen(engine, "before_cursor_execute", record)
    sync_shop(db, shop_id, shopify.http())
    event.remove(engine, "before_cursor_execute", record)
    names = ("products", "daily_sales", "shopify_variants", "shopify_order_lines")
    tenant = [s for s in seen if any(name in s for name in names)]
    assert len(tenant) >= 10
    for statement in tenant:
        condition = statement if "INSERT" in statement else statement.split("WHERE", 1)[-1]
        assert "shop_id" in condition, statement


# --- API ------------------------------------------------------------------------

@pytest.fixture
def api(db, url, shopify):  # noqa: F811
    app = create_app(url)
    app.dependency_overrides[get_http_client] = shopify.http
    with TestClient(app) as test_client:
        yield test_client
    app.state.get_engine().dispose()


def test_sync_endpoint(api, db, shopify, shop_id):  # noqa: F811
    other_id = connect(db, OTHER)
    rng = np.random.default_rng(0)
    shopify.add_variant(1, "A", stock=3)
    for days in range(1, 100):
        shopify.add_order(days, days_ago(days), (1, int(rng.integers(1, 6))))
    response = api.post("/sync", params={"history_days": 100}, headers=bearer(SHOP))
    body = response.json()
    assert response.status_code == 200, body
    assert (body["new_products"], body["new_days"], body["orders"]) == (1, 99, 99)
    assert body["data_quality_score"] == 100 and body["seconds"] >= 0
    assert rows(db, other_id, Product) == []
    assert api.get("/products/A/forecast", headers=bearer(SHOP)).status_code == 200
    assert api.get("/products/A/forecast", headers=bearer(OTHER)).status_code == 404

    settings = {"lead_time_days": 21, "min_order_qty": 40, "unit_volume": 0.01}
    assert api.put("/settings", json=settings, headers=bearer(SHOP)).json() == settings
    assert api.get("/settings", headers=bearer(SHOP)).json() == settings
    assert api.get("/settings", headers=bearer(OTHER)).json()["lead_time_days"] == 7
    plan = api.post("/optimize", json={}, headers=bearer(SHOP)).json()
    assert any("lead time of 21 days" in w for w in plan["warnings"])
    line, = plan["orders"]
    assert line["order_qty"] >= 40 and line["volume"] == pytest.approx(0.01 * line["order_qty"])


def test_sync_endpoint_failures(api, db, shopify, shop_id):  # noqa: F811
    assert api.post("/sync").status_code == 401
    assert api.post("/sync", headers=bearer(OTHER)).status_code == 403
    shopify.failures = [refused("ACCESS_DENIED")]
    response = api.post("/sync", headers=bearer(SHOP))
    assert response.status_code == 502 and "ACCESS_DENIED" in response.json()["detail"]
    with db.begin():
        clear_tokens(db, shop_id)
    response = api.post("/sync", headers=bearer(SHOP))
    assert response.status_code == 409 and "install" in response.json()["detail"]


@pytest.mark.parametrize("body", [
    {"lead_time_days": 0}, {"min_order_qty": 0}, {"unit_volume": -1}, {"other": 1},
])
def test_settings_are_validated(api, shop_id, body):  # noqa: F811
    assert api.put("/settings", json=body, headers=bearer(SHOP)).status_code == 422
