"""Webhooks: signature, uninstallation, orders and privacy."""

import base64
import hashlib
import hmac
import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from src.api import create_app
from src.database import (
    Base, DailySale, Product, PurchaseOrder, Shop, ShopifyOrderLine, ShopSettings, get_shop,
)
from src.pipeline import ingest
from src.shopify_auth import _now, get_http_client
from src.shopify_sync import sync_shop
from tests.fake_shopify import days_ago
from tests.shopify_fixtures import (  # noqa: F401
    OTHER, SHOP, configured, connect, db, shop_id, shopify,
)
from tests.test_shopify_auth import bearer
from tests.test_shopify_security import SECRET
from tests.test_shops import files, url  # noqa: F401

TOPICS = ["app/uninstalled", "orders/create", "customers/data_request", "customers/redact",
          "shop/redact"]


@pytest.fixture
def api(url, shopify, configured):  # noqa: F811
    app = create_app(url)
    app.dependency_overrides[get_http_client] = shopify.http
    with TestClient(app) as client:
        yield client
    app.state.get_engine().dispose()


def sign(body, secret=SECRET):
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


def send(api, topic, payload, shop=SHOP, signature=None, body=None, when=None):
    body = json.dumps(payload).encode() if body is None else body
    headers = {
        "X-Shopify-Hmac-Sha256": sign(body) if signature is None else signature,
        "X-Shopify-Shop-Domain": shop, "X-Shopify-Topic": topic,
        "X-Shopify-Triggered-At": f"{when or _now():%Y-%m-%dT%H:%M:%S.123456789Z}",
        "Content-Type": "application/json",
    }
    return api.post(f"/webhooks/{topic}", content=body, headers=headers)


def order(number, when, *lines, **changes):
    return {
        "id": number, "created_at": when.isoformat(), "processed_at": when.isoformat(),
        "test": False, "cancelled_at": None, "email": "john@example.com",
        "line_items": [{"id": i, "variant_id": v, "quantity": q, "current_quantity": q, "sku": ""}
                       for i, (v, q) in enumerate(lines)],
    } | changes


def count(db, table, shop_id):  # noqa: F811
    with db.begin():
        return db.scalar(select(func.count()).select_from(table).where(table.shop_id == shop_id))


def day(db, shop_id, when, pid="A"):  # noqa: F811
    with db.begin():
        row = db.get(DailySale, (shop_id, pid, when.date()), populate_existing=True)
        if row is not None:
            db.expunge(row)
    return row


@pytest.fixture
def synced(db, shopify, shop_id):  # noqa: F811
    """Two shops with the same products and orders."""
    shopify.add_variant(1, "A")
    shopify.add_order(100, days_ago(3), (1, 5))
    ids = [shop_id, connect(db, OTHER)]
    for each in ids:
        sync_shop(db, each, shopify.http())
    return ids


# --- signature ------------------------------------------------------------------

@pytest.mark.parametrize("topic", TOPICS)
def test_every_webhook_needs_a_valid_signature(api, db, synced, topic):  # noqa: F811
    payload = {"shop_domain": SHOP, "myshopify_domain": SHOP} | order(1, _now(), (1, 9))
    good = json.dumps(payload).encode()
    attempts = [
        send(api, topic, payload, signature=sign(good, "another secret")),
        send(api, topic, payload, signature=""), send(api, topic, payload, signature=b"\xf1"),
        send(api, topic, None, body=good + b" ", signature=sign(good)),  # tampered
        send(api, topic, None, body=b"{not json", signature=sign(good)),  # not even parsed
        send(api, topic, None, body=b"[1]"),  # signed, but not an object
        api.post(f"/webhooks/{topic}", content=good),
    ]
    assert [r.status_code for r in attempts] == [401] * len(attempts)
    with db.begin():
        assert get_shop(db, SHOP).is_active
    assert count(db, ShopifyOrderLine, synced[0]) == 1


@pytest.mark.parametrize("topic", TOPICS)
def test_unknown_shop_is_acknowledged(api, topic):
    payload = {"shop_domain": SHOP, "myshopify_domain": SHOP} | order(1, _now(), (1, 9))
    response = send(api, topic, payload)
    assert (response.status_code, response.json()) == (200, {"status": "ignored"})


@pytest.mark.parametrize("topic", TOPICS)
def test_signed_body_without_a_shop(api, topic):
    assert send(api, topic, {"id": 1}, shop="evil.com").status_code == 400


# --- uninstall ------------------------------------------------------------------

def test_uninstall_deletes_the_tokens(api, db, synced):  # noqa: F811
    assert send(api, "app/uninstalled", {"myshopify_domain": SHOP}).json()["status"] == "done"
    with db.begin():
        db.expire_all()
        shop, other = get_shop(db, SHOP), get_shop(db, OTHER)
        assert not shop.is_active and shop.uninstalled_at is not None
        assert shop.encrypted_access_token is shop.encrypted_refresh_token is None
        assert shop.access_token_expires_at is shop.refresh_token_expires_at is None
        assert other.is_active and other.encrypted_access_token
    assert api.get("/products/A/forecast", headers=bearer(SHOP)).status_code == 403
    assert count(db, Product, synced[0]) == 1  # until shop/redact
    assert send(api, "app/uninstalled", {"myshopify_domain": SHOP}).status_code == 200


@pytest.mark.parametrize("topic", ["app/uninstalled", "shop/redact"])
def test_late_webhook_does_not_touch_a_new_installation(api, db, synced, topic):  # noqa: F811
    payload = {"myshopify_domain": SHOP, "shop_domain": SHOP}
    response = send(api, topic, payload, when=_now() - timedelta(hours=1))
    assert response.json() == {"status": "ignored"}
    with db.begin():
        db.expire_all()
        assert get_shop(db, SHOP).encrypted_access_token
    assert count(db, Product, synced[0]) == 1


# --- orders ---------------------------------------------------------------------

def test_order_is_added_once(api, db, synced):  # noqa: F811
    now = _now()
    first = order(200, now, (1, 2), (1, 1))
    for _ in range(3):
        assert send(api, "orders/create", first).json() == {"status": "done"}
    assert day(db, synced[0], now).units_sold == 3
    send(api, "orders/create", order(201, now, (1, 4)))
    today = day(db, synced[0], now)
    assert today.units_sold == 7 and today.is_censored  # the day is not over
    assert day(db, synced[1], now) is None  # the other shop


def test_order_of_a_past_day_adds_to_it(api, db, synced):  # noqa: F811
    when = days_ago(3)
    for _ in range(2):
        send(api, "orders/create", order(200, when, (1, 2)))
        send(api, "orders/create", order(100, when, (1, 5)))  # the sync had already read it
    past = day(db, synced[0], when)
    assert past.units_sold == 7 and not past.is_censored
    send(api, "orders/create", order(300, days_ago(300), (1, 9)))  # before the first order known
    assert day(db, synced[0], days_ago(300)).units_sold == 0


def test_webhook_and_sync_agree(api, db, shopify, synced):  # noqa: F811
    now = _now()
    send(api, "orders/create", order(200, now, (1, 2)))
    shopify.add_order(200, now, (1, 2))
    sync_shop(db, synced[0], shopify.http())
    assert day(db, synced[0], now).units_sold == 2


def test_order_received_during_a_sync_is_not_lost(api, db, shopify, synced):  # noqa: F811
    now = _now()

    def arrive():
        if "orders(" in shopify.queries[-1]["query"]:
            shopify.before_answer = lambda: None
            send(api, "orders/create", order(200, _now(), (1, 2)))

    shopify.before_answer = arrive  # what the sync reads does not include it
    sync_shop(db, synced[0], shopify.http())
    assert day(db, synced[0], now).units_sold == 2


def test_orders_that_do_not_count(api, db, synced):  # noqa: F811
    now = _now()
    for payload in (order(1, now, (1, 2), test=True), order(2, now, (99, 2)), order(3, now),
                    order(4, now, (1, 2), cancelled_at=now.isoformat())):
        assert send(api, "orders/create", payload).json() == {"status": "ignored"}
    assert day(db, synced[0], now) is None
    assert send(api, "orders/create", {"id": 1, "line_items": "x"}).status_code == 400


def test_nothing_about_the_customer_is_stored(api, db, synced):  # noqa: F811
    send(api, "orders/create", order(200, _now(), (1, 2), customer={"first_name": "Johnny"}))
    with db.begin():
        for table in Base.metadata.sorted_tables:
            text = str(db.execute(select(table)).all())
            assert "john@example.com" not in text and "Johnny" not in text


# --- privacy --------------------------------------------------------------------

def test_data_request(api, synced, caplog):
    payload = {"shop_domain": SHOP, "orders_requested": [100, 5], "data_request": {"id": 9999},
               "customer": {"id": 1, "email": "john@example.com"}}
    response = send(api, "customers/data_request", payload)
    assert response.json() == {"status": "done"}
    assert "9999" in caplog.text and "1 order lines" in caplog.text
    assert "john" not in caplog.text


def test_customer_redact(api, db, shopify, synced):  # noqa: F811
    payload = {"shop_domain": SHOP, "customer": {"id": 1}, "orders_to_redact": [100, 101]}
    assert send(api, "customers/redact", payload).json() == {"status": "done"}
    with db.begin():
        orders = dict(db.execute(select(ShopifyOrderLine.shop_id, ShopifyOrderLine.order_id)).all())
    assert orders[synced[0]].startswith("redacted-") and orders[synced[1]] == "100"
    send(api, "orders/create", order(200, days_ago(3), (1, 1)))
    assert day(db, synced[0], days_ago(3)).units_sold == 6  # the units are still counted
    sync_shop(db, synced[0], shopify.http())
    assert day(db, synced[0], days_ago(3)).units_sold == 5  # and not twice


def test_shop_redact_deletes_only_that_shop(api, db, synced):  # noqa: F811
    for each in synced:
        with db.begin():
            ingest(db, shop_id=each, orders=files("x", 3)["orders"])
    api.put("/settings", json={"lead_time_days": 9}, headers=bearer(SHOP))
    api.put("/settings", json={"lead_time_days": 9}, headers=bearer(OTHER))
    tables = [m.class_ for m in Base.registry.mappers if m.class_ is not Shop]
    kept = {t: count(db, t, synced[1]) for t in tables}
    assert kept[PurchaseOrder] == kept[ShopSettings] == kept[ShopifyOrderLine] == 1
    assert send(api, "app/uninstalled", {"myshopify_domain": SHOP}).status_code == 200
    assert send(api, "shop/redact", {"shop_domain": SHOP}).json() == {"status": "done"}
    assert all(count(db, t, synced[0]) == 0 for t in tables)
    assert {t: count(db, t, synced[1]) for t in tables} == kept
    with db.begin():
        assert get_shop(db, SHOP) is None and get_shop(db, OTHER).is_active
    assert send(api, "shop/redact", {"shop_domain": SHOP}).json() == {"status": "ignored"}
