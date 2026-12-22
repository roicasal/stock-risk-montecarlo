"""Renewal of access tokens."""

import threading
from datetime import timedelta

import httpx
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from src.database import Shop, database_url, get_engine
from src.shopify_auth import (
    ShopifyConnectionError, ShopifyUnavailableError, _now, _utc, get_valid_access_token,
)
from src.shopify_security import decrypt_token
from tests.shopify_fixtures import (  # noqa: F401
    SHOP, configured, connect, db, shop_id, shopify, waits,
)
from tests.test_shopify_security import KEY, SECRET
from tests.test_shops import url  # noqa: F401

REJECTED = httpx.Response(401, json={"error": "invalid_request"})


def stored(db, shop_id):  # noqa: F811
    with db.begin():
        shop = db.get(Shop, shop_id, populate_existing=True)
        db.expunge(shop)
    return shop


def test_current_token_is_used_as_is(db, shopify, shop_id):  # noqa: F811
    assert get_valid_access_token(db, shop_id, shopify.http()) == "access-0"
    assert shopify.token_requests == []


@pytest.mark.parametrize("left", [timedelta(minutes=4), timedelta(hours=-5)],
                         ids=["about to expire", "expired"])
def test_token_is_renewed(db, shopify, left):  # noqa: F811
    shop_id = connect(db, SHOP, expires=left)  # noqa: F811
    assert get_valid_access_token(db, shop_id, shopify.http()) == "access-1"
    assert shopify.token_requests == [{
        "client_id": KEY, "client_secret": SECRET, "grant_type": "refresh_token",
        "refresh_token": "refresh-0"}]
    shop = stored(db, shop_id)
    assert "access-1" not in shop.encrypted_access_token
    assert decrypt_token(shop.encrypted_access_token) == "access-1"
    assert decrypt_token(shop.encrypted_refresh_token) == "refresh-1"
    assert _utc(shop.access_token_expires_at) - _now() > timedelta(minutes=55)
    assert _utc(shop.refresh_token_expires_at) - _now() > timedelta(days=89)
    assert get_valid_access_token(db, shop_id, shopify.http()) == "access-1"  # no new request
    assert len(shopify.token_requests) == 1


def test_expired_refresh_token_needs_a_new_installation(db, shopify):  # noqa: F811
    shop_id = connect(  # noqa: F811
        db, SHOP, expires=timedelta(0), refresh_expires=timedelta(seconds=-1))
    with pytest.raises(ShopifyConnectionError, match="installed again"):
        get_valid_access_token(db, shop_id, shopify.http())
    assert shopify.token_requests == []
    shop = stored(db, shop_id)
    assert shop.encrypted_access_token is shop.encrypted_refresh_token is None
    assert shop.is_active  # the app is still installed


def test_rejected_refresh_token_is_deleted(db, shopify):  # noqa: F811
    shop_id = connect(db, SHOP, expires=timedelta(0))  # noqa: F811
    shopify.token_failures = [REJECTED]
    with pytest.raises(ShopifyConnectionError):
        get_valid_access_token(db, shop_id, shopify.http())
    assert stored(db, shop_id).encrypted_refresh_token is None


def test_wrong_client_secret_does_not_disconnect_the_shop(db, shopify, waits):  # noqa: F811
    shop_id = connect(db, SHOP, expires=timedelta(0))  # noqa: F811
    shopify.token_failures = [httpx.Response(401, json={"error": "invalid_client"})] * 3
    with pytest.raises(ShopifyUnavailableError):
        get_valid_access_token(db, shop_id, shopify.http())
    assert decrypt_token(stored(db, shop_id).encrypted_refresh_token) == "refresh-0"


def test_transient_failures_are_retried_with_the_same_token(db, shopify, waits):  # noqa: F811
    shop_id = connect(db, SHOP, expires=timedelta(0))  # noqa: F811
    shopify.token_failures = [httpx.ReadTimeout("slow"), httpx.Response(503)]
    assert get_valid_access_token(db, shop_id, shopify.http()) == "access-3"
    assert [r["refresh_token"] for r in shopify.token_requests] == ["refresh-0"] * 3
    assert waits == [1, 2]


def test_failed_renewal_uses_what_is_left_of_the_token(db, shopify, waits):  # noqa: F811
    shop_id = connect(db, SHOP, expires=timedelta(minutes=3))  # noqa: F811
    shopify.token_failures = [httpx.Response(503)] * 3
    assert get_valid_access_token(db, shop_id, shopify.http()) == "access-0"


def test_shop_without_tokens(db, shopify):  # noqa: F811
    from src.database import default_shop
    with db.begin():
        shop_id = default_shop(db).id  # noqa: F811
    with pytest.raises(ShopifyConnectionError, match="not connected"):
        get_valid_access_token(db, shop_id, shopify.http())


def test_simultaneous_requests_renew_once(db, url, shopify):  # noqa: F811
    shop_id = connect(db, SHOP, expires=timedelta(0))  # noqa: F811
    engine, tokens = get_engine(url), []

    def ask():
        with Session(engine) as session:
            tokens.append(get_valid_access_token(session, shop_id, shopify.http()))

    threads = [threading.Thread(target=ask) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    engine.dispose()
    assert tokens == ["access-1"] * 5 and len(shopify.token_requests) == 1


def test_database_of_the_previous_version_is_upgraded(url):  # noqa: F811
    get_engine(url).dispose()
    engine = create_engine(database_url(url))
    names = ("encrypted_refresh_token", "access_token_expires_at", "refresh_token_expires_at")
    with engine.begin() as connection:
        for name in names:
            connection.execute(text(f"ALTER TABLE shops DROP COLUMN {name}"))
        connection.execute(text("UPDATE shops SET scopes = 'kept'"))
    engine.dispose()
    engine = get_engine(url)
    assert set(names) <= {c["name"] for c in inspect(engine).get_columns("shops")}
    with Session(engine) as session:
        assert session.get(Shop, 1).scopes == "kept"
    engine.dispose()
