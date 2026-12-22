"""OAuth flow and authentication of the API. Shopify is replaced by an ``httpx`` transport."""

from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from src.api import create_app
from src.database import get_engine, get_shop
from src.shopify_auth import STATE_COOKIE, ShopifySettings, get_http_client
from src.shopify_security import ConfigurationError, decrypt_token
from tests.test_shopify_security import KEY, SECRET, signed, token
from tests.test_shops import files, url  # noqa: F401  (fixture)

SHOP = "a.myshopify.com"
ACCESS_TOKEN, REFRESH_TOKEN = "shpat_secret_value", "shprt_secret_value"
TOKENS = {"access_token": ACCESS_TOKEN, "refresh_token": REFRESH_TOKEN, "expires_in": 3600,
          "refresh_token_expires_in": 7776000}


class FakeShopify:
    """Answers the token exchange and remembers what it was asked."""

    def __init__(self):
        self.requests = []
        self.answer = httpx.Response(
            200, json=TOKENS | {"scope": "write_products,read_orders"})

    def __call__(self, request):
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def configured(monkeypatch):
    for name, value in {
        "AUTH_MODE": "shopify", "SHOPIFY_API_KEY": KEY, "SHOPIFY_API_SECRET": SECRET,
        "SHOPIFY_SCOPES": "read_products, read_orders", "SHOPIFY_APP_URL": "https://app.test/",
        "TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def shopify():
    return FakeShopify()


@pytest.fixture
def client(configured, url, shopify):  # noqa: F811
    app = create_app(url)
    app.dependency_overrides[get_http_client] = lambda: httpx.Client(
        transport=httpx.MockTransport(shopify))
    with TestClient(app, base_url="https://app.test", follow_redirects=False) as client:
        yield client
    app.state.get_engine().dispose()


def begin(client, shop=SHOP):
    """Start an installation; return its state."""
    response = client.get("/auth/install", params={"shop": shop})
    assert response.status_code == 302
    return parse_qs(urlsplit(response.headers["location"]).query)["state"][0]


def finish(client, state, shop=SHOP, **changes):
    params = signed(code="the-code", shop=shop, state=state, timestamp="1700000000", host="aA==")
    return client.get("/auth/callback", params=params | changes)


def install(client, shop):
    assert finish(client, begin(client, shop), shop).status_code == 302


def stored(url, shop=SHOP):  # noqa: F811
    engine = get_engine(url)
    with Session(engine) as session:
        row = get_shop(session, shop)
    engine.dispose()
    return row


def bearer(shop):
    url = f"https://{shop}"  # noqa: F811
    return {"Authorization": "Bearer " + token(dest=url, iss=f"{url}/admin")}


# --- install --------------------------------------------------------------------

def test_install_redirects_to_shopify(client):
    response = client.get("/auth/install", params={"shop": "A.myshopify.com"})
    target = urlsplit(response.headers["location"])
    assert (target.scheme, target.netloc, target.path) == ("https", SHOP, "/admin/oauth/authorize")
    query = {k: v[0] for k, v in parse_qs(target.query).items()}
    assert query["client_id"] == KEY and query["scope"] == "read_products,read_orders"
    assert query["redirect_uri"] == "https://app.test/auth/callback"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{STATE_COOKIE}={query['state']};") and len(query["state"]) >= 32
    assert all(flag in cookie for flag in ("HttpOnly", "Secure", "SameSite=lax", "Max-Age=600"))
    assert begin(client) != query["state"]


def test_install_refuses_other_hosts(client):
    response = client.get("/auth/install", params={"shop": "evil.com"})
    assert response.status_code == 400 and "location" not in response.headers


# --- callback -------------------------------------------------------------------

def test_complete_installation(client, shopify, url):  # noqa: F811
    response = finish(client, begin(client))
    assert response.status_code == 302
    assert response.headers["location"] == f"https://{SHOP}/admin/apps/{KEY}"
    assert ACCESS_TOKEN not in str(response.headers)
    request, = shopify.requests
    assert str(request.url) == f"https://{SHOP}/admin/oauth/access_token"
    assert dict(httpx.QueryParams(request.content.decode())) == {
        "client_id": KEY, "client_secret": SECRET, "code": "the-code", "expiring": "1"}
    shop = stored(url)
    assert shop.is_active and shop.scopes == "write_products,read_orders"
    assert ACCESS_TOKEN not in shop.encrypted_access_token
    assert decrypt_token(shop.encrypted_access_token) == ACCESS_TOKEN
    assert decrypt_token(shop.encrypted_refresh_token) == REFRESH_TOKEN
    left = shop.refresh_token_expires_at - shop.access_token_expires_at
    assert left == timedelta(seconds=7776000 - 3600)


def test_state_cannot_be_used_twice(client, shopify):
    state = begin(client)
    assert finish(client, state).status_code == 302
    assert finish(client, state).status_code == 403
    assert len(shopify.requests) == 1


@pytest.mark.parametrize("case", ["state", "no cookie", "hmac", "tampered", "domain"])
def test_invalid_callbacks_never_reach_shopify(client, shopify, url, case):  # noqa: F811
    state = begin(client)
    if case == "state":
        response = finish(client, "another-state")  # well signed, but not started here
    elif case == "no cookie":
        client.cookies.clear()
        response = finish(client, state)
    elif case == "hmac":
        response = finish(client, state, hmac="0" * 64)
    elif case == "tampered":
        response = finish(client, state, shop="b.myshopify.com", code="other")
        response = finish(client, state, code="other")
    else:
        response = finish(client, state, shop="evil.com")
    assert response.status_code == (400 if case == "domain" else 403)
    assert shopify.requests == [] and stored(url) is None


@pytest.mark.parametrize("answer", [
    httpx.Response(400, json={"error": "invalid_request"}), httpx.Response(200, text="<html>"),
    httpx.Response(200, json={"scope": "read_orders"}),
    httpx.Response(200, json={"access_token": "permanent", "scope": "read_orders"}),
    httpx.Response(200, json=["x"]),
    httpx.Response(302, headers={"location": "https://evil.com"}), httpx.ConnectTimeout("slow"),
], ids=["refused", "not json", "no token", "no refresh token", "a list", "redirect", "timeout"])
def test_failed_exchange_stores_nothing(client, shopify, url, answer):  # noqa: F811
    shopify.answer = answer
    response = finish(client, begin(client))
    assert response.status_code == 502 and SECRET not in response.text
    assert len(shopify.requests) == 1 and stored(url) is None


def test_missing_permissions_are_refused(client, shopify, url):  # noqa: F811
    shopify.answer = httpx.Response(200, json=TOKENS | {"scope": "read_products"})
    response = finish(client, begin(client))
    assert response.status_code == 403 and "read_orders" in response.text
    assert stored(url) is None


# --- API ------------------------------------------------------------------------

def upload(name, units):
    return {k: (f"{k}.csv", v, "text/csv") for k, v in files(name, units).items()}


def test_shops_only_see_their_own_data(client):
    one, two = "one.myshopify.com", "two.myshopify.com"
    for shop, units in ((one, 3), (two, 8)):
        install(client, shop)
        response = client.post("/ingest", files=upload(f"Shop {units}", units), headers=bearer(shop))
        assert response.json()["new_rows"] == {"products": 1, "sales": 30, "orders": 1}
    for shop, units in ((one, 3), (two, 8)):
        body = client.get("/products/A/forecast", headers=bearer(shop)).json()
        assert body["name"] == f"Shop {units}" and body["demand"]["observed_mean"] == units
        plan = client.post("/optimize", json={}, headers=bearer(shop)).json()
        assert [line["name"] for line in plan["orders"]] == [f"Shop {units}"]

    only_one = {"products": ("p.csv", b"sku,name,cost\nSECRET,Hidden,2", "text/csv")}
    assert client.post("/ingest", files=only_one, headers=bearer(one)).status_code == 200
    hidden = client.get("/products/SECRET/forecast", headers=bearer(two))
    assert hidden.status_code == 404  # the same answer as for one that does not exist
    sale = {"sales": ("s.csv", b"date,sku,sales\n2025-01-01,SECRET,4", "text/csv")}
    assert client.post("/ingest", files=sale, headers=bearer(two)).status_code == 422


ENDPOINTS = [("POST", "/ingest"), ("GET", "/products/A/forecast"), ("POST", "/optimize")]


@pytest.mark.parametrize("method, path", ENDPOINTS)
def test_every_endpoint_needs_a_valid_token(client, method, path):
    body = {"json": {}} if path == "/optimize" else {}
    for headers in ({}, {"Authorization": "Bearer nonsense"}, {"Authorization": "Basic YTpi"},
                    {"Authorization": "Bearer " + token(exp=1)},
                    {"Authorization": "Bearer " + token(aud="another-app")}):
        response = client.request(method, path, headers=headers, **body)
        assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
    assert client.request(method, path, headers=bearer(SHOP), **body).status_code == 403


def test_uninstalled_shop_is_refused(client, url):  # noqa: F811
    install(client, SHOP)
    assert client.get("/products/A/forecast", headers=bearer(SHOP)).status_code == 404
    engine = get_engine(url)
    with Session(engine) as session, session.begin():
        get_shop(session, SHOP).is_active = False
    engine.dispose()
    assert client.get("/products/A/forecast", headers=bearer(SHOP)).status_code == 403


def test_health_needs_no_token(client):
    assert client.get("/health").status_code == 200


# --- modes ----------------------------------------------------------------------

def test_local_mode_uses_the_default_shop(monkeypatch, tmp_path):
    for name in ("AUTH_MODE", "SHOPIFY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    client = TestClient(create_app(f"sqlite:///{(tmp_path / 'l.db').as_posix()}"))
    assert client.post("/ingest", files=upload("Local", 3)).status_code == 200
    assert client.get("/products/A/forecast").json()["name"] == "Local"
    response = client.get("/auth/install", params={"shop": SHOP}, follow_redirects=False)
    assert response.status_code == 503


@pytest.mark.parametrize("name, value", [
    ("SHOPIFY_API_SECRET", ""), ("TOKEN_ENCRYPTION_KEY", ""), ("TOKEN_ENCRYPTION_KEY", "bad"),
    ("AUTH_MODE", "shopfy"), ("SHOPIFY_APP_URL", "http://app.test"),
])
def test_wrong_configuration_stops_the_start(configured, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name):
        create_app("sqlite://")


def test_settings_do_not_show_the_secret(configured):
    assert SECRET not in repr(ShopifySettings.from_env())
