"""Fixtures shared by the tests of the Shopify sync and webhooks."""

from datetime import timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy.orm import Session

from src.database import get_engine, save_installation
from src.shopify_auth import _now
from src.shopify_security import encrypt_token
from tests.fake_shopify import FakeShopify
from tests.test_shopify_security import KEY, SECRET

SHOP, OTHER = "a.myshopify.com", "b.myshopify.com"


@pytest.fixture
def configured(monkeypatch):
    for name, value in {
        "AUTH_MODE": "shopify", "SHOPIFY_API_KEY": KEY, "SHOPIFY_API_SECRET": SECRET,
        "SHOPIFY_SCOPES": "read_products,read_orders", "SHOPIFY_APP_URL": "https://app.test",
        "TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def waits(monkeypatch):
    """Seconds waited, without waiting."""
    seconds = []
    monkeypatch.setattr("time.sleep", seconds.append)
    return seconds


@pytest.fixture
def shopify():
    return FakeShopify()


def connect(db, domain, expires=timedelta(hours=1), refresh_expires=timedelta(days=90),
            scopes="read_products,read_orders,read_all_orders"):
    with db.begin():
        return save_installation(
            db, domain, encrypt_token("access-0"), scopes,
            encrypted_refresh_token=encrypt_token("refresh-0"),
            access_token_expires_at=_now() + expires,
            refresh_token_expires_at=_now() + refresh_expires,
        )


@pytest.fixture
def db(url, configured):
    engine = get_engine(url)
    with Session(engine) as session:
        yield session
    engine.dispose()


@pytest.fixture
def shop_id(db):
    return connect(db, SHOP)
