"""Encryption, shop domains, HMAC and session tokens."""

import hashlib
import hmac
import time

import jwt
import pytest
from cryptography.fernet import Fernet

from src.shopify_security import (
    ConfigurationError, InvalidSessionTokenError, InvalidShopDomainError, SessionToken,
    TokenDecryptionError, decrypt_token, encrypt_token, validate_shop_domain, verify_oauth_hmac,
    verify_session_token,
)

KEY, SECRET = "test-api-key", "test-api-secret-long-enough-for-hs256"


@pytest.fixture(autouse=True)
def encryption_key(monkeypatch):
    monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())


# --- encryption -----------------------------------------------------------------

def test_encryption_round_trip():
    encrypted = encrypt_token("shpat_example")
    assert "shpat_example" not in encrypted and encrypted != encrypt_token("shpat_example")
    assert decrypt_token(encrypted) == "shpat_example"


@pytest.mark.parametrize("damage", [
    lambda t: t[:-10] + "AAAAAAAAA=", lambda t: t[:20], lambda t: "", lambda t: "ñ" + t,
])
def test_corrupt_token(damage):
    with pytest.raises(TokenDecryptionError):
        decrypt_token(damage(encrypt_token("shpat_example")))


def test_another_key_cannot_decrypt(monkeypatch):
    encrypted = encrypt_token("shpat_example")
    monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    with pytest.raises(TokenDecryptionError, match="another key"):
        decrypt_token(encrypted)


@pytest.mark.parametrize("value, message", [
    (None, "is not set"), ("  ", "is not set"), ("too-short", "not a valid Fernet key"),
    ("ñ" * 44, "not a valid Fernet key"),
])
def test_missing_or_invalid_key(monkeypatch, value, message):
    monkeypatch.delenv("TOKEN_ENCRYPTION_KEY")
    if value is not None:
        monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", value)
    with pytest.raises(ConfigurationError, match=message) as error:
        encrypt_token("shpat_example")
    assert "too-short" not in str(error.value)


def test_empty_token_is_refused():
    with pytest.raises(ValueError):
        encrypt_token("")


# --- shop domain ----------------------------------------------------------------

@pytest.mark.parametrize("shop", ["my-store.myshopify.com", "1a.myshopify.com", "A.myshopify.com"])
def test_valid_domains(shop):
    assert validate_shop_domain(shop) == shop.lower()


@pytest.mark.parametrize("shop", [
    "", "myshopify.com", ".myshopify.com", "-a.myshopify.com", "a.b.myshopify.com",
    "a.myshopify.com.evil.com", "evil.com/a.myshopify.com", "evil.com#.myshopify.com",
    "a.myshopify.com\n", "a.myshopify.com/admin", "https://a.myshopify.com", "a@b.myshopify.com",
    "a_b.myshopify.com", "tiendá.myshopify.com", "amyshopify.com", "local.default",
    "a" * 300 + ".myshopify.com", None,
])
def test_invalid_domains(shop):
    with pytest.raises(InvalidShopDomainError):
        validate_shop_domain(shop)


# --- HMAC -----------------------------------------------------------------------

def signed(secret=SECRET, **params):
    message = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    digest = hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()
    return params | {"hmac": digest}


PARAMS = {"code": "abc", "host": "YWRtaW4=", "shop": "a.myshopify.com", "state": "s",
          "timestamp": "1700000000"}


def test_valid_hmac():
    params = signed(**PARAMS)
    assert verify_oauth_hmac(params, SECRET)
    assert verify_oauth_hmac(reversed(list(params.items())), SECRET)  # any order


@pytest.mark.parametrize("change", [
    {"shop": "b.myshopify.com"}, {"code": "abd"}, {"extra": "1"}, {"hmac": "0" * 64},
    {"hmac": ""}, {"hmac": "ñ"},
])
def test_tampered_hmac(change):
    assert not verify_oauth_hmac(signed(**PARAMS) | change, SECRET)


def test_hmac_with_another_secret_or_none():
    assert not verify_oauth_hmac(signed("other", **PARAMS), SECRET)
    assert not verify_oauth_hmac(signed("", **PARAMS), "")
    assert not verify_oauth_hmac(PARAMS, SECRET)


def test_hmac_refuses_repeated_and_glued_parameters():
    params = signed(**PARAMS)
    assert not verify_oauth_hmac([*params.items(), ("shop", "b.myshopify.com")], SECRET)
    glued = {k: v for k, v in params.items() if k != "host"} | {"code": "abc&host=YWRtaW4="}
    assert not verify_oauth_hmac(glued, SECRET)  # same text once joined, other parameters


# --- session token --------------------------------------------------------------

def token(secret=SECRET, algorithm="HS256", drop=(), **changes):
    now = int(time.time())
    claims = {
        "iss": "https://a.myshopify.com/admin", "dest": "https://a.myshopify.com", "aud": KEY,
        "sub": "42", "exp": now + 60, "nbf": now - 1, "iat": now - 1,
    } | changes
    return jwt.encode({k: v for k, v in claims.items() if k not in drop}, secret, algorithm)


def verify(text):
    return verify_session_token(text, api_key=KEY, api_secret=SECRET)


def test_valid_session_token():
    assert verify(token()) == SessionToken("a.myshopify.com", "42")


def test_expired_session_token():
    with pytest.raises(InvalidSessionTokenError, match="expired"):
        verify(token(exp=int(time.time()) - 60))


@pytest.mark.parametrize("text", [
    token(aud="another-app"), token(nbf=int(time.time()) + 600),
    token(secret="another-secret-long-enough-for-hs256"), token(algorithm="HS512"),
    token(secret=None, algorithm="none"), token(dest="https://evil.com"),
    token(dest="https://b.myshopify.com"), token(iss="https://b.myshopify.com/admin"),
    *(token(drop=[claim]) for claim in ("exp", "nbf", "aud", "iss", "dest")),
    token()[:-4] + "AAAA", "", "a.b.c",
], ids=["aud", "nbf", "signature", "algorithm", "unsigned", "dest", "other dest", "other iss",
        "no exp", "no nbf", "no aud", "no iss", "no dest", "tampered", "empty", "garbage"])
def test_invalid_session_tokens(text):
    with pytest.raises(InvalidSessionTokenError):
        verify(text)


def test_session_token_needs_a_secret():
    with pytest.raises(ConfigurationError):
        verify_session_token(token(), api_key=KEY, api_secret="")
