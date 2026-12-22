"""Shopify OAuth, and which shop each request belongs to.

``AUTH_MODE`` decides who can use the API:

* ``shopify``  every request needs the session token of an installed shop, and only sees its data
* ``local``    (default) NO authentication: every request is the default shop. Only for
  development and tests on a computer that nobody else can reach. Never deploy it.

Installation: ``GET /auth/install?shop=...`` sends the merchant to Shopify, and Shopify sends
them back to ``GET /auth/callback`` with a code that is exchanged for an access token. That token
lasts one hour; ``get_valid_access_token`` renews it when needed.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Annotated
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, Cookie, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.database import (
    Shop, clear_tokens, default_shop, get_shop, lock_shop, save_installation,
)
from src.shopify_security import (
    ConfigurationError, InvalidSessionTokenError, InvalidShopDomainError, TokenDecryptionError,
    check_encryption_key, decrypt_token, encrypt_token, validate_shop_domain, verify_oauth_hmac,
    verify_session_token,
)

logger = logging.getLogger(__name__)
AUTH_MODES = ("local", "shopify")
STATE_COOKIE = "shopify_oauth_state"
STATE_TTL = 600  # seconds to accept the permissions
TIMEOUT = 10  # seconds, for calls to Shopify
RENEW_BEFORE = timedelta(minutes=5)  # renew a token this long before it expires
RENEW_ATTEMPTS = 3


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ShopifySettings:
    """Credentials of the app in the Shopify Partner Dashboard."""

    api_key: str
    api_secret: str = field(repr=False)
    scopes: tuple[str, ...]
    app_url: str  # public address of this API

    @classmethod
    def from_env(cls) -> ShopifySettings:
        """Read the ``SHOPIFY_*`` variables; raise ``ConfigurationError`` if any is missing."""
        names = ("SHOPIFY_API_KEY", "SHOPIFY_API_SECRET", "SHOPIFY_SCOPES", "SHOPIFY_APP_URL")
        values = {name: os.environ.get(name, "").strip() for name in names}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ConfigurationError(f"Shopify is not configured: set {', '.join(missing)}")
        key, secret, scopes, url = values.values()
        parts = urlsplit(url)
        if parts.scheme != "https" and parts.hostname not in ("localhost", "127.0.0.1"):
            raise ConfigurationError("SHOPIFY_APP_URL must start with https://")
        return cls(key, secret, _split_scopes(scopes), url.rstrip("/"))


def _split_scopes(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))


def auth_mode() -> str:
    """Value of ``AUTH_MODE``; an unknown one is an error, not ``local``."""
    mode = os.environ.get("AUTH_MODE", "").strip().lower() or "local"
    if mode not in AUTH_MODES:
        raise ConfigurationError(f"AUTH_MODE must be one of {', '.join(AUTH_MODES)}")
    return mode


def check_configuration() -> str:
    """Return the mode, or raise if it could not work. Called once, when the API starts."""
    mode = auth_mode()
    if mode == "shopify":
        ShopifySettings.from_env()
        check_encryption_key()
    else:
        logger.warning("AUTH_MODE=local: the API has no authentication. Do not expose it.")
    return mode


# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------

def get_session(request: Request) -> Iterator[Session]:
    """Database session of one request."""
    with Session(request.app.state.get_engine()) as session:
        yield session


def get_http_client() -> Iterator[httpx.Client]:
    """Client for calls to Shopify; tests replace it."""
    with httpx.Client(timeout=TIMEOUT, follow_redirects=False) as client:
        yield client


_bearer = HTTPBearer(auto_error=False, description="Session token of Shopify App Bridge. "
                                                   "Not used when AUTH_MODE=local.")


def get_current_shop(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    db: Annotated[Session, Depends(get_session)],
) -> int:
    """``shop_id`` of the request: the only shop whose data it may read or write."""
    if request.app.state.auth_mode == "local":
        with db.begin():  # leaves the session ready for the transaction of the endpoint
            return default_shop(db).id
    challenge = {"WWW-Authenticate": "Bearer"}
    if credentials is None:
        raise HTTPException(401, "A Shopify session token is required", challenge)
    settings = ShopifySettings.from_env()
    try:
        identity = verify_session_token(
            credentials.credentials, api_key=settings.api_key, api_secret=settings.api_secret
        )
    except InvalidSessionTokenError as error:
        raise HTTPException(401, str(error), challenge) from None
    with db.begin():
        shop = get_shop(db, identity.shop_domain)
        if shop is None or not shop.is_active:
            raise HTTPException(403, "The app is not installed in this shop")
        return shop.id


# --------------------------------------------------------------------------
# OAuth
# --------------------------------------------------------------------------

router = APIRouter(prefix="/auth", tags=["shopify"])


def _shop_or_400(shop: str) -> str:
    try:
        return validate_shop_domain(shop)
    except InvalidShopDomainError as error:
        raise HTTPException(400, str(error)) from None


@router.get("/install", status_code=302, response_class=RedirectResponse)
def install(shop: Annotated[str, Query(description="my-store.myshopify.com")]) -> RedirectResponse:
    """Send the merchant to Shopify to accept the permissions."""
    shop = _shop_or_400(shop)
    settings = ShopifySettings.from_env()
    check_encryption_key()  # better now than after the merchant has accepted
    state = secrets.token_urlsafe(32)
    query = urlencode({
        "client_id": settings.api_key, "scope": ",".join(settings.scopes),
        "redirect_uri": f"{settings.app_url}/auth/callback", "state": state,
    })
    response = RedirectResponse(f"https://{shop}/admin/oauth/authorize?{query}", 302)
    response.set_cookie(STATE_COOKIE, state, max_age=STATE_TTL, path="/auth",
                        httponly=True, secure=True, samesite="lax")
    return response


@router.get("/callback", status_code=302, response_class=RedirectResponse)
def callback(
    request: Request,
    shop: str,
    code: Annotated[str, Query(min_length=1)],
    state: str,
    signature: Annotated[str, Query(alias="hmac")],
    db: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client, Depends(get_http_client)],
    expected_state: Annotated[str | None, Cookie(alias=STATE_COOKIE)] = None,
) -> RedirectResponse:
    """Finish the installation: verify the request, get the access token and store it encrypted."""
    shop = _shop_or_400(shop)
    settings = ShopifySettings.from_env()
    if not expected_state or not hmac.compare_digest(state.encode(), expected_state.encode()):
        raise HTTPException(403, "The installation was not started here or has expired")
    if not verify_oauth_hmac(request.query_params.multi_items(), settings.api_secret):
        raise HTTPException(403, "The request is not signed by Shopify")

    try:
        tokens = _request_tokens(client, settings, shop, code=code, expiring="1")
    except (TokenRejectedError, ShopifyUnavailableError):
        raise HTTPException(502, "Shopify did not return an access token") from None
    missing = _missing_scopes(settings.scopes, tokens.scopes)
    if missing:
        raise HTTPException(403, f"Permissions not granted: {', '.join(missing)}")
    with db.begin():
        save_installation(db, shop, scopes=",".join(tokens.scopes), **tokens.encrypted())
    response = RedirectResponse(f"https://{shop}/admin/apps/{settings.api_key}", 302)
    response.delete_cookie(STATE_COOKIE, path="/auth", httponly=True, secure=True, samesite="lax")
    return response


def _missing_scopes(requested: tuple[str, ...], granted: tuple[str, ...]) -> list[str]:
    """Writing implies reading, and Shopify then only lists ``write_*``."""
    implied = {"read_" + s.removeprefix("write_") for s in granted if s.startswith("write_")}
    return [scope for scope in requested if scope not in implied | set(granted)]


# --------------------------------------------------------------------------
# Access tokens
# --------------------------------------------------------------------------

class ShopifyConnectionError(RuntimeError):
    """The shop has no usable token: the merchant has to install the app again."""


class ShopifyUnavailableError(RuntimeError):
    """Shopify did not answer, or not as documented. Trying later may work."""


class TokenRejectedError(RuntimeError):
    """Shopify refused the code or the refresh token."""


@dataclass(frozen=True)
class TokenPair:
    """Answer of the token endpoint."""

    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    access_expires_at: datetime
    refresh_expires_at: datetime
    scopes: tuple[str, ...]

    def encrypted(self) -> dict:
        """Columns of ``shops``."""
        return {
            "encrypted_access_token": encrypt_token(self.access_token),
            "encrypted_refresh_token": encrypt_token(self.refresh_token),
            "access_token_expires_at": self.access_expires_at,
            "refresh_token_expires_at": self.refresh_expires_at,
        }


def _request_tokens(
    client: httpx.Client, settings: ShopifySettings, shop: str, **grant: str
) -> TokenPair:
    """Call the token endpoint once. Errors never include the request nor the answer."""
    asked_at = _now()  # before the call, so that the token never outlives what is stored
    try:
        response = client.post(f"https://{shop}/admin/oauth/access_token", data={
            "client_id": settings.api_key, "client_secret": settings.api_secret, **grant,
        }, headers={"Accept": "application/json"})
        if response.status_code == 401 and response.json().get("error") == "invalid_request":
            # Only this answer means a bad token. A wrong client secret is also a 401, and it
            # must not make every shop install again.
            logger.warning("%s refused the token", shop)
            raise TokenRejectedError("Shopify refused the token")
        response.raise_for_status()
        body = response.json()
        texts = [body[name] for name in ("access_token", "refresh_token", "scope")]
        if not all(isinstance(t, str) for t in texts) or not (texts[0] and texts[1]):
            raise ValueError("unexpected types")
        access, refresh = (
            asked_at + timedelta(seconds=float(body[name]))
            for name in ("expires_in", "refresh_token_expires_in")
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError,
            OverflowError) as error:
        logger.error("Token request to %s failed: %s", shop, type(error).__name__)
        raise ShopifyUnavailableError("Shopify did not return an access token") from None
    return TokenPair(texts[0], texts[1], access, refresh, _split_scopes(texts[2]))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(moment: datetime) -> datetime:
    """SQLite gives back dates without a time zone; they are UTC."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


_renewals: defaultdict[int, threading.Lock] = defaultdict(threading.Lock)


def get_valid_access_token(
    db: Session, shop_id: int, client: httpx.Client, *, force: bool = False
) -> str:
    """Access token of the shop, renewed first if it expires within ``RENEW_BEFORE``.

    ``force`` renews it in any case, for a token that Shopify has just refused. Call it outside
    a transaction. Raises ``ShopifyConnectionError`` if the merchant has to install again and
    ``ShopifyUnavailableError`` if Shopify does not answer and the token has already expired.
    """
    with db.begin():
        shop = db.get(Shop, shop_id, populate_existing=True)
        _check_connected(shop)
        seen = shop.encrypted_access_token
        if not force and not _expires_soon(shop):
            return _decrypt(seen)
    # One renewal at a time: threads wait here, and other processes for the row.
    with _renewals[shop_id]:
        with db.begin():
            shop = lock_shop(db, shop_id)
            _check_connected(shop)
            if shop.encrypted_access_token != seen and not _expires_soon(shop):
                return _decrypt(shop.encrypted_access_token)  # someone else renewed it
            try:
                tokens = _renew(shop, client)
            except ShopifyUnavailableError:
                if force or _utc(shop.access_token_expires_at) <= _now():
                    raise
                return _decrypt(shop.encrypted_access_token)  # it still has some minutes left
            if tokens is not None:
                for column, value in tokens.encrypted().items():
                    setattr(shop, column, value)
                shop.scopes = ",".join(tokens.scopes)
                return tokens.access_token
            clear_tokens(db, shop_id)  # committed before raising
    raise ShopifyConnectionError("Shopify access has expired: the app must be installed again")


def _check_connected(shop: Shop | None) -> None:
    if shop is None or not shop.is_active or not shop.encrypted_access_token:
        raise ShopifyConnectionError("This shop is not connected to Shopify: install the app")


def _expires_soon(shop: Shop) -> bool:
    expiry = shop.access_token_expires_at  # null for a token that does not expire
    return expiry is not None and _utc(expiry) - _now() <= RENEW_BEFORE


def _decrypt(encrypted: str) -> str:
    try:
        return decrypt_token(encrypted)
    except TokenDecryptionError:
        raise ShopifyConnectionError(
            "The stored token cannot be read: the app must be installed again"
        ) from None


def _renew(shop: Shop, client: httpx.Client) -> TokenPair | None:
    """New tokens, or None if the refresh token is no longer good."""
    expiry = shop.refresh_token_expires_at
    if not shop.encrypted_refresh_token or (expiry is not None and _utc(expiry) <= _now()):
        return None
    refresh_token = _decrypt(shop.encrypted_refresh_token)
    settings = ShopifySettings.from_env()
    for attempt in range(RENEW_ATTEMPTS):
        try:
            return _request_tokens(client, settings, shop.shop_domain,
                                   grant_type="refresh_token", refresh_token=refresh_token)
        except TokenRejectedError:
            return None
        except ShopifyUnavailableError:  # documented as safe to repeat with the same token
            if attempt == RENEW_ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")
