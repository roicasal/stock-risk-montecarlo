"""Shopify OAuth, and which shop each request belongs to.

``AUTH_MODE`` decides who can use the API:

* ``shopify``  every request needs the session token of an installed shop, and only sees its data
* ``local``    (default) NO authentication: every request is the default shop. Only for
  development and tests on a computer that nobody else can reach. Never deploy it.

Installation: ``GET /auth/install?shop=...`` sends the merchant to Shopify, and Shopify sends
them back to ``GET /auth/callback`` with a code that is exchanged for an access token.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, Cookie, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.database import default_shop, get_shop, save_installation
from src.shopify_security import (
    ConfigurationError, InvalidSessionTokenError, InvalidShopDomainError, check_encryption_key,
    encrypt_token, validate_shop_domain, verify_oauth_hmac, verify_session_token,
)

logger = logging.getLogger(__name__)
AUTH_MODES = ("local", "shopify")
STATE_COOKIE = "shopify_oauth_state"
STATE_TTL = 600  # seconds to accept the permissions
TIMEOUT = 10  # seconds, for calls to Shopify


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

    token, granted = _exchange_code(client, settings, shop, code)
    missing = _missing_scopes(settings.scopes, granted)
    if missing:
        raise HTTPException(403, f"Permissions not granted: {', '.join(missing)}")
    with db.begin():
        save_installation(db, shop, encrypt_token(token), ",".join(granted))
    response = RedirectResponse(f"https://{shop}/admin/apps/{settings.api_key}", 302)
    response.delete_cookie(STATE_COOKIE, path="/auth", httponly=True, secure=True, samesite="lax")
    return response


def _exchange_code(
    client: httpx.Client, settings: ShopifySettings, shop: str, code: str
) -> tuple[str, tuple[str, ...]]:
    """Access token and granted scopes."""
    try:
        response = client.post(f"https://{shop}/admin/oauth/access_token", json={
            "client_id": settings.api_key, "client_secret": settings.api_secret, "code": code,
        })
        response.raise_for_status()
        body = response.json()
        token, scopes = body["access_token"], body["scope"]
        if not (isinstance(token, str) and token and isinstance(scopes, str)):
            raise ValueError("unexpected types")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        # The answer or the request may hold secrets: only the type is told.
        logger.error("Token exchange with %s failed: %s", shop, type(error).__name__)
        raise HTTPException(502, "Shopify did not return an access token") from None
    return token, _split_scopes(scopes)


def _missing_scopes(requested: tuple[str, ...], granted: tuple[str, ...]) -> list[str]:
    """Writing implies reading, and Shopify then only lists ``write_*``."""
    implied = {"read_" + s.removeprefix("write_") for s in granted if s.startswith("write_")}
    return [scope for scope in requested if scope not in implied | set(granted)]
