"""Security primitives of the Shopify app: token encryption and verification of requests.

Nothing here touches the network or the database. Error messages never include secrets.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import jwt
from cryptography.fernet import Fernet, InvalidToken

ENCRYPTION_KEY_VARIABLE = "TOKEN_ENCRYPTION_KEY"
CLOCK_LEEWAY = 5  # seconds of difference allowed with the clock of Shopify
_SHOP_DOMAIN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-]*\.myshopify\.com", re.ASCII)


class ConfigurationError(RuntimeError):
    """A setting is missing or not valid."""


class TokenDecryptionError(ValueError):
    """A stored token is corrupt or was encrypted with another key."""


class InvalidShopDomainError(ValueError):
    """The domain is not that of a Shopify shop."""


class InvalidSessionTokenError(ValueError):
    """The session token does not prove who is asking."""


# --------------------------------------------------------------------------
# Encryption of access tokens
# --------------------------------------------------------------------------

def _fernet() -> Fernet:
    key = os.environ.get(ENCRYPTION_KEY_VARIABLE, "").strip()
    how = ('create one with: python -c "from cryptography.fernet import Fernet; '
           'print(Fernet.generate_key().decode())"')
    if not key:
        raise ConfigurationError(f"{ENCRYPTION_KEY_VARIABLE} is not set; {how}")
    try:
        return Fernet(key)
    except ValueError:
        raise ConfigurationError(
            f"{ENCRYPTION_KEY_VARIABLE} is not a valid Fernet key; {how}"
        ) from None


def check_encryption_key() -> None:
    """Raise ``ConfigurationError`` if tokens could not be encrypted."""
    _fernet()


def encrypt_token(token: str) -> str:
    """Encrypt an access token with the key in ``TOKEN_ENCRYPTION_KEY``."""
    if not token:
        raise ValueError("The token is empty")
    return _fernet().encrypt(token.encode()).decode("ascii")


def decrypt_token(encrypted: str) -> str:
    """Reverse ``encrypt_token``; any change in the text is detected."""
    fernet = _fernet()
    try:
        return fernet.decrypt(encrypted.encode()).decode()
    except InvalidToken:
        raise TokenDecryptionError(
            "The stored token is corrupt or was encrypted with another key"
        ) from None


# --------------------------------------------------------------------------
# Requests from Shopify
# --------------------------------------------------------------------------

def validate_shop_domain(shop: str) -> str:
    """Return the domain in lower case, or raise ``InvalidShopDomainError``.

    The server calls this host and redirects to it, so nothing else may get through.
    """
    # fullmatch: with "$", a domain followed by a line break would be accepted.
    if not isinstance(shop, str) or len(shop) > 255 or not _SHOP_DOMAIN.fullmatch(shop):
        raise InvalidShopDomainError("The shop must look like my-store.myshopify.com")
    return shop.lower()


def oauth_hmac(params: Iterable[tuple[str, str]], secret: str) -> str:
    """Signature that Shopify gives to the query of an OAuth redirect."""
    def escape(text: str) -> str:
        return text.replace("%", "%25").replace("&", "%26")

    message = "&".join(sorted(
        f"{escape(name).replace('=', '%3D')}={escape(value)}"
        for name, value in params if name != "hmac"
    ))
    return hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()


def verify_oauth_hmac(
    params: Mapping[str, str] | Iterable[tuple[str, str]], secret: str
) -> bool:
    """Whether the query (already decoded, ``hmac`` included) was signed by Shopify.

    A repeated parameter is refused: it could be signed with one value and read with another.
    """
    pairs = list(params.items() if isinstance(params, Mapping) else params)
    values = dict(pairs)
    if not secret or len(values) != len(pairs) or not values.get("hmac"):
        return False
    return hmac.compare_digest(oauth_hmac(pairs, secret).encode(), values["hmac"].encode())


@dataclass(frozen=True)
class SessionToken:
    """Verified identity of a request from the embedded app."""

    shop_domain: str
    user_id: str | None


def verify_session_token(token: str, *, api_key: str, api_secret: str) -> SessionToken:
    """Verify the JWT that Shopify App Bridge adds to every request.

    Checks the signature (HS256 only), ``exp``, ``nbf``, that it was issued for this app
    (``aud``) and that ``iss`` and ``dest`` name the same shop.
    """
    if not api_key or not api_secret:
        raise ConfigurationError("SHOPIFY_API_KEY and SHOPIFY_API_SECRET are not set")
    try:
        claims = jwt.decode(
            token, api_secret, algorithms=["HS256"], audience=api_key, leeway=CLOCK_LEEWAY,
            options={"require": ["exp", "nbf", "aud", "iss", "dest"]},
        )
    except jwt.ExpiredSignatureError:
        raise InvalidSessionTokenError("The session token has expired") from None
    except jwt.PyJWTError:
        raise InvalidSessionTokenError("The session token is not valid") from None
    try:
        shop = validate_shop_domain(str(claims["dest"]).removeprefix("https://"))
    except InvalidShopDomainError:
        raise InvalidSessionTokenError("The session token is not valid") from None
    if str(claims["iss"]).lower() != f"https://{shop}/admin":
        raise InvalidSessionTokenError("The session token is not valid")
    return SessionToken(shop, claims.get("sub"))
