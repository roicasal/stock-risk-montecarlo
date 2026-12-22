"""Webhooks of Shopify: uninstallation, new orders and the three mandatory privacy topics.

Every request is checked against ``X-Shopify-Hmac-Sha256`` with the raw body, before parsing it.
The signature covers the body only, not the headers. So, the shop is taken from the body when it
is there, which is the case of every webhook that deletes something.

A signed webhook of an unknown shop is acknowledged and ignored: Shopify would repeat it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from src.database import (
    Shop, ShopifyOrderLine, delete_shop, get_shop, lock_shop, mark_uninstalled,
)
from src.shopify_auth import ShopifySettings, get_session
from src.shopify_security import InvalidShopDomainError, validate_shop_domain
from src.shopify_sync import (
    Line, Order, day_totals, numeric_id, product_finder, save_days, save_order,
)

logger = logging.getLogger(__name__)
MAX_BODY = 20 * 2**20  # bytes
router = APIRouter(prefix="/webhooks", tags=["shopify"], responses={
    401: {"description": "The signature is missing or not valid"},
})


class Acknowledgement(BaseModel):
    """Answer to Shopify, which only looks at the status code."""

    status: str  # "done" or "ignored"


DONE, IGNORED = Acknowledgement(status="done"), Acknowledgement(status="ignored")


def verify_webhook_hmac(body: bytes, signature: str | None, secret: str) -> bool:
    """Whether Shopify signed this body, compared in constant time."""
    if not signature or not secret:
        return False
    digest = hmac.new(secret.encode(), body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(digest), signature.encode())


async def signed_payload(request: Request) -> dict:
    """Body of a verified webhook. Without a configured secret, ``ConfigurationError``."""
    secret = ShopifySettings.from_env().api_secret
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            raise HTTPException(413, "The body is too large")
    if not verify_webhook_hmac(bytes(body), request.headers.get("X-Shopify-Hmac-Sha256"), secret):
        raise HTTPException(401, "The signature is not valid")
    try:
        payload = json.loads(bytes(body))
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise HTTPException(401, "The body is not a JSON object")
    return payload


Payload = Annotated[dict, Depends(signed_payload)]
Database = Annotated[Session, Depends(get_session)]


def _domain(value: object) -> str:
    try:
        return validate_shop_domain(value)
    except InvalidShopDomainError:
        raise HTTPException(400, "The shop is missing or not valid") from None


def _triggered_at(request: Request) -> datetime:
    """When it happened: a webhook may arrive hours later."""
    try:
        text = request.headers.get("X-Shopify-Triggered-At", "")
        moment = datetime.fromisoformat(text[:19]).replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)
    return min(moment, datetime.now(timezone.utc))


def _installed_later(shop: Shop, moment: datetime) -> bool:
    """The merchant came back after the event, so it must not touch the new installation."""
    installed = shop.installed_at
    if installed.tzinfo is None:
        installed = installed.replace(tzinfo=timezone.utc)
    return shop.is_active and moment < installed.replace(microsecond=0)


def _locked(db: Session, domain: str) -> Shop | None:
    shop = get_shop(db, domain)
    return lock_shop(db, shop.id) if shop else None


@router.post("/app/uninstalled")
def app_uninstalled(request: Request, payload: Payload, db: Database) -> Acknowledgement:
    """Deactivate the shop and delete its tokens. Its data waits for ``shop/redact``."""
    when = _triggered_at(request)
    with db.begin():
        shop = _locked(db, _domain(payload.get("myshopify_domain")))
        if shop is None or not shop.is_active or _installed_later(shop, when):
            return IGNORED
        mark_uninstalled(db, shop.id, when)
    return DONE


@router.post("/orders/create")
def orders_create(request: Request, payload: Payload, db: Database) -> Acknowledgement:
    """Add an order to the sales of its day. Receiving it again changes nothing."""
    domain = _domain(request.headers.get("X-Shopify-Shop-Domain"))  # not in the body
    try:
        placed = datetime.fromisoformat(
            (payload.get("processed_at") or payload["created_at"]).replace("Z", "+00:00")
        )
        if placed.tzinfo is None:
            raise ValueError("no time zone")
        order = Order(numeric_id(payload["id"]), placed.date(), tuple(
            Line(str(line["variant_id"]) if line.get("variant_id") else None,
                 line.get("sku") or "", int(line["quantity"]),
                 max(0, int(line["quantity"]) - int(line.get("current_quantity",
                                                             line["quantity"]))))
            for line in payload["line_items"]
        ))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise HTTPException(400, "The order is not readable") from None
    if payload.get("test") or payload.get("cancelled_at"):
        return IGNORED
    now = datetime.now(timezone.utc)
    today = now.astimezone(placed.tzinfo).date()  # Shopify uses the time zone of the shop
    with db.begin():
        shop = _locked(db, domain)
        if shop is None or not shop.is_active:
            return IGNORED
        first = db.scalar(
            select(func.min(ShopifyOrderLine.day)).where(ShopifyOrderLine.shop_id == shop.id)
        )
        if first is not None and order.day < first:
            return IGNORED  # before the synced period: the rest of that day is not known
        find = product_finder(db, shop.id)
        save_order(db, shop.id, order, find, now)
        products = {find(line) for line in order.lines}
        totals = day_totals(db, shop.id, order.day)
        days = [
            {"product_id": row.product_id, "date": row.date, "units_sold": int(row.units_sold),
             "units_returned": int(row.units_returned), "is_censored": row.date >= today,
             "closing_stock": None}
            for row in totals.itertuples(index=False)
            if row.date == order.day and row.product_id in products
        ]
        save_days(db, shop.id, days)
    return DONE if days else IGNORED  # products that the next sync will bring


# --- privacy ----------------------------------------------------------------------

@router.post("/customers/data_request")
def customers_data_request(payload: Payload, db: Database) -> Acknowledgement:
    """A customer asks for their data.

    No name, email, address nor customer identifier is ever stored. The only data related to a
    customer are the units of each product in their orders, which the log counts so that the
    merchant can be answered within the 30 days that Shopify gives.
    """
    domain = _domain(payload.get("shop_domain"))
    with db.begin():
        shop = get_shop(db, domain)
        if shop is None:
            return IGNORED
        lines = db.scalar(select(func.count()).select_from(ShopifyOrderLine).where(
            ShopifyOrderLine.shop_id == shop.id,
            ShopifyOrderLine.order_id.in_(_order_ids(payload, "orders_requested")),
        ))
    request_id = (payload.get("data_request") or {}).get("id")
    logger.warning("Privacy request %s of %s: %d order lines stored; answer the merchant",
                   request_id if isinstance(request_id, int) else "?", domain, lines)
    return DONE


@router.post("/customers/redact")
def customers_redact(payload: Payload, db: Database) -> Acknowledgement:
    """Cut the link between the orders of a customer and the units sold."""
    with db.begin():
        shop = _locked(db, _domain(payload.get("shop_domain")))
        if shop is None:
            return IGNORED
        for order_id in _order_ids(payload, "orders_to_redact"):
            db.execute(update(ShopifyOrderLine).where(
                ShopifyOrderLine.shop_id == shop.id, ShopifyOrderLine.order_id == order_id
            ).values(order_id=f"redacted-{uuid.uuid4()}"))
    return DONE


@router.post("/shop/redact")
def shop_redact(request: Request, payload: Payload, db: Database) -> Acknowledgement:
    """Delete the shop and every row it has. Sent 48 hours after uninstalling."""
    when = _triggered_at(request)
    with db.begin():
        shop = _locked(db, _domain(payload.get("shop_domain")))
        if shop is None or _installed_later(shop, when):
            return IGNORED
        delete_shop(db, shop.id)
    return DONE


def _order_ids(payload: dict, name: str) -> list[str]:
    ids = payload.get(name) or []
    if not isinstance(ids, list):
        raise HTTPException(400, f"{name} is not a list")
    return [numeric_id(order_id) for order_id in ids]
