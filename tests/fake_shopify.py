"""A small Shopify for the tests: token endpoint and GraphQL with pages, filters and failures."""

import json
import re
from datetime import datetime, timedelta, timezone

import httpx


class FakeShopify:
    """Use it as the handler of ``httpx.MockTransport``."""

    def __init__(self):
        self.variants, self.orders = [], []
        self.timezone = "UTC"
        self.scope = "read_products,read_orders,read_all_orders"
        self.valid_tokens = {"access-0"}
        self.failures = []  # answers (or exceptions) for the next GraphQL queries
        self.token_failures = []
        self.queries, self.token_requests = [], []
        self.before_answer = lambda: None

    def http(self):
        """Client whose requests come here."""
        return httpx.Client(transport=httpx.MockTransport(self))

    # --- data -------------------------------------------------------------------

    def add_variant(self, number, sku=None, stock=10, **changes):
        self.variants.append({
            "id": f"gid://shopify/ProductVariant/{number}", "sku": sku, "title": "Default Title",
            "price": "15.00", "createdAt": "2020-01-01T00:00:00Z", "inventoryQuantity": stock,
            "inventoryPolicy": "DENY", "product": {"title": f"Product {number}"},
            "inventoryItem": {"tracked": True, "unitCost": {"amount": "10.0"}},
        } | changes)

    def add_order(self, number, when, *lines, **changes):
        """``lines``: (variant number, units) or (None, units, sku)."""
        self.orders.append({
            "id": f"gid://shopify/Order/{number}", "cancelledAt": None, "test": False,
            "processedAt": when.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "lines": [{
                "quantity": units, "currentQuantity": units, "sku": rest[0] if rest else None,
                "variant": {"id": f"gid://shopify/ProductVariant/{v}"} if v else None,
            } for v, units, *rest in lines],
        } | changes)

    # --- answers ----------------------------------------------------------------

    def __call__(self, request):
        if request.url.path == "/admin/oauth/access_token":
            return self._tokens(request)
        assert request.url.path == "/admin/api/2026-10/graphql.json"
        body = json.loads(request.content)
        self.queries.append(body)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        if request.headers["X-Shopify-Access-Token"] not in self.valid_tokens:
            return httpx.Response(401, json={"errors": "Invalid API key or access token"})
        self.before_answer()
        return httpx.Response(200, json={"data": self._data(**body)})

    def _tokens(self, request):
        self.token_requests.append(dict(httpx.QueryParams(request.content.decode())))
        if self.token_failures:
            failure = self.token_failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        number = len(self.token_requests)
        self.valid_tokens = {f"access-{number}"}
        return httpx.Response(200, json={
            "access_token": f"access-{number}", "scope": self.scope, "expires_in": 3600,
            "refresh_token": f"refresh-{number}", "refresh_token_expires_in": 7776000,
        })

    def _data(self, query, variables):
        if "ianaTimezone" in query:
            return {"shop": {"ianaTimezone": self.timezone}}
        if "productVariants" in query:
            return {"productVariants": page(self.variants, variables)}
        if "order(id" in query:
            order = next(o for o in self.orders if o["id"] == variables["id"])
            return {"order": {"lineItems": page(order["lines"], variables)}}
        since, until = re.findall(r"'([^']+)'", variables["filter"])
        found = [o for o in self.orders if since <= o["processedAt"] < until]
        result = page(sorted(found, key=lambda o: o["processedAt"]), variables)
        result["nodes"] = [
            {k: v for k, v in o.items() if k != "lines"}
            | {"lineItems": page(o["lines"], {"first": variables["lines"]})}
            for o in result["nodes"]
        ]
        return {"orders": result}


def page(nodes, variables):
    start = int(variables.get("after") or 0)
    end = start + variables["first"]
    return {"nodes": nodes[start:end],
            "pageInfo": {"hasNextPage": end < len(nodes), "endCursor": str(end)}}


def throttled(missing=200, rate=100):
    """The bucket has ``missing`` points less than the query needs."""
    return httpx.Response(200, json={
        "errors": [{"message": "Throttled", "extensions": {"code": "THROTTLED"}}],
        "extensions": {"cost": {"requestedQueryCost": 300, "throttleStatus": {
            "maximumAvailable": 2000, "currentlyAvailable": 300 - missing, "restoreRate": rate}}},
    })


def refused(code):
    return httpx.Response(200, json={"errors": [{"message": "x", "extensions": {"code": code}}]})


def days_ago(days, hour=12):
    """That hour of a past day, in UTC."""
    now = datetime.now(timezone.utc)
    return (now - timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)
