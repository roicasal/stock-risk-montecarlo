"""Multi-product purchase plan under a budget and a storage limit, and excess stock.

**Decision.** How many units of each product to order today, all at once. The next chance to
order comes in ``review_days`` days, so today's order must last until that one arrives.

**What a unit is worth.** Two lead times are drawn in every Monte Carlo path: that of today's
order (it arrives at L1) and that of the next one (it arrives at review_days + L2). Without
ordering, the path loses A units between both arrivals. Units added at L1 are only touched when
the shelf would be empty, so ordering q loses exactly max(A - q, 0). One simulation per product
therefore prices every possible quantity.

**Cost of ordering q** (convex in q > 0):

* expected lost units, times the margin of each one;
* fixed order cost, plus holding the units until they are sold;
* minus the cost of the days covered, at the average daily cost of the EOQ policy. Without this
  term, a single order would look expensive because it saves the next one. When nothing is
  short, the best q > 0 is the economic order quantity and its net cost is 0.

**Service target.** If the budget and the space allow every product to reach the target, all of
them must, and what is left goes to the lots that lower the cost the most. If they do not, the
target is dropped and the total expected cost decides: the products kept are those that lose more
margin per euro (or cubic metre) when they are not ordered.

**Constraints.** Choosing one quantity per product with a shared budget and space is a
multiple-choice knapsack, solved to optimality as a MILP (``scipy.optimize.milp``, HiGHS).
Quantities are whole boxes and respect the minimum order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, sparse

from src.i18n import Notice
from src.simulation import (
    N_PATHS, DemandModel, LeadTimeModel, analyze_product, order_quantity,
)

DEFAULT_MARKUP = 0.5  # margin over cost when the product has no sale price
MAX_GRID = 4000  # quantities evaluated per product; beyond it, in steps of several boxes
MAX_CHOICES = 300  # quantities offered to the MILP per product
TOLERANCE = 1e-9


# --------------------------------------------------------------------------
# One product
# --------------------------------------------------------------------------

@dataclass
class PlanItem:
    """What the optimizer needs to know about one product."""

    product_id: str
    name: str
    unit_cost: float
    unit_margin: float  # lost with each unit not sold
    order_cost: float
    holding_rate: float  # per year, as a fraction of unit cost
    on_hand: int
    on_order: int
    unit_volume: float  # cubic metres; 0 if unknown
    min_order_qty: int  # already a multiple of order_multiple
    order_multiple: int
    mean_demand: float  # units per day
    reorder_point: int
    economic_lot: int
    safety_stock: float
    # Monte Carlo, without ordering today:
    shortage: np.ndarray  # units lost from L1 to the next arrival, one per path, sorted
    lost_before: float  # mean units lost before L1: no order can avoid them
    risk_before: float  # probability of a stockout before L1
    window_demand: float  # mean demand until the next arrival
    leftover: float  # mean stock when today's order arrives
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        self._tail = np.append(np.cumsum(self.shortage[::-1])[::-1], 0.0)

    def risk(self, quantity):
        """Probability of a stockout between the arrival of ``quantity`` and the next one."""
        n = len(self.shortage)
        return 1 - np.searchsorted(self.shortage, quantity, side="right") / n

    def lost_units(self, quantity):
        """Expected units lost after ordering ``quantity``, unavoidable ones left out."""
        first = np.searchsorted(self.shortage, quantity, side="right")
        n = len(self.shortage)
        return (self._tail[first] - (n - first) * np.asarray(quantity)) / n

    def fill_rate(self, quantity) -> float:
        """Units served over units demanded until the next arrival."""
        if self.window_demand <= 0:
            return 1.0
        return 1 - (self.lost_before + float(self.lost_units(quantity))) / self.window_demand

    def replenishment_cost(self, quantity) -> np.ndarray:
        """Order plus holding cost, minus the EOQ cost of the days covered."""
        q = np.asarray(quantity, dtype=float)
        if self.mean_demand <= 0:
            return np.where(q > 0, np.inf, 0.0)
        holding = self.holding_rate * self.unit_cost / 365
        daily = np.sqrt(2 * self.order_cost * holding * self.mean_demand)
        daily += holding * max(self.safety_stock, 0.0)  # carried under any policy
        cost = holding * (q**2 / 2 + q * self.leftover) - daily * q
        return np.where(q > 0, self.order_cost + cost / self.mean_demand, 0.0)

    def round_up(self, quantity: float) -> int:
        """Smallest order that can be placed for at least ``quantity`` units."""
        if quantity <= 0:
            return 0
        boxes = int(np.ceil(quantity / self.order_multiple - TOLERANCE))
        return max(boxes * self.order_multiple, self.min_order_qty)

    def round_down(self, quantity: float) -> int:
        """Largest order that can be placed without exceeding ``quantity`` units."""
        units = int(quantity / self.order_multiple + TOLERANCE) * self.order_multiple
        return units if units >= self.min_order_qty else 0


def _number(value, default: float) -> float:
    return default if value is None or pd.isna(value) else float(value)


def _simulate_window(
    demand: DemandModel, lead_time: LeadTimeModel, on_hand: int,
    pending: Sequence[tuple[int, int]], review_days: int, today_weekday: int, n_paths: int,
    seed: int,
) -> dict:
    """Simulate from tomorrow until the next order arrives, without ordering today."""
    rng = np.random.default_rng(seed)
    first = lead_time.sample(n_paths, rng)
    last = np.maximum(first, review_days + lead_time.sample(n_paths, rng))
    n_days, paths = int(last.max()), np.arange(n_paths)
    arrivals = np.zeros((n_days + 1, n_paths), dtype=np.int64)
    for age, quantity in pending:
        # An order that is still on its way took longer than its age. One later than any
        # seen before is expected tomorrow.
        remaining = lead_time.observed[lead_time.observed > age] - max(age, 0)
        remaining = remaining if len(remaining) else np.array([1])
        arrivals[np.minimum(rng.choice(remaining, n_paths), n_days), paths] += quantity

    weekdays = (today_weekday + 1 + np.arange(n_days)) % 7
    daily = demand.sample(np.broadcast_to(weekdays[:, None], (n_days, n_paths)), rng)
    stock = np.full(n_paths, on_hand, dtype=np.int64)
    in_transit = arrivals.sum(axis=0)
    before, after, leftover, total = (np.zeros(n_paths, dtype=np.int64) for _ in range(4))
    for day in range(1, n_days + 1):  # orders arrive at the end of the day
        wanted = np.where(day <= last, daily[day - 1], 0)
        served = np.minimum(wanted, stock)
        lost = wanted - served
        early = day <= first
        before += np.where(early, lost, 0)
        after += np.where(early, 0, lost)
        total += wanted
        stock += arrivals[day] - served
        in_transit -= arrivals[day]
        leftover = np.where(day == first, stock + in_transit, leftover)
    return dict(
        shortage=np.sort(after), lost_before=float(before.mean()),
        risk_before=float((before > 0).mean()), window_demand=float(total.mean()),
        leftover=float(leftover.mean()),
    )


def build_item(
    product: Mapping, demand: DemandModel, lead_time: LeadTimeModel, *, today_weekday: int,
    pending: Sequence[tuple[int, int]] = (), service_level: float = 0.95, review_days: int = 7,
    markup: float = DEFAULT_MARKUP, n_paths: int = N_PATHS, seed: int = 0,
) -> PlanItem:
    """Simulate one product.

    ``product`` is a row of the product master; price, volume, minimum order and box size are
    optional. ``pending`` lists the orders in transit as (days since ordered, units).
    ``markup`` values lost sales of products without a price.
    """
    if review_days < 1 or markup < 0:
        raise ValueError("review_days >= 1 and markup >= 0 are required")
    cost, stock = float(product["unit_cost"]), int(product["current_stock"])
    multiple = int(_number(product.get("order_multiple"), 1))
    minimum = int(_number(product.get("min_order_qty"), 1))
    volume = _number(product.get("unit_volume"), 0.0)
    if multiple < 1 or minimum < 1 or volume < 0:
        raise ValueError("order_multiple >= 1, min_order_qty >= 1 and unit_volume >= 0 required")
    metrics = analyze_product(
        demand, lead_time, unit_cost=cost, order_cost=product["order_cost"],
        holding_rate=product["holding_rate"], current_stock=stock, service_level=service_level,
        n_paths=n_paths, seed=seed,
    )
    return PlanItem(
        product_id=str(product["product_id"]), name=str(product["name"]), unit_cost=cost,
        unit_margin=max(0.0, _number(product.get("unit_price"), cost * (1 + markup)) - cost),
        order_cost=float(product["order_cost"]), holding_rate=float(product["holding_rate"]),
        on_hand=stock, on_order=int(sum(units for _, units in pending)), unit_volume=volume,
        min_order_qty=-(-minimum // multiple) * multiple, order_multiple=multiple,
        mean_demand=demand.mean, reorder_point=metrics.reorder_point,
        economic_lot=metrics.order_qty, safety_stock=metrics.safety_stock,
        **_simulate_window(demand, lead_time, stock, pending, review_days, today_weekday,
                           n_paths, seed + 3),
        warnings=list(metrics.warnings),
    )


@dataclass
class _Options:
    """Quantities worth considering for one product, from 0 to the best one, and their cost."""

    quantity: np.ndarray
    cost: np.ndarray
    target: int  # position of the smallest quantity that reaches the service target


def _options(item: PlanItem, service_level: float) -> _Options:
    """Evaluate every order that can be placed.

    The last option is the best one without shared limits: lowest cost among those that reach
    the target. A larger one costs more and uses more money and space.
    """
    if item.mean_demand <= 0:
        return _Options(np.zeros(1, dtype=np.int64), np.zeros(1), 0)
    top = item.round_up(max(item.shortage[-1], 1) + item.economic_lot + max(item.safety_stock, 0))
    boxes = (top - item.min_order_qty) // item.order_multiple + 1
    step = item.order_multiple * -(-boxes // MAX_GRID)
    grid = np.append(0, np.arange(item.min_order_qty, top + step, step))
    cost = item.replenishment_cost(grid) + item.unit_margin * item.lost_units(grid)
    target = int(np.argmax(item.risk(grid) <= 1 - service_level + TOLERANCE))
    best = target + int(np.argmin(cost[target:]))
    keep = np.linspace(0, best, min(best + 1, MAX_CHOICES)).round().astype(int)
    keep = np.unique(np.append(keep, target))
    return _Options(grid[keep], cost[keep], int(np.searchsorted(keep, target)))


# --------------------------------------------------------------------------
# All products
# --------------------------------------------------------------------------

@dataclass
class PurchasePlan:
    """Quantities to order today and how they compare with having no limits."""

    table: pd.DataFrame  # one row per product, highest margin at risk first
    max_budget: float | None
    max_volume: float | None
    service_level: float
    spend: float
    volume_used: float  # stock on hand and in transit, plus the plan
    volume_before: float
    target_met: bool  # every product reaches the service target
    extra_budget: float  # missing for every product to reach the target; 0 if none
    extra_volume: float
    ideal_spend: float  # what the plan would cost without limits
    is_optimal: bool  # False if the solver ran out of time (the plan is still valid)
    warnings: list[str] = field(default_factory=list)

    @property
    def quantities(self) -> np.ndarray:
        """Units per product, in the order of the table."""
        return self.table["order_qty"].to_numpy()

    @property
    def cut(self) -> pd.DataFrame:
        """Products left below the service target."""
        return self.table[self.table["status"].isin(["trimmed", "postponed"])]


def _solve(
    costs: list[np.ndarray], usage: list[tuple[list[np.ndarray], float]], time_limit: float
) -> tuple[list[int], bool]:
    """Pick one option per product with minimum cost; ``usage``: (use per option, limit)."""
    sizes = [len(c) for c in costs]
    ends = np.cumsum(sizes)
    owner = np.repeat(np.arange(len(costs)), sizes)
    one_each = sparse.csr_matrix((np.ones(ends[-1]), (owner, np.arange(ends[-1]))))
    rows = [np.concatenate(use) for use, _ in usage]
    limits = np.array([limit for _, limit in usage])
    allowed = limits.copy()
    while True:
        constraints = [optimize.LinearConstraint(one_each, 1, 1)]
        # Scaled to 1 so that the solver tolerance does not depend on the currency.
        # An option that does not fit by itself never does: excluded beforehand.
        fits = np.all([row <= limit + TOLERANCE for row, limit in zip(rows, limits)], axis=0)
        constraints += [
            optimize.LinearConstraint(np.where(fits, row, 0) / limit, -np.inf, 1.0)
            for row, limit in zip(rows, allowed) if limit > 0
        ]
        solution = optimize.milp(
            np.concatenate(costs), integrality=np.ones(ends[-1]),
            bounds=optimize.Bounds(0, fits.astype(float)), constraints=constraints,
            options={"time_limit": time_limit, "mip_rel_gap": 1e-6},
        )
        if solution.x is None:
            raise RuntimeError(f"The purchase plan could not be solved: {solution.message}")
        picks = [int(np.argmax(part)) for part in np.split(solution.x, ends[:-1])]
        chosen = np.array(picks) + ends - sizes
        excess = np.array([row[chosen].sum() for row in rows]) - limits
        if (excess <= TOLERANCE).all():
            return picks, solution.status == 0
        # The solver accepts tiny violations; a budget does not.
        allowed = np.maximum(allowed - 2 * np.maximum(excess, 0), 0)


def optimize_portfolio(
    items: Sequence[PlanItem], *, max_budget: float | None = None,
    max_volume: float | None = None, service_level: float = 0.95, time_limit: float = 30.0,
) -> PurchasePlan:
    """Order quantities with the lowest expected cost within the budget and the space.

    ``max_budget`` limits the purchase value of today's orders. ``max_volume`` (cubic metres)
    limits what is in stock and in transit plus the new orders, as if nothing were sold before
    they arrive: the warehouse never overflows. ``None`` means no limit.
    """
    if not 0 < service_level < 1:
        raise ValueError("service_level must be in (0, 1)")
    if any(limit is not None and not limit >= 0 for limit in (max_budget, max_volume)):
        raise ValueError("budget and space cannot be negative")
    items = list(items)
    warnings: list[str] = []
    before = float(sum((i.on_hand + i.on_order) * i.unit_volume for i in items))
    free = np.inf if max_volume is None else max_volume - before
    if free < 0:
        warnings.append(Notice("plan.overfull", used=before, limit=max_volume))
        free = 0.0
    unknown = sum(i.unit_volume == 0 for i in items)
    if max_volume is not None and unknown:
        warnings.append(Notice("plan.no_volume", n=unknown))

    options = [_options(item, service_level) for item in items]
    ideal = np.array([o.quantity[-1] for o in options], dtype=np.int64)
    target = np.array([o.quantity[o.target] for o in options], dtype=np.int64)
    cost = np.array([i.unit_cost for i in items], dtype=float)
    volume = np.array([i.unit_volume for i in items], dtype=float)
    budget = np.inf if max_budget is None else float(max_budget)

    def fits(quantities: np.ndarray) -> bool:
        return (quantities @ cost <= budget + TOLERANCE
                and quantities @ volume <= free + TOLERANCE)

    quantities, is_optimal = ideal, True
    if not fits(ideal):
        # The target is binding only if it is within reach for all products at once.
        first = [o.target if fits(target) else 0 for o in options]
        usage = [
            ([o.quantity[k:] * use for o, k, use in zip(options, first, uses)], limit)
            for uses, limit in ((cost, budget), (volume, free)) if np.isfinite(limit)
        ]
        picks, is_optimal = _solve([o.cost[k:] for o, k in zip(options, first)], usage, time_limit)
        quantities = np.array(
            [o.quantity[k + pick] for o, k, pick in zip(options, first, picks)], dtype=np.int64
        )

    status = np.select(
        [ideal == 0, quantities == ideal, quantities >= target, quantities > 0],
        ["not_needed", "full", "smaller_lot", "trimmed"], "postponed",
    )
    table = pd.DataFrame({
        "name": [i.name for i in items],
        "on_hand": [i.on_hand for i in items],
        "on_order": [i.on_order for i in items],
        "ideal_qty": ideal,
        "target_qty": target,
        "order_qty": quantities,
        "status": status,
        "spend": quantities * cost,
        "volume": quantities * volume,
        "risk_without": [float(i.risk(0)) for i in items],
        "risk_after": [float(i.risk(q)) for i, q in zip(items, quantities)],
        "risk_before_arrival": [i.risk_before for i in items],
        "margin_at_risk": [float(i.lost_units(0)) * i.unit_margin for i in items],
        "margin_lost": [
            float(i.lost_units(q)) * i.unit_margin for i, q in zip(items, quantities)
        ],
        "missing_spend": np.maximum(target - quantities, 0) * cost,  # to reach the target
    }, index=pd.Index([i.product_id for i in items], name="product_id"))
    return PurchasePlan(
        table=table.sort_values("margin_at_risk", ascending=False, kind="stable"),
        max_budget=max_budget, max_volume=max_volume, service_level=service_level,
        spend=float(quantities @ cost), volume_before=before,
        volume_used=before + float(quantities @ volume),
        target_met=bool((quantities >= target).all()),
        extra_budget=max(0.0, float(target @ cost) - budget),
        extra_volume=max(0.0, float(target @ volume) - free),
        ideal_spend=float(ideal @ cost), is_optimal=is_optimal, warnings=warnings,
    )


# --------------------------------------------------------------------------
# Comparison with one policy per product
# --------------------------------------------------------------------------

def independent_orders(items: Sequence[PlanItem]) -> np.ndarray:
    """Orders of the reorder point and EOQ of each product, ignoring any shared limit."""
    return np.array([
        i.round_up(int(order_quantity(i.on_hand + i.on_order, i.reorder_point, i.economic_lot)))
        if i.mean_demand > 0 else 0 for i in items
    ], dtype=np.int64)


def trim_evenly(
    items: Sequence[PlanItem], quantities: np.ndarray, max_budget: float | None,
    max_volume: float | None,
) -> np.ndarray:
    """Cut every order by the same percentage until they fit: what one would do by hand."""
    cost = np.array([i.unit_cost for i in items])
    volume = np.array([i.unit_volume for i in items])
    before = sum((i.on_hand + i.on_order) * i.unit_volume for i in items)
    budget = np.inf if max_budget is None else max_budget
    free = np.inf if max_volume is None else max(max_volume - before, 0.0)

    def scaled(share: float) -> np.ndarray:
        return np.array([i.round_down(share * q) for i, q in zip(items, quantities)], np.int64)

    def fits(q: np.ndarray) -> bool:
        return q @ cost <= budget + TOLERANCE and q @ volume <= free + TOLERANCE

    low, high = 0.0, 1.0
    if fits(scaled(high)):
        return scaled(high)
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if fits(scaled(middle)) else (low, middle)
    return scaled(low)


def compare_policies(items: Sequence[PlanItem], plan: PurchasePlan) -> pd.DataFrame:
    """Same scenarios, four policies: one row each.

    ``fill_rate`` weights products by the value of their demand at sale price. ``margin_lost``
    is the expected loss until the next order arrives, and ``margin_saved`` how much of it each
    policy avoids compared with ordering nothing. Losses before today's orders can arrive are
    the same for all and are left out of both.
    """
    items = list(items)
    cost = np.array([i.unit_cost for i in items])
    volume = np.array([i.unit_volume for i in items])
    margin = np.array([i.unit_margin for i in items])
    value = np.array([i.mean_demand for i in items]) * (cost + margin)
    independent = independent_orders(items)
    policies = {
        "nothing": np.zeros(len(items), dtype=np.int64),
        "independent": independent,
        "trimmed": trim_evenly(items, independent, plan.max_budget, plan.max_volume),
        "optimized": plan.table["order_qty"].reindex([i.product_id for i in items]).to_numpy(),
    }
    rows = {}
    for name, q in policies.items():
        lost = np.array([float(i.lost_units(k)) for i, k in zip(items, q)])
        fill = np.array([i.fill_rate(k) for i, k in zip(items, q)])
        risk = np.array([float(i.risk(k)) for i, k in zip(items, q)])
        used = plan.volume_before + float(q @ volume)
        fits = (plan.max_budget is None or q @ cost <= plan.max_budget + TOLERANCE) and (
            plan.max_volume is None or used <= max(plan.max_volume, plan.volume_before) + TOLERANCE
        )
        rows[name] = {
            "spend": float(q @ cost), "volume_used": used, "fits": bool(fits),
            "fill_rate": float(fill @ value / value.sum()) if value.sum() > 0 else 1.0,
            "margin_lost": float(lost @ margin),
            "below_target": int((risk > 1 - plan.service_level + TOLERANCE).sum()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("policy")
    table["margin_saved"] = table.loc["nothing", "margin_lost"] - table["margin_lost"]
    return table


# --------------------------------------------------------------------------
# Excess stock
# --------------------------------------------------------------------------

def find_excess_stock(items: Sequence[PlanItem], max_cover_days: float = 60) -> pd.DataFrame:
    """Products whose stock on hand covers more than ``max_cover_days`` of expected demand.

    Only what could go without hurting service counts as excess: at least the reorder point is
    kept, which matters for slow movers with long lead times. Without demand, all stock is
    excess and its cover is infinite.
    """
    if max_cover_days <= 0:
        raise ValueError("max_cover_days must be > 0")
    rows = []
    for i in items:
        cover = i.on_hand / i.mean_demand if i.mean_demand > 0 else np.inf
        keep = 0.0
        if i.mean_demand > 0:
            keep = max(max_cover_days * i.mean_demand, i.reorder_point)
        excess = int(np.floor(i.on_hand - keep))
        if excess > 0:
            rows.append({
                "product_id": i.product_id, "name": i.name, "on_hand": i.on_hand,
                "cover_days": cover, "excess_units": excess,
                "capital": i.on_hand * i.unit_cost, "releasable_capital": excess * i.unit_cost,
                "annual_holding_saving": excess * i.unit_cost * i.holding_rate,
                "releasable_volume": excess * i.unit_volume,
            })
    columns = ["product_id", "name", "on_hand", "cover_days", "excess_units", "capital",
               "releasable_capital", "annual_holding_saving", "releasable_volume"]
    table = pd.DataFrame(rows, columns=columns).set_index("product_id")
    return table.sort_values("releasable_capital", ascending=False)
