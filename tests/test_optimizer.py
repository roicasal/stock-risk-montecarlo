"""Multi-product plan: constraints, priorities, optimality and excess stock."""

from itertools import product as combinations

import numpy as np
import pytest

from src.optimizer import (
    PlanItem, _options, _simulate_window, build_item, compare_policies, find_excess_stock,
    independent_orders, optimize_portfolio, trim_evenly,
)
from src.simulation import DemandModel, LeadTimeModel, fit_lead_time


def item(pid="A", *, mean=10.0, days=14, seed=0, **changes):
    """Product without a real simulation: Poisson shortage over ``days`` days."""
    rng = np.random.default_rng(seed)
    values = dict(
        product_id=pid, name=f"Product {pid}", unit_cost=5.0, unit_margin=2.5, order_cost=20.0,
        holding_rate=0.25, on_hand=0, on_order=0, unit_volume=0.01, min_order_qty=1,
        order_multiple=1, mean_demand=mean, reorder_point=int(5 * mean),
        economic_lot=int(20 * mean), safety_stock=2 * mean,
        shortage=np.sort(rng.poisson(mean * days, 2000)), lost_before=0.0, risk_before=0.0,
        leftover=0.0,
    )
    values |= changes
    values.setdefault("window_demand", float(values["shortage"].mean()))  # nothing on hand
    return PlanItem(**values)


def random_items(seed, n=8):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        multiple = int(rng.choice([1, 6, 12, 25]))
        items.append(item(
            f"P{i}", mean=float(rng.uniform(0.2, 30)), seed=i, unit_cost=float(rng.uniform(1, 80)),
            unit_margin=float(rng.uniform(0, 40)), unit_volume=float(rng.uniform(0, 0.05)),
            on_hand=int(rng.integers(0, 40)), order_multiple=multiple,
            min_order_qty=multiple * int(rng.integers(1, 5)),
        ))
    return items


# --- constraints -----------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("share", [0.0, 0.02, 0.3, 0.8, 2.0])
def test_limits_and_lots_are_never_violated(seed, share):
    items = random_items(seed)
    free = optimize_portfolio(items)
    budget = share * free.spend
    capacity = free.volume_before + share * (free.volume_used - free.volume_before)
    for limits in ({"max_budget": budget}, {"max_volume": capacity},
                   {"max_budget": budget, "max_volume": capacity}):
        plan = optimize_portfolio(items, **limits)
        quantities = plan.table["order_qty"].loc[[i.product_id for i in items]]
        assert sum(i.unit_cost * q for i, q in zip(items, quantities)) <= budget + 1e-6 \
            or "max_budget" not in limits
        assert plan.volume_used <= capacity + 1e-9 or "max_volume" not in limits
        for i, q in zip(items, quantities):
            assert q % i.order_multiple == 0 and (q == 0 or q >= i.min_order_qty)
        assert plan.spend == pytest.approx(plan.table["spend"].sum())


def test_enough_money_gives_the_best_lot_of_each_product():
    items = random_items(1)
    plan = optimize_portfolio(items, max_budget=1e9, max_volume=1e9)
    assert plan.target_met and plan.extra_budget == plan.extra_volume == 0 and plan.cut.empty
    assert set(plan.table["status"]) <= {"full", "not_needed"}
    assert plan.spend == plan.ideal_spend
    for i in items:  # the same as deciding alone
        alone = optimize_portfolio([i]).quantities[0]
        assert plan.table.loc[i.product_id, "order_qty"] == alone


def test_extra_budget_is_exactly_what_is_missing():
    items = random_items(2)
    plan = optimize_portfolio(items, max_budget=300)
    assert not plan.target_met and plan.extra_budget > 0
    enough = 300 + plan.extra_budget
    assert optimize_portfolio(items, max_budget=enough).target_met
    assert not optimize_portfolio(items, max_budget=enough - 0.01).target_met
    assert plan.cut["missing_spend"].gt(0).all()


def test_extra_space_is_exactly_what_is_missing():
    items = random_items(2)
    plan = optimize_portfolio(items, max_volume=optimize_portfolio(items).volume_before + 0.1)
    assert plan.extra_volume > 0 and plan.extra_budget == 0
    assert optimize_portfolio(items, max_volume=plan.max_volume + plan.extra_volume).target_met


def test_overfull_warehouse_orders_nothing_with_volume():
    items = [item("A", on_hand=100, shortage=np.full(100, 30)), item("B", unit_volume=0.0)]
    plan = optimize_portfolio(items, max_volume=0.5)
    assert plan.table.loc["A", "order_qty"] == 0 and plan.table.loc["B", "order_qty"] > 0
    assert [w.key for w in plan.warnings] == ["plan.overfull", "plan.no_volume"]


@pytest.mark.parametrize("options", [
    {"max_budget": -1}, {"max_volume": -1}, {"max_budget": float("nan")}, {"service_level": 1},
])
def test_invalid_limits(options):
    with pytest.raises(ValueError):
        optimize_portfolio([item()], **options)


# --- priorities --------------------------------------------------------------------------

def test_tight_budget_goes_to_the_highest_impact():
    """Same cost, demand and risk: only the margin differs."""
    items = [item("low", unit_margin=1.0), item("high", unit_margin=8.0),
             item("mid", unit_margin=3.0)]
    target = optimize_portfolio(items).table["target_qty"]
    for covered in (1, 2):
        plan = optimize_portfolio(items, max_budget=covered * 5.0 * target["high"])
        got = plan.table["order_qty"]
        assert got["high"] >= got["mid"] >= got["low"] and got["high"] > got["low"]
        assert plan.table.index.tolist() == ["high", "mid", "low"]
    assert optimize_portfolio(items, max_budget=300).table["order_qty"].idxmax() == "high"


def test_tight_budget_goes_to_the_highest_risk():
    """Same economics: one product is about to run out and the other is covered."""
    safe = np.sort(np.where(np.arange(2000) < 200, 40, 0))  # 10% risk
    items = [item("safe", shortage=safe), item("urgent")]
    plan = optimize_portfolio(items, max_budget=400)
    assert plan.table.loc["urgent", "order_qty"] > 10 * plan.table.loc["safe", "order_qty"]


def test_dead_products_get_nothing():
    dead = item("dead", mean=0.0, shortage=np.zeros(100, int), economic_lot=0, reorder_point=0)
    plan = optimize_portfolio([dead, item("alive")], max_budget=100)
    assert plan.table.loc["dead", ["order_qty", "status"]].tolist() == [0, "not_needed"]


# --- optimality ----------------------------------------------------------------------------

@pytest.mark.parametrize("share, target_met", [(0.15, False), (0.7, True)])
@pytest.mark.parametrize("seed", range(5))
def test_plan_matches_brute_force(seed, share, target_met):
    rng = np.random.default_rng(seed)
    items = [
        item(f"P{i}", mean=float(rng.uniform(1, 4)), days=5, seed=i, order_multiple=6,
             min_order_qty=6, unit_cost=float(rng.uniform(1, 9)), economic_lot=30,
             unit_margin=float(rng.uniform(1, 9)), unit_volume=float(rng.uniform(0.01, 0.05)))
        for i in range(3)
    ]
    options = [_options(i, 0.95) for i in items]
    ideal = optimize_portfolio(items)
    budget, space = share * ideal.spend, 0.9 * ideal.volume_used
    plan = optimize_portfolio(items, max_budget=budget, max_volume=space)
    assert plan.target_met == target_met
    first = [o.target if target_met else 0 for o in options]  # then it is also a constraint

    def cost(quantities):
        return sum(o.cost[list(o.quantity).index(q)] for o, q in zip(options, quantities))

    best = min(
        cost(q) for q in combinations(*(o.quantity[k:] for o, k in zip(options, first)))
        if sum(i.unit_cost * k for i, k in zip(items, q)) <= budget
        and sum(i.unit_volume * k for i, k in zip(items, q)) <= space
    )
    own = plan.table["order_qty"].loc[[i.product_id for i in items]]
    assert cost(own) == pytest.approx(best, rel=1e-6)


def test_large_catalog_is_solved_quickly():
    items = random_items(0, n=150)
    plan = optimize_portfolio(items, max_budget=0.3 * optimize_portfolio(items).spend)
    assert plan.is_optimal and plan.spend <= plan.max_budget + 1e-6


def test_best_lot_is_the_eoq_when_nothing_else_matters():
    """No shortage and the usual leftover: the cost of ordering is lowest at the EOQ, and 0."""
    eoq = np.sqrt(2 * 10 * 20 * 365 / (0.25 * 5))
    plain = item(leftover=20.0, safety_stock=20.0)
    q = np.arange(1, 1000)
    cost = plain.replenishment_cost(q)
    assert q[cost.argmin()] == pytest.approx(eoq, abs=1)
    assert cost.min() == pytest.approx(0, abs=0.01)


# --- simulation ------------------------------------------------------------------------------

def test_one_simulation_prices_every_quantity():
    """max(A - q, 0) must match a simulation that really adds q units to the shelf."""
    demand = DemandModel("negbin", np.full(7, 3.0), 1.5)
    lead = LeadTimeModel(np.array([2, 4, 9]))
    seed, n, review, on_hand, pending = 5, 400, 6, 8, [(3, 7)]
    window = _simulate_window(demand, lead, on_hand, pending, review, 2, n, seed)

    rng = np.random.default_rng(seed)  # the same draws, path by path
    first = lead.sample(n, rng)
    last = np.maximum(first, review + lead.sample(n, rng))
    arrival = rng.choice(np.array([1, 6]), n)  # 4 and 9 days, 3 of them elapsed
    weekdays = np.broadcast_to(((3 + np.arange(last.max())) % 7)[:, None], (last.max(), n))
    daily = demand.sample(weekdays, rng)
    for q in (0, 5, 20):
        lost = np.zeros(n, dtype=int)
        for k in range(n):
            stock = on_hand
            for day in range(1, last[k] + 1):
                served = min(stock, daily[day - 1, k])
                if day > first[k]:
                    lost[k] += daily[day - 1, k] - served
                stock += -served + 7 * (day == arrival[k]) + q * (day == first[k])
        np.testing.assert_array_equal(np.sort(np.maximum(window["shortage"] - q, 0)),
                                      np.sort(lost))


def test_risk_and_lost_units_formulas():
    it = item(shortage=np.array([0, 0, 3, 10]), window_demand=20.0, lost_before=1.0)
    assert it.risk(np.array([0, 3, 9, 10])).tolist() == [0.5, 0.25, 0.25, 0.0]
    assert it.lost_units(np.array([0, 2, 5, 50])).tolist() == [3.25, 2.25, 1.25, 0.0]
    assert it.fill_rate(10) == pytest.approx(0.95)


def build(**changes):
    product = {"product_id": "A", "name": "A", "unit_cost": 4.0, "order_cost": 10.0,
               "holding_rate": 0.25, "current_stock": 30} | changes
    options = {k: product.pop(k) for k in ("pending", "review_days") if k in product}
    demand = DemandModel("poisson", np.full(7, 5.0))
    return build_item(product, demand, fit_lead_time([3, 4, 5] * 9), today_weekday=0,
                      n_paths=500, **options)


def test_old_catalogs_work_without_the_new_attributes():
    old, empty = build(), build(unit_price=np.nan, unit_volume=None, min_order_qty=np.nan)
    assert old.order_multiple == old.min_order_qty == 1 and old.unit_volume == 0
    assert old.unit_margin == 2.0 == empty.unit_margin  # 50% markup by default
    assert build(unit_price=7).unit_margin == 3 and build(unit_price=2).unit_margin == 0


def test_minimum_order_is_rounded_to_whole_boxes():
    it = build(min_order_qty=10, order_multiple=6)
    assert it.min_order_qty == 12
    assert [it.round_up(q) for q in (0, 1, 12, 13)] == [0, 12, 12, 18]
    assert [it.round_down(q) for q in (11, 12, 17, 18)] == [0, 12, 12, 18]


def test_stock_in_transit_and_review_period_matter():
    base = build()
    assert build(pending=[(1, 40)]).risk(0) < base.risk(0)
    assert build(pending=[(400, 40)]).risk(0) < base.risk(0)  # overdue: expected tomorrow
    assert build(review_days=20).lost_units(0) > base.lost_units(0)
    with pytest.raises(ValueError):
        build(review_days=0)
    with pytest.raises(ValueError):
        build(order_multiple=0)


# --- comparison ----------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_optimized_plan_beats_cutting_evenly(seed):
    items = random_items(seed)
    budget = 0.3 * float(independent_orders(items) @ [i.unit_cost for i in items])
    plan = optimize_portfolio(items, max_budget=budget)
    table = compare_policies(items, plan)
    assert table.loc[["nothing", "trimmed", "optimized"], "fits"].all()
    assert not table.loc["independent", "fits"]
    assert table.loc["optimized", "margin_saved"] >= table.loc["trimmed", "margin_saved"]
    assert table.loc["nothing", "margin_saved"] == 0
    assert table["fill_rate"].between(0, 1).all()


def test_trimming_respects_limits_and_lots():
    items = random_items(3)
    wanted = independent_orders(items)
    trimmed = trim_evenly(items, wanted, 500, None)
    assert (trimmed <= wanted).all() and trimmed @ [i.unit_cost for i in items] <= 500
    for i, q in zip(items, trimmed):
        assert q % i.order_multiple == 0 and (q == 0 or q >= i.min_order_qty)
    np.testing.assert_array_equal(trim_evenly(items, wanted, None, None), wanted)


# --- excess stock --------------------------------------------------------------------------

def test_excess_stock():
    items = [
        item("fine", on_hand=500), item("excess", on_hand=1000),
        item("dead", mean=0.0, on_hand=7, shortage=np.zeros(9, int), reorder_point=0),
        item("slow", mean=0.01, on_hand=5, reorder_point=5),  # 500 days, but it is the buffer
        item("empty", mean=0.0, on_hand=0, shortage=np.zeros(9, int)),
    ]
    table = find_excess_stock(items, 60)
    assert table.index.tolist() == ["excess", "dead"]
    row = table.loc["excess"]
    assert row["cover_days"] == 100 and row["excess_units"] == 400
    assert row["releasable_capital"] == 2000 and row["annual_holding_saving"] == 500
    assert np.isinf(table.loc["dead", "cover_days"]) and table.loc["dead", "excess_units"] == 7
    assert find_excess_stock(items[:1], 60).empty
    assert len(find_excess_stock(items, 20)) == 3
    with pytest.raises(ValueError):
        find_excess_stock(items, 0)
