"""Statistical engine: demand fitting, Monte Carlo and replenishment metrics.

Flow:  CSV -> fit_demand / fit_lead_time -> simulate_* -> analyze_product

Simulated policy: (s, Q) with daily review and lost sales. Every day
  1. demand is served from stock on hand (any shortfall is lost),
  2. orders due at the end of the day are received,
  3. if the position (on hand + on order) <= s, Q units are ordered.
An order with lead time L must therefore cover L days of demand.

Usage: ``python -m src.simulation [--data data] [--service-level 0.95]``
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.censoring import (
    CENSORING_METHODS, censored_gof_pvalue, fit_censored_counts, kaplan_meier_pool,
    weekly_profile_pvalue,
)
from src.distributions import log_pmf as _logpmf, tail_mean
from src.i18n import Notice

N_PATHS = 10_000
MIN_DAYS_SEASONALITY = 56  # 8 weeks to estimate a weekly profile
MIN_NONZERO_EMPIRICAL = 20  # with fewer sales the bootstrap misses the tail
GOF_ALPHA = 0.01


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_sales_csv(path: str | Path) -> dict[str, pd.Series]:
    """Read a CSV (date, product_id, units_sold) into one daily series per product."""
    return daily_series(pd.read_csv(path, parse_dates=["date"], dtype={"product_id": str}))


def daily_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Turn rows (date, product_id, units_sold) into one daily series per product.

    Days without a row become 0: many ERPs only export days with sales, and
    ignoring the gaps would inflate mean demand. The range is that of the whole file.
    """
    missing = {"date", "product_id", "units_sold"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("The sales CSV is empty")
    if df[["date", "product_id", "units_sold"]].isna().any().any():
        raise ValueError("The sales CSV contains null values")
    calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    daily = df.groupby(["product_id", "date"])["units_sold"].sum()
    return {pid: daily.loc[pid].reindex(calendar, fill_value=0) for pid in daily.index.unique(0)}


def _as_counts(values, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name}: a non-empty 1D series is required")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x != np.rint(x)):
        raise ValueError(f"{name}: only finite integers >= 0 are allowed")
    return x.astype(np.int64)


# --------------------------------------------------------------------------
# Demand model
# --------------------------------------------------------------------------

@dataclass
class DemandModel:
    """Daily demand distribution, conditional on the day of the week.

    ``mu`` holds 7 means (all equal without seasonality). ``r`` is the Negative
    Binomial dispersion parameter: Var = mu + mu^2 / r.
    """

    kind: str  # "poisson" | "negbin" | "empirical"
    mu: np.ndarray
    r: float = np.inf
    pools: list[np.ndarray] | None = None  # observations per weekday (empirical)
    seasonal: bool = False
    diagnostics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(self.mu.mean())

    @property
    def std(self) -> float:
        """Marginal standard deviation (includes variation between weekdays)."""
        if self.kind == "empirical":
            within = np.array([p.var() for p in self.pools])
        else:
            within = self.mu + self.mu**2 / self.r
        return float(np.sqrt(within.mean() + self.mu.var()))

    def sample(self, weekdays: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One demand draw per element of ``weekdays`` (any shape)."""
        if self.kind == "empirical":
            sizes = np.array([len(p) for p in self.pools])
            table = np.zeros((7, sizes.max()), dtype=np.int64)
            for d, pool in enumerate(self.pools):
                table[d, : len(pool)] = pool
            idx = (rng.random(weekdays.shape) * sizes[weekdays]).astype(np.int64)
            return table[weekdays, idx]
        lam = self.mu[weekdays]
        if self.kind == "negbin":
            lam = rng.gamma(self.r, lam / self.r)
        return rng.poisson(lam)


def _fit_mu(x: np.ndarray, wd: np.ndarray, seasonal: bool) -> np.ndarray:
    """Weekday means: the MLE for both Poisson and NB with a common r."""
    if not seasonal:
        return np.full(7, x.mean())
    return np.bincount(wd, weights=x, minlength=7) / np.bincount(wd, minlength=7)


def _fit_r(x: np.ndarray, mu_t: np.ndarray) -> float:
    """MLE of the NB dispersion parameter (1D optimization over log r)."""
    res = optimize.minimize_scalar(
        lambda lr: -_logpmf(x, mu_t, np.exp(lr)).sum(),
        bounds=(np.log(1e-3), np.log(1e5)), method="bounded",
    )
    return float(np.exp(res.x))


def _pooled_expected(mu: np.ndarray, r: float, day_counts: np.ndarray, kmax: int) -> np.ndarray:
    """Expected counts of 0..kmax and of the tail > kmax, summed over days."""
    pmf = np.exp(_logpmf(np.arange(kmax + 1)[None, :], mu[:, None], r))
    exp = day_counts @ pmf
    return np.append(exp, max(day_counts.sum() - exp.sum(), 0.0))


def _gof_pvalue(
    x: np.ndarray, wd: np.ndarray, seasonal: bool, mu: np.ndarray, r: float,
    rng: np.random.Generator, n_boot: int = 199,
) -> float:
    """Chi-squared goodness of fit with a parametric bootstrap p-value.

    Parameters are refitted in every replicate: the chi-squared table would not be
    valid because they are estimated from the same data.
    """
    day_counts = np.bincount(wd, minlength=7).astype(float)
    kmax = int(x.max()) * 2 + 10
    expected = _pooled_expected(mu, r, day_counts, kmax)
    # Merge adjacent values until each group expects at least 5 cases.
    group, acc, g = np.zeros(kmax + 2, dtype=np.int64), 0.0, 0
    for k, e in enumerate(expected):
        group[k] = g
        acc += e
        if acc >= 5:
            g, acc = g + 1, 0.0
    if acc > 0 and g > 0:
        group[group == g] = g - 1
    if group.max() == 0:
        return 1.0  # not enough data to reject anything

    def statistic(y: np.ndarray, mu_y: np.ndarray, r_y: float) -> float:
        obs = np.bincount(group[np.minimum(y, kmax + 1)], minlength=group.max() + 1)
        exp = np.bincount(group, weights=_pooled_expected(mu_y, r_y, day_counts, kmax))
        return float(((obs - exp) ** 2 / np.maximum(exp, 1e-9)).sum())

    observed = statistic(x, mu, r)
    model = DemandModel("poisson" if np.isinf(r) else "negbin", mu, r)
    exceed = 0
    for _ in range(n_boot):
        y = model.sample(wd, rng)
        mu_y = _fit_mu(y, wd, seasonal)
        r_y = np.inf if np.isinf(r) else _fit_r(y, mu_y[wd])
        exceed += statistic(y, mu_y, r_y) >= observed
    return (exceed + 1) / (n_boot + 1)


def fit_demand(
    sales, weekdays=None, seed: int = 0, *, available=None, censoring: str = "mle"
) -> DemandModel:
    """Choose automatically between Poisson, Negative Binomial and empirical bootstrap.

    1. Kruskal-Wallis decides whether there is a weekly profile.
    2. Poisson and NB are fitted by maximum likelihood and ranked by BIC.
    3. The first one to pass the goodness-of-fit test wins; if neither does, the
       observations are bootstrapped (stratified by weekday).

    ``sales`` can be a Series with a DatetimeIndex or any sequence; in the latter case
    ``weekdays`` (0 = Monday) is optional and defaults to starting on a Monday.

    ``available`` holds the units that could have been sold each day (infinity or NaN if
    unknown). Days whose sales reach it are censored: demand may have been higher. They are
    handled according to ``censoring``: ``"mle"`` (censored likelihood, see
    ``src.censoring``), ``"exclude"`` (drop them; still biased) or ``"ignore"``.
    """
    if censoring not in CENSORING_METHODS:
        raise ValueError(f"censoring must be one of {CENSORING_METHODS}")
    if weekdays is None:
        if isinstance(sales, pd.Series) and isinstance(sales.index, pd.DatetimeIndex):
            weekdays = sales.index.dayofweek
        else:
            weekdays = np.arange(len(sales)) % 7
    x = _as_counts(sales, "demand")
    wd = np.asarray(weekdays, dtype=np.int64)
    if wd.shape != x.shape or wd.min() < 0 or wd.max() > 6:
        raise ValueError("weekdays must match the series length and take values 0..6")
    if available is not None and censoring != "ignore":
        limit = np.asarray(available, dtype=float)
        if limit.shape != x.shape:
            raise ValueError("available must match the series length")
        limit = np.maximum(np.where(np.isnan(limit), np.inf, limit), x)
        if (x >= limit).any():
            return _fit_censored_demand(x, wd, limit, censoring, seed)

    n, nonzero = len(x), int(np.count_nonzero(x))
    if nonzero == 0:
        return DemandModel(
            "poisson", np.zeros(7), diagnostics={"n_days": n, "zero_share": 1.0},
            warnings=[Notice("no_sales")],
        )

    rng = np.random.default_rng(seed)
    warnings: list[str] = []
    seasonal = False
    if n >= MIN_DAYS_SEASONALITY and len(np.unique(wd)) == 7 and np.ptp(x) > 0:
        seasonal = bool(stats.kruskal(*(x[wd == d] for d in range(7))).pvalue < 0.01)

    mu = _fit_mu(x, wd, seasonal)
    r = _fit_r(x, mu[wd])
    n_mu = 7 if seasonal else 1
    bic = {
        "poisson": n_mu * np.log(n) - 2 * _logpmf(x, mu[wd], np.inf).sum(),
        "negbin": (n_mu + 1) * np.log(n) - 2 * _logpmf(x, mu[wd], r).sum(),
    }
    shape = {"poisson": np.inf, "negbin": r}
    ranking = sorted(bic, key=bic.get)

    chosen, pvalues = None, {}
    for kind in ranking:
        pvalues[kind] = _gof_pvalue(x, wd, seasonal, mu, shape[kind], rng)
        if pvalues[kind] >= GOF_ALPHA:
            chosen = kind
            break
    if chosen is None:
        if nonzero >= MIN_NONZERO_EMPIRICAL:
            chosen = "empirical"
        else:
            chosen = ranking[0]
            warnings.append(Notice("poor_fit"))

    if nonzero < MIN_NONZERO_EMPIRICAL:
        warnings.append(Notice("few_sale_days", n=nonzero))
    resid = x - mu[wd]
    denom = float(resid @ resid)
    lag1 = float(resid[1:] @ resid[:-1] / denom) if denom > 0 else 0.0
    if lag1 > max(0.15, 3 / np.sqrt(n)):
        warnings.append(
            Notice("autocorrelation", lag=lag1)
        )

    pools = None
    if chosen == "empirical":
        pools = [x[wd == d] for d in range(7)] if seasonal else [x] * 7
    return DemandModel(
        chosen, mu, shape.get(chosen, np.inf), pools, seasonal,
        diagnostics={
            "n_days": n, "zero_share": 1 - nonzero / n,
            "bic": {k: float(v) for k, v in bic.items()},
            "gof_pvalue": pvalues, "lag1_autocorr": lag1,
        },
        warnings=warnings,
    )


def _fit_censored_demand(
    x: np.ndarray, wd: np.ndarray, limit: np.ndarray, method: str, seed: int
) -> DemandModel:
    """Same selection as ``fit_demand``, for a history with censored days.

    Every step has a censored counterpart: likelihood ratio test for the weekly profile,
    censored MLE, censored goodness of fit and Kaplan-Meier instead of the bootstrap.
    """
    n, censored = len(x), x >= limit
    n_censored = int(censored.sum())
    common = {"n_days": n, "n_censored": n_censored, "censored_share": n_censored / n,
              "observed_mean": float(x.mean())}
    notice = Notice("censored_days", n=n_censored, share=round(100 * n_censored / n))

    useful = limit > 0  # a day that opened without stock says nothing
    if (censored | ~useful).all():  # demand has no upper bound: only a floor is known
        mu = x[useful].mean() if useful.any() else 0.0
        return DemandModel(
            "poisson", np.full(7, float(mu)), warnings=[Notice("all_censored")],
            diagnostics=common | {"zero_share": float((x == 0).mean()), "gof_pvalue": {}},
        )
    if method == "exclude":
        model = fit_demand(x[~censored], wd[~censored], seed)
        model.diagnostics |= common
        model.warnings = [notice, *model.warnings]
        return model

    y, day, hidden, cap = x[useful], wd[useful], censored[useful], limit[useful]
    nonzero = int(np.count_nonzero(y))
    if nonzero == 0:
        return DemandModel(
            "poisson", np.zeros(7), diagnostics=common | {"zero_share": 1.0},
            warnings=[notice, Notice("no_sales")],
        )
    warnings: list[str] = [notice]
    seasonal = len(y) >= MIN_DAYS_SEASONALITY and weekly_profile_pvalue(y, hidden, day) < 0.01
    n_mu = 7 if seasonal else 1
    fits = {
        kind: fit_censored_counts(y, hidden, day, seasonal=seasonal, poisson=kind == "poisson")
        for kind in ("poisson", "negbin")
    }
    bic = {
        kind: (n_mu + (kind == "negbin")) * np.log(len(y)) - 2 * fit.log_likelihood
        for kind, fit in fits.items()
    }
    ranking = sorted(bic, key=bic.get)

    rng = np.random.default_rng(seed)
    chosen, pvalues = None, {}
    for kind in ranking:
        pvalues[kind] = censored_gof_pvalue(y, cap, day, fits[kind], seasonal, rng)
        if pvalues[kind] >= GOF_ALPHA:
            chosen = kind
            break
    if chosen is None:
        if nonzero >= MIN_NONZERO_EMPIRICAL:
            chosen = "empirical"
        else:
            chosen = ranking[0]
            warnings.append(Notice("poor_fit"))
    if nonzero < MIN_NONZERO_EMPIRICAL:
        warnings.append(Notice("few_sale_days", n=nonzero))

    fit = fits["negbin" if chosen == "empirical" else chosen]
    mu, r, pools = fit.mu, fit.r, None
    # Residuals of the completed series; days without information count as average.
    filled = np.where(censored, tail_mean(x, mu[wd], r), x)
    resid = np.where(useful, filled - mu[wd], 0.0)
    denom = float(resid @ resid)
    lag1 = float(resid[1:] @ resid[:-1] / denom) if denom > 0 else 0.0
    if lag1 > max(0.15, 3 / np.sqrt(n)):
        warnings.append(Notice("autocorrelation", lag=lag1))

    if chosen == "empirical":
        def pool(rows: np.ndarray, mean: float) -> np.ndarray:
            return kaplan_meier_pool(y[rows], hidden[rows], mean, r)

        if seasonal:
            pools = [pool(day == d, mu[d]) for d in range(7)]
        else:
            pools = [pool(np.ones(len(y), dtype=bool), mu[0])] * 7
        mu, r = np.array([p.mean() for p in pools]), np.inf
    return DemandModel(
        chosen, mu, r, pools, bool(seasonal),
        diagnostics=common | {
            "zero_share": 1 - nonzero / len(y),
            "bic": {k: float(v) for k, v in bic.items()},
            "gof_pvalue": pvalues, "lag1_autocorr": lag1,
        },
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Lead time model
# --------------------------------------------------------------------------

@dataclass
class LeadTimeModel:
    """Bootstrap of the observed lead times (whole days >= 1)."""

    observed: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(self.observed.mean())

    @property
    def std(self) -> float:
        return float(self.observed.std())

    @property
    def max(self) -> int:
        return int(self.observed.max())

    def sample(self, size, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.observed, size=size)


def lead_time_from_moments(mean: float, std: float) -> LeadTimeModel:
    """Lead time from a mean and a standard deviation, without history.

    Uses 1 + Gamma rounded to days: skewed, like real delays, and never below
    1 day. Represented by 2,000 equally spaced quantiles.
    """
    if not (np.isfinite(mean) and np.isfinite(std)) or mean < 1 or std < 0:
        raise ValueError("lead time: mean >= 1 and standard deviation >= 0 are required")
    if std == 0 or mean == 1:
        return LeadTimeModel(np.array([int(np.rint(mean))]))
    shape = ((mean - 1) / std) ** 2
    u = (np.arange(2000) + 0.5) / 2000
    extra = stats.gamma.ppf(u, shape, scale=std**2 / (mean - 1))
    return LeadTimeModel(1 + np.rint(extra).astype(np.int64))


def fit_lead_time(lead_times) -> LeadTimeModel:
    """Lead time model that resamples the observed values (in days)."""
    lt = _as_counts(lead_times, "lead time")
    if lt.min() < 1:
        raise ValueError("lead time: must be >= 1 day")
    warnings = []
    if len(lt) < 20:
        warnings.append(Notice("few_lead_times", n=len(lt)))
    return LeadTimeModel(lt, warnings)


# --------------------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------------------

def simulate_lead_time_demand(
    demand: DemandModel, lead_time: LeadTimeModel, n_paths: int = N_PATHS, seed: int = 0
) -> np.ndarray:
    """Total demand over a random lead time, one value per path."""
    rng = np.random.default_rng(seed)
    lt = lead_time.sample(n_paths, rng)
    days = np.arange(lead_time.max)
    weekdays = (rng.integers(0, 7, n_paths)[:, None] + days) % 7
    daily = demand.sample(weekdays, rng)
    return np.where(days < lt[:, None], daily, 0).sum(axis=1)


@dataclass
class Scenarios:
    """Pre-drawn demands and lead times, as (days, paths) matrices.

    Reusing the same scenarios to compare policies (common random numbers) removes
    the noise between comparisons.
    """

    demand: np.ndarray
    lead_time: np.ndarray
    start_u: np.ndarray  # uniform draw that sets the initial stock
    warmup: int


def make_scenarios(
    demand: DemandModel, lead_time: LeadTimeModel, horizon: int = 180,
    n_paths: int = N_PATHS, seed: int = 0, warmup: int | None = None,
    start_weekday: int | None = None,
) -> Scenarios:
    """Steady state by default: long warm-up and random starting weekday."""
    if horizon < 1 or n_paths < 1:
        raise ValueError("horizon and n_paths must be >= 1")
    rng = np.random.default_rng(seed)
    if warmup is None:
        warmup = 2 * lead_time.max
    days = np.arange(warmup + horizon)
    start = rng.integers(0, 7, n_paths)
    if start_weekday is not None:
        start = np.full(n_paths, start_weekday)
    weekdays = (days[:, None] + start) % 7
    return Scenarios(
        demand.sample(weekdays, rng),
        lead_time.sample(weekdays.shape, rng),
        rng.random(n_paths),
        warmup,
    )


@dataclass
class PolicyResult:
    """Performance of a policy across all simulated paths."""

    cycle_service_level: float  # replenishment cycles without a stockout
    fill_rate: float  # units served / units demanded
    horizon_stockout_prob: float  # P(any stockout within the horizon)
    avg_on_hand: float  # units
    n_cycles: int
    n_stockouts: int  # stockout episodes (at most one per cycle)
    lost_units: int
    demanded_units: int
    stock_paths: np.ndarray | None = None  # closing stock, (days, paths)


def order_quantity(position, reorder_point, lot):
    """Units to order: 0 if position > s; otherwise enough lots to exceed it."""
    gap = reorder_point - position
    return np.where(gap >= 0, (gap // lot + 1) * lot, 0)


def simulate_policy(
    scenarios: Scenarios, reorder_point, order_qty, *,
    initial_stock: int | None = None, record: bool = False,
) -> PolicyResult:
    """Simulate the (s, Q) policy, vectorized over paths.

    ``reorder_point`` and ``order_qty`` can be scalars or one value per day (a policy
    that is recalibrated over time, as in the backtest).
    ``initial_stock`` sets the opening stock; ``record`` keeps the stock of every day.
    The only loop is over days, which is unavoidable: today's stock depends on
    yesterday's.
    """
    n_days, n_paths = scenarios.demand.shape
    s_by_day = np.broadcast_to(np.asarray(reorder_point, dtype=np.int64), (n_days,))
    q_by_day = np.broadcast_to(np.asarray(order_qty, dtype=np.int64), (n_days,))
    if s_by_day.min() < 0 or q_by_day.min() < 1:
        raise ValueError("reorder_point >= 0 and order_qty >= 1 are required")
    paths = np.arange(n_paths)
    slots = int(scenarios.lead_time.max()) + 1
    arriving = np.zeros((slots, n_paths), dtype=np.int64)  # circular buffer
    # In steady state the position is uniform on {s+1, ..., s+Q}.
    on_hand = s_by_day[0] + 1 + (scenarios.start_u * q_by_day[0]).astype(np.int64)
    if initial_stock is not None:
        on_hand = np.full(n_paths, int(initial_stock), dtype=np.int64)
    history = np.empty((n_days, n_paths), dtype=np.int32) if record else None
    on_order = np.zeros(n_paths, dtype=np.int64)
    short_cycle = np.zeros(n_paths, dtype=bool)
    short_ever = np.zeros(n_paths, dtype=bool)
    cycles = bad_cycles = stockouts = lost = demanded = 0
    stock_sum = 0.0

    for t in range(n_days):
        d = scenarios.demand[t]
        served = np.minimum(d, on_hand)
        after = on_hand - served
        short = d > served
        if record:
            history[t] = after
        new_stockout = short & ~short_cycle
        short_cycle |= short
        received = arriving[t % slots].copy()
        arriving[t % slots] = 0
        got = received > 0

        if t >= scenarios.warmup:
            short_ever |= short
            stockouts += int(new_stockout.sum())
            demanded += int(d.sum())
            lost += int((d - served).sum())
            stock_sum += float((on_hand + after).sum()) / 2
            cycles += int(got.sum())
            bad_cycles += int((got & short_cycle).sum())

        short_cycle &= ~got
        on_hand = after + received
        on_order -= received
        order = order_quantity(on_hand + on_order, s_by_day[t], q_by_day[t])
        arriving[(t + scenarios.lead_time[t]) % slots, paths] += order
        on_order += order

    measured = n_days - scenarios.warmup
    return PolicyResult(
        cycle_service_level=1 - bad_cycles / cycles if cycles else 1.0,
        fill_rate=1 - lost / demanded if demanded else 1.0,
        horizon_stockout_prob=float(short_ever.mean()),
        avg_on_hand=stock_sum / (measured * n_paths),
        n_cycles=cycles,
        n_stockouts=stockouts,
        lost_units=lost,
        demanded_units=demanded,
        stock_paths=history,
    )


def optimize_reorder_point(
    scenarios: Scenarios, order_qty: int, service_level: float, start: int
) -> tuple[int, PolicyResult]:
    """Smallest reorder point that reaches the simulated cycle service level.

    ``start`` is the lead time demand quantile. It usually falls short because stock is
    already somewhat below s when the order is placed (undershoot).
    """
    def run(s: int) -> PolicyResult:
        return simulate_policy(scenarios, s, order_qty)

    lo, hi = -1, max(int(start), 0)  # invariant: lo fails, hi passes
    best, step = run(hi), max(1, int(start) // 10)
    while best.cycle_service_level < service_level:
        lo, hi, step = hi, hi + step, step * 2
        best = run(hi)
    while hi - lo > 1:  # if start already passed, search down from 0
        mid = (lo + hi) // 2
        res = run(mid)
        if res.cycle_service_level >= service_level:
            hi, best = mid, res
        else:
            lo = mid
    return hi, best


# --------------------------------------------------------------------------
# Decision metrics
# --------------------------------------------------------------------------

@dataclass
class RiskMetrics:
    """Risk and policy metrics of one product."""

    demand_model: str
    seasonal: bool
    mean_daily_demand: float
    mean_lead_time: float
    current_stock: int
    stockout_prob_current: float  # P(stockout before receipt) if ordering today
    reorder_point: int
    safety_stock: float  # reorder_point - mean lead time demand
    order_qty: int
    order_now: bool
    cycle_service_level: float
    stockout_prob_cycle: float
    fill_rate: float
    horizon_stockout_prob: float
    avg_inventory_units: float
    capital_tied_up: float  # mean stock * unit cost
    safety_stock_capital: float
    normal_reorder_point: float  # classic z*sigma formula, for reference only
    warnings: list[str] = field(default_factory=list)


def economic_order_qty(annual_demand: float, order_cost: float, unit_holding_cost: float) -> int:
    """Economic order quantity (EOQ), at least 1."""
    if unit_holding_cost <= 0 or order_cost < 0:
        raise ValueError("holding cost > 0 and order cost >= 0 are required")
    return max(1, int(np.rint(np.sqrt(2 * annual_demand * order_cost / unit_holding_cost))))


def analyze_product(
    demand: DemandModel, lead_time: LeadTimeModel, *, unit_cost: float,
    order_cost: float = 30.0, holding_rate: float = 0.25, current_stock: int = 0,
    service_level: float = 0.95, order_qty: int | None = None,
    horizon: int = 180, n_paths: int = N_PATHS, seed: int = 0,
) -> RiskMetrics:
    """Compute current risk and the recommended policy for one product."""
    if not 0 < service_level < 1:
        raise ValueError("service_level must be in (0, 1)")
    if unit_cost <= 0 or current_stock < 0:
        raise ValueError("unit_cost > 0 and current_stock >= 0 are required")
    warnings = demand.warnings + lead_time.warnings
    common = dict(
        demand_model=demand.kind, seasonal=demand.seasonal,
        mean_daily_demand=demand.mean, mean_lead_time=lead_time.mean,
        current_stock=int(current_stock),
    )

    if demand.mean == 0:  # nothing to replenish: all stock is idle capital
        return RiskMetrics(
            **common, stockout_prob_current=0.0, reorder_point=0, safety_stock=0.0,
            order_qty=0, order_now=False, cycle_service_level=1.0, stockout_prob_cycle=0.0,
            fill_rate=1.0, horizon_stockout_prob=0.0, avg_inventory_units=float(current_stock),
            capital_tied_up=current_stock * unit_cost, safety_stock_capital=0.0,
            normal_reorder_point=0.0, warnings=warnings,
        )

    ltd = simulate_lead_time_demand(demand, lead_time, n_paths, seed)
    if order_qty is None:
        order_qty = economic_order_qty(demand.mean * 365, order_cost, holding_rate * unit_cost)
    start = int(np.quantile(ltd, service_level, method="inverted_cdf"))
    scenarios = make_scenarios(demand, lead_time, horizon, n_paths, seed + 1)
    rop, policy = optimize_reorder_point(scenarios, order_qty, service_level, start)
    if policy.n_cycles < 1000:
        warnings = warnings + [Notice("few_cycles")]

    mean_ltd = demand.mean * lead_time.mean
    sigma_ltd = np.sqrt(lead_time.mean * demand.std**2 + demand.mean**2 * lead_time.std**2)
    safety = rop - mean_ltd
    return RiskMetrics(
        **common,
        stockout_prob_current=float((ltd > current_stock).mean()),
        reorder_point=rop, safety_stock=safety, order_qty=int(order_qty),
        order_now=bool(current_stock <= rop),
        cycle_service_level=policy.cycle_service_level,
        stockout_prob_cycle=1 - policy.cycle_service_level,
        fill_rate=policy.fill_rate,
        horizon_stockout_prob=policy.horizon_stockout_prob,
        avg_inventory_units=policy.avg_on_hand,
        capital_tied_up=policy.avg_on_hand * unit_cost,
        safety_stock_capital=max(safety, 0.0) * unit_cost,
        normal_reorder_point=float(mean_ltd + stats.norm.ppf(service_level) * sigma_ltd),
        warnings=warnings,
    )


def analyze_catalog(data_dir: str | Path = "data", **kwargs) -> pd.DataFrame:
    """Analyze every product in ``products.csv``; one row per product."""
    data_dir = Path(data_dir)
    sales = load_sales_csv(data_dir / "sales_history.csv")
    leads = pd.read_csv(data_dir / "lead_times.csv", dtype={"product_id": str})
    products = pd.read_csv(data_dir / "products.csv", dtype={"product_id": str})
    rows = []
    for p in products.itertuples():
        if p.product_id not in sales:
            raise ValueError(f"{p.product_id}: no sales history")
        metrics = analyze_product(
            fit_demand(sales[p.product_id]),
            fit_lead_time(leads.loc[leads["product_id"] == p.product_id, "lead_time_days"]),
            unit_cost=p.unit_cost, order_cost=p.order_cost, holding_rate=p.holding_rate,
            current_stock=p.current_stock, **kwargs,
        )
        rows.append({"product_id": p.product_id, "name": p.name, **asdict(metrics)})
    return pd.DataFrame(rows).set_index("product_id")


def main() -> None:
    """Print the metrics of every product in the data folder."""
    parser = argparse.ArgumentParser(description="Monte Carlo stock risk")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--paths", type=int, default=N_PATHS)
    args = parser.parse_args()
    table = analyze_catalog(args.data, service_level=args.service_level, n_paths=args.paths)
    print(table.drop(columns="warnings").T.to_string(float_format=lambda v: f"{v:.3f}"))
    for pid, notes in table["warnings"].items():
        for note in notes:
            print(f"[warning] {pid}: {note}")


if __name__ == "__main__":
    main()
