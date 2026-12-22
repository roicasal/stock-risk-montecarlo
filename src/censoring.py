"""Demand hidden by stockouts: detection and statistical correction.

On a day that ends without stock, sales are only a lower bound of demand (right-censored
data). Reading them as demand underestimates it, which lowers the reorder point and causes
more stockouts.

Everything here relies on ``available``, the units that could have been sold each day
(infinity if unknown). A day is censored when sales reach that limit:

* sales < available   -> demand is known exactly: contributes P(D = sales)
* sales = available   -> contributes P(D >= sales)
* available = 0       -> no information: contributes P(D >= 0) = 1

Dropping censored days is not enough: they are the days with the highest demand, so what
remains is still biased downwards. The likelihood above has no such bias as long as opening
stock does not depend on that same day's demand, which holds for a store.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.distributions import log_pmf, survival, tail_mean

CENSORING_METHODS = ("mle", "exclude", "ignore")
MIN_UNCENSORED_PER_WEEKDAY = 4
LOG_R_BOUNDS = (np.log(1e-3), np.log(1e5))


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

def detect_censored(sales: pd.DataFrame) -> pd.Series:
    """Flag the rows whose sales are only a lower bound of demand.

    Any of these optional columns is enough, and missing values never flag a row:

    * ``closing_stock``   0 at the close of trading, before any evening delivery
    * ``available_stock`` units for sale that day, all of them sold
    * ``stockout_flag``   recorded by the store
    """
    censored = pd.Series(False, index=sales.index)
    if "closing_stock" in sales:
        censored |= sales["closing_stock"].le(0).fillna(False).astype(bool)
    if "available_stock" in sales:
        censored |= sales["units_sold"].ge(sales["available_stock"]).fillna(False).astype(bool)
    if "stockout_flag" in sales:
        censored |= sales["stockout_flag"].eq(True).fillna(False).astype(bool)
    return censored.rename("is_censored")


def available_units(units_sold, closing_stock, is_censored) -> np.ndarray:
    """Units that could have been sold each day; infinity when unknown."""
    sold = np.asarray(units_sold, dtype=float)
    closing = np.asarray(closing_stock, dtype=float)
    known = np.where(np.isnan(closing), np.inf, sold + np.maximum(closing, 0))
    return np.where(np.asarray(is_censored, dtype=bool), sold, known)


# --------------------------------------------------------------------------
# Censored maximum likelihood
# --------------------------------------------------------------------------

@dataclass
class CensoredFit:
    """Weekday means and dispersion that maximize the censored likelihood."""

    mu: np.ndarray  # 7 values
    r: float
    log_likelihood: float


def _log_likelihood(x, censored, weights, mu_row, r) -> float:
    terms = np.where(
        censored,
        np.log(np.maximum(survival(x, mu_row, r), 1e-300)),
        log_pmf(x, mu_row, r),
    )
    return float(weights @ terms)


def fit_censored_counts(
    x: np.ndarray, censored: np.ndarray, weekdays: np.ndarray, *,
    seasonal: bool, poisson: bool, max_iter: int = 500, tol: float = 1e-7,
) -> CensoredFit:
    """Censored MLE of a Poisson or Negative Binomial, by expectation-maximization.

    E step: each censored day is replaced by E[D | D >= sales]. M step: for a given ``r``,
    the means are the averages of those completed days. For the Negative Binomial, ``r``
    then maximizes the observed (censored) likelihood itself, an ECME step, so the
    likelihood never decreases.
    """
    group = weekdays if seasonal else np.zeros_like(weekdays)
    rows, counts = np.unique(
        np.stack([group, x, censored.astype(np.int64)]), axis=1, return_counts=True
    )
    g, y, c = rows[0], rows[1].astype(float), rows[2].astype(bool)
    w = counts.astype(float)
    total = np.bincount(g, weights=w, minlength=7)

    def average(values: np.ndarray) -> np.ndarray:
        sums = np.bincount(g, weights=w * values, minlength=7)
        return np.divide(sums, total, out=np.zeros(7), where=total > 0)

    def best_r(mu_row: np.ndarray, bounds: tuple[float, float]) -> float:
        result = optimize.minimize_scalar(
            lambda log_r: -_log_likelihood(y, c, w, mu_row, np.exp(log_r)),
            bounds=bounds, method="bounded", options={"xatol": 1e-4},
        )
        return float(np.exp(result.x))

    mu = average(y)
    r = np.inf if poisson else best_r(mu[g], LOG_R_BOUNDS)
    previous = -np.inf
    for _ in range(max_iter):
        for _ in range(1 if poisson else 3):  # the mean converges more slowly than r
            mu = average(np.where(c, tail_mean(y, mu[g], r), y))
        if not poisson:
            center = np.log(r)
            r = best_r(mu[g], (max(center - 1, LOG_R_BOUNDS[0]), min(center + 1, LOG_R_BOUNDS[1])))
        current = _log_likelihood(y, c, w, mu[g], r)
        if abs(current - previous) <= tol * (1 + abs(current)):
            break
        previous = current
    return CensoredFit(mu if seasonal else np.full(7, mu[0]), r, current)


def weekly_profile_pvalue(x: np.ndarray, censored: np.ndarray, weekdays: np.ndarray) -> float:
    """Likelihood ratio test of a weekly profile against a constant mean.

    Replaces Kruskal-Wallis, which cannot rank censored values. Uses the Negative Binomial,
    so overdispersion is not mistaken for a profile.
    """
    if np.bincount(weekdays[~censored], minlength=7).min() < MIN_UNCENSORED_PER_WEEKDAY:
        return 1.0
    fits = [
        fit_censored_counts(x, censored, weekdays, seasonal=s, poisson=False).log_likelihood
        for s in (False, True)
    ]
    return float(stats.chi2.sf(max(2 * (fits[1] - fits[0]), 0.0), df=6))


# --------------------------------------------------------------------------
# Goodness of fit
# --------------------------------------------------------------------------

def _complete_limits(x: np.ndarray, limit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw the unknown limits of uncensored days, for the bootstrap.

    Only needed when the store records stockouts but not stock. The distribution of the
    limit is then estimated with a reverse Kaplan-Meier curve (demand "censors" the limit)
    and drawn given that it exceeded that day's sales. If some stock is known, days without
    a limit are taken as what they are: days whose demand was fully observed.
    """
    hidden, unknown = x >= limit, np.isinf(limit)
    if not hidden.any() or np.isfinite(limit[~hidden]).any():
        return limit
    values = np.unique(limit[hidden])
    events = np.array([(x[hidden] == v).sum() for v in values])
    at_risk = np.array([(x >= v).sum() for v in values])
    curve = np.cumprod(1 - events / at_risk)  # P(limit > values[i])
    above_sales = np.append(1.0, curve)[np.searchsorted(values, x[unknown], side="right")]
    u = rng.random(unknown.sum()) * above_sales
    position = len(curve) - np.searchsorted(curve[::-1], u, side="right")
    completed = limit.copy()
    completed[unknown] = np.append(values.astype(float), np.inf)[position]
    return completed


def censored_gof_pvalue(
    x: np.ndarray, limit: np.ndarray, weekdays: np.ndarray, fit: CensoredFit,
    seasonal: bool, rng: np.random.Generator, n_boot: int = 199, stop_after: int = 5,
) -> float:
    """Chi-squared goodness of fit for censored counts, with a parametric bootstrap.

    Compares observed and expected uncensored days by value, plus the number of censored
    days. Every replicate is censored with the same limits and refitted. Sampling stops
    early once ``stop_after`` replicates are as extreme as the data (Besag-Clifford).
    """
    poisson = bool(np.isinf(fit.r))
    limit = _complete_limits(x, limit, rng)
    kmax = int(x.max()) * 2 + 10
    values = np.arange(kmax + 1)
    # Days of each weekday on which exactly k units could have been observed as demand.
    exposed = np.stack([
        (limit[weekdays == d][:, None] > values).sum(axis=0) for d in range(7)
    ]).astype(float)
    finite = np.isfinite(limit)

    def expected(mu: np.ndarray, r: float) -> np.ndarray:
        by_value = (exposed * np.exp(log_pmf(values[None, :], mu[:, None], r))).sum(axis=0)
        hidden = survival(limit[finite], mu[weekdays[finite]], r).sum()
        tail = max(len(x) - by_value.sum() - hidden, 0.0)
        return np.concatenate([by_value, [tail, hidden]])

    # Merge adjacent values until each group expects at least 5 days.
    base = expected(fit.mu, fit.r)
    group, acc, g = np.zeros(kmax + 3, dtype=np.int64), 0.0, 0
    for k, e in enumerate(base[:-1]):
        group[k] = g
        acc += e
        if acc >= 5:
            g, acc = g + 1, 0.0
    if acc > 0 and g > 0:
        group[group == g] = g - 1
    last = group[:-1].max()
    group[-1] = last + 1 if base[-1] >= 5 else last
    if group.max() == 0:
        return 1.0  # not enough data to reject anything

    def statistic(y: np.ndarray, mu: np.ndarray, r: float) -> float:
        cell = np.where(y >= limit, kmax + 2, np.minimum(y, kmax + 1)).astype(np.int64)
        observed = np.bincount(group[cell], minlength=group.max() + 1)
        exp = np.bincount(group, weights=expected(mu, r))
        return float(((observed - exp) ** 2 / np.maximum(exp, 1e-9)).sum())

    reference = statistic(x, fit.mu, fit.r)
    exceed = 0
    for i in range(1, n_boot + 1):
        lam = fit.mu[weekdays]
        demand = rng.poisson(lam if poisson else rng.gamma(fit.r, lam / fit.r))
        y = np.minimum(demand, limit).astype(np.int64)
        refit = fit_censored_counts(
            y, y >= limit, weekdays, seasonal=seasonal, poisson=poisson, tol=1e-6
        )
        exceed += statistic(y, refit.mu, refit.r) >= reference
        if exceed == stop_after:
            return exceed / i
    return (exceed + 1) / (n_boot + 1)


# --------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------

def kaplan_meier_pool(
    x: np.ndarray, censored: np.ndarray, mu: float, r: float, size: int = 2000
) -> np.ndarray:
    """Demand values, equally likely, that follow the Kaplan-Meier distribution.

    Nonparametric counterpart of the MLE, used when neither Poisson nor Negative Binomial
    fits. Kaplan-Meier says nothing beyond the last uncensored value; the probability left
    there is spread with the tail of the fitted Negative Binomial (``mu``, ``r``).
    """
    seen, hidden = x[~censored], x[censored]
    values, events = np.unique(seen, return_counts=True)
    # Censored at c means D >= c: the day was at risk only for values below c.
    at_risk = np.array([(seen >= v).sum() + (hidden > v).sum() for v in values])
    alive = np.cumprod(1 - events / at_risk)
    probability = np.append(1.0, alive[:-1]) - alive
    if alive[-1] > 1e-12:
        beyond = hidden[hidden > values[-1]]
        start = max(int(values[-1]) + 1, int(beyond.min()))
        k = np.arange(start, start + 200 + int(20 * (mu + np.sqrt(mu + mu**2 / r))))
        tail = np.exp(log_pmf(k, np.float64(mu), r) - log_pmf(start, np.float64(mu), r))
        values = np.append(values, k)
        probability = np.append(probability, alive[-1] * tail / tail.sum())
    quantiles = (np.arange(size) + 0.5) / size
    index = np.searchsorted(np.cumsum(probability), quantiles)
    return values[np.minimum(index, len(values) - 1)].astype(np.int64)
