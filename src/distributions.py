"""Poisson and Negative Binomial formulas shared by the engine and the censoring module.

Both are parametrized by the mean ``mu`` and the dispersion ``r`` (Var = mu + mu^2 / r);
``r = inf`` is the Poisson. All functions are vectorized.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, gammainc, gammaln, xlogy


def log_pmf(k: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    """log P(D = k); supports mu = 0."""
    if np.isinf(r):
        return xlogy(k, mu) - mu - gammaln(k + 1)
    return (
        gammaln(k + r) - gammaln(r) - gammaln(k + 1)
        - r * np.log1p(mu / r) + xlogy(k, mu / (r + mu))
    )


def survival(k: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    """P(D >= k), for k >= 0."""
    k, mu = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(mu, dtype=float))
    safe = np.maximum(k, 1.0)  # k <= 0 is handled at the end
    tail = gammainc(safe, mu) if np.isinf(r) else betainc(safe, r, mu / (r + mu))
    return np.where(k <= 0, 1.0, tail)


def tail_mean(k: np.ndarray, mu: np.ndarray, r: float) -> np.ndarray:
    """E[D | D >= k].

    Uses j * P(D = j) = mu * P(D' = j - 1), where D' has the same success probability and
    dispersion r + 1 (or is the same Poisson), so no infinite sum is needed.
    """
    k, mu = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(mu, dtype=float))
    if np.isinf(r):
        shifted = survival(k - 1, mu, r)
    else:
        shifted = survival(k - 1, mu * (r + 1) / r, r + 1)
    tail = survival(k, mu, r)
    # So far in the tail that P(D >= k) underflows, the conditional mean is about k.
    mean = np.divide(mu * shifted, tail, out=k.copy(), where=tail > 1e-290)
    return np.maximum(mean, k)
