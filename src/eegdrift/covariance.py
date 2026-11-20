"""Shrinkage-regularised covariance estimation from raw EEG windows."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["shrinkage_covariance", "ShrinkageCovariances"]


def _ledoit_wolf_alpha(Xc: np.ndarray, S: np.ndarray) -> float:
    """Ledoit-Wolf (2004) optimal shrinkage towards ``mu * I`` for one window.

    ``Xc`` is the centred window ``(c, t)``; ``S`` its sample covariance.
    """
    c, t = Xc.shape
    mu = np.trace(S) / c
    d2 = np.sum((S - mu * np.eye(c)) ** 2)
    # b2 = 1/t^2 sum_k ||x_k x_k^T - S||^2, computed without the (t,c,c) tensor
    sq = np.sum(Xc**2, axis=0)  # ||x_k||^2
    b2 = (np.sum(sq**2) / t - np.sum(S**2)) / t
    b2 = min(max(b2, 0.0), d2)
    return 0.0 if d2 == 0 else b2 / d2


def shrinkage_covariance(X: np.ndarray, shrinkage="lw") -> np.ndarray:
    """Shrinkage covariance of windows ``X`` with shape ``(n, c, t)`` or ``(c, t)``.

    ``shrinkage`` is ``"lw"`` (Ledoit-Wolf, per window) or a float in [0, 1]
    giving ``(1 - a) S + a * tr(S)/c * I``. Output is SPD for any ``a > 0``.
    """
    X = np.asarray(X, dtype=float)
    single = X.ndim == 2
    if single:
        X = X[None]
    n, c, t = X.shape
    out = np.empty((n, c, c))
    for i in range(n):
        Xc = X[i] - X[i].mean(axis=1, keepdims=True)
        S = Xc @ Xc.T / t
        a = _ledoit_wolf_alpha(Xc, S) if shrinkage == "lw" else float(shrinkage)
        mu = np.trace(S) / c
        out[i] = (1 - a) * S + a * mu * np.eye(c)
    return out[0] if single else out


class ShrinkageCovariances(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: raw windows ``(n, c, t)`` -> SPD ``(n, c, c)``.

    Stateless, so it is safe inside streaming pipelines.
    """

    def __init__(self, shrinkage="lw"):
        self.shrinkage = shrinkage

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return shrinkage_covariance(X, self.shrinkage)
