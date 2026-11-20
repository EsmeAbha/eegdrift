"""Baselines the adaptive reference is compared against.

* ``FixedTangentSpace``: no adaptation; test windows are projected at the
  training reference.
* ``StaticRecentering``: Riemannian re-centring per session (Zanini et al.,
  2018, IEEE TBME 65(5)): each session/domain is whitened by its *own*
  Riemannian mean, estimated from all of that session's unlabelled windows.
  This is offline: it needs the whole test session before decoding the first
  window, so it is an upper-bound-style reference point rather than a causal
  method.
* ``EuclideanAlignment``: He & Wu (2019, IEEE TBME 67(2)): same idea with the
  arithmetic mean of the covariances, i.e. ``X~ = R^{-1/2} X`` with
  ``R = mean(X X^T)``; also offline per session.

All three take covariances ``(n, c, c)`` and return tangent vectors at the
identity of the re-centred covariances, so they plug into the same downstream
classifier as :class:`~eegdrift.AdaptiveTangentSpace`.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from . import spd
from .tangent import tangent_features

__all__ = ["FixedTangentSpace", "StaticRecentering", "EuclideanAlignment"]


class FixedTangentSpace(BaseEstimator, TransformerMixin):
    """Tangent space at the training mean, never updated."""

    def __init__(self, metric: str = "riemann"):
        self.metric = metric

    def fit(self, X, y=None):
        self.reference_ = spd.mean(np.asarray(X, float), self.metric)
        return self

    def transform(self, X):
        return tangent_features(np.asarray(X, float), self.reference_)


class _PerSessionRecentering(BaseEstimator, TransformerMixin):
    metric = "riemann"

    def fit(self, X, y=None):
        self.reference_train_ = spd.mean(np.asarray(X, float), self.metric)
        return self

    def fit_transform(self, X, y=None, **kw):
        self.fit(X)
        return tangent_features(np.asarray(X, float), self.reference_train_)

    def transform(self, X, groups=None):
        """Re-centre each session at its own mean.

        ``groups`` (one label per window) marks sessions inside ``X``; by
        default the whole of ``X`` is one session.
        """
        X = np.asarray(X, float)
        if groups is None:
            groups = np.zeros(len(X), int)
        groups = np.asarray(groups)
        out = np.empty((len(X), X.shape[1] * (X.shape[1] + 1) // 2))
        for g in np.unique(groups):
            m = groups == g
            ref = spd.mean(X[m], self.metric)
            out[m] = tangent_features(X[m], ref)
        return out


class StaticRecentering(_PerSessionRecentering):
    """Zanini-style Riemannian re-centring, offline, one reference per session."""

    metric = "riemann"


class EuclideanAlignment(_PerSessionRecentering):
    """Euclidean alignment (He & Wu 2019), offline, one reference per session."""

    metric = "euclid"
