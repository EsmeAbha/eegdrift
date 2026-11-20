"""Tangent-space transformers with label-free test-time adaptation."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from . import spd
from .reference import make_reference

__all__ = ["AdaptiveTangentSpace", "tangent_features"]

_ORDERS = ("predict-then-update", "update-then-predict")


def tangent_features(C: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Re-centre ``C`` at ``ref`` and vectorise its log: ``upper(log(ref^-1/2 C ref^-1/2))``."""
    return spd.upper(spd.log_map(C, ref))


class AdaptiveTangentSpace(BaseEstimator, TransformerMixin):
    """Tangent-space features at a *running* reference estimated without labels.

    ``fit`` estimates the training reference ``M0`` (mean of the training
    covariances). ``transform`` treats its input as a **time-ordered stream**:
    window ``i`` is projected at the current reference, and the reference is
    then moved towards window ``i`` (``update_order="predict-then-update"``,
    the default and the causal order used in the paper). Labels are never
    read during adaptation.

    Parameters
    ----------
    memory : float
        Reference memory mu, in windows. ``np.inf`` = cumulative mean;
        ``0`` disables adaptation (fixed training reference).
    metric : {"riemann", "logeuclid", "euclid"}
        Geometry of the running mean (and of the training mean).
    kind : {"exponential", "windowed"}
        Exponential forgetting or a sliding window of ``memory`` windows.
    update_order : {"predict-then-update", "update-then-predict"}
        Whether window ``i`` sees a reference that already includes itself.
        Both are causal (no look-ahead); "predict-then-update" is the
        conservative choice for closed-loop use.
    init : {"train", "first"}
        Start the test stream from the training reference, or from the first
        test window.
    fit_mode : {"static", "stream"}
        Features returned by ``fit_transform`` on training data: re-centred at
        the static training mean, or streamed with the same adaptation as at
        test time.
    reset_on_transform : bool
        If True (default) every ``transform`` call is a fresh stream starting
        from ``init``. Use :meth:`partial_transform` to continue a stream
        across calls (e.g. chunked online decoding).
    """

    def __init__(
        self,
        memory: float = 64.0,
        metric: str = "riemann",
        kind: str = "exponential",
        update_order: str = "predict-then-update",
        init: str = "train",
        fit_mode: str = "static",
        prior_weight: float = 1.0,
        reset_on_transform: bool = True,
    ):
        self.memory = memory
        self.metric = metric
        self.kind = kind
        self.update_order = update_order
        self.init = init
        self.fit_mode = fit_mode
        self.prior_weight = prior_weight
        self.reset_on_transform = reset_on_transform

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        X = self._check(X)
        if self.update_order not in _ORDERS:
            raise ValueError(f"update_order must be one of {_ORDERS}")
        self.reference_train_ = spd.mean(X, self.metric)
        self.n_features_out_ = X.shape[1] * (X.shape[1] + 1) // 2
        self.reset()
        return self

    def fit_transform(self, X, y=None, **kw):
        self.fit(X)
        if self.fit_mode == "static":
            return tangent_features(self._check(X), self.reference_train_)
        return self.transform(X)

    # ------------------------------------------------------------ streaming
    def reset(self):
        """Restart the stream at the initial reference."""
        self._adaptive = not (self.memory == 0)
        self.estimator_ = None
        if self._adaptive:
            self.estimator_ = make_reference(
                self.memory, self.metric, self.kind, self.prior_weight
            )
            self.estimator_.reset(self.reference_train_ if self.init == "train" else None)
        self.reference_ = self.reference_train_.copy()
        self.reference_trace_ = []
        return self

    def partial_fit(self, X, y=None):
        """Update the running reference with unlabelled windows (no output)."""
        if not hasattr(self, "reference_train_"):
            raise RuntimeError("call fit() on training data first")
        for C in self._check(X):
            self._update(C)
        return self

    def _update(self, C):
        if self._adaptive:
            self.estimator_.update(C)
            self.reference_ = self.estimator_.reference_

    def partial_transform(self, X, record: bool = False):
        """Project a chunk of the stream, continuing from the current state."""
        if not hasattr(self, "reference_train_"):
            raise RuntimeError("call fit() on training data first")
        X = self._check(X)
        out = np.empty((len(X), self.n_features_out_))
        pth = self.update_order == "predict-then-update"
        for i, C in enumerate(X):
            if not pth:
                self._update(C)
            out[i] = tangent_features(C, self.reference_)
            if record:
                self.reference_trace_.append(self.reference_.copy())
            if pth:
                self._update(C)
        return out

    def transform(self, X):
        if self.reset_on_transform:
            self.reset()
        return self.partial_transform(X)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _check(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[1] != X.shape[2]:
            raise ValueError("expected covariances of shape (n, c, c); "
                             "use ShrinkageCovariances for raw windows")
        return X

    def check_block_structure(self, labels, times=None, **kw):
        """Run :func:`eegdrift.diagnostics.block_structure_report` for this memory."""
        from .diagnostics import block_structure_report

        return block_structure_report(labels, self.memory, times=times, **kw)

