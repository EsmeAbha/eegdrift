"""Online (label-free) reference estimators on the SPD manifold.

A *reference* is the point of the manifold at which covariances are
re-centred before the tangent-space projection. At test time we estimate it
from incoming EEG only, so no labels are ever used.

Memory convention
-----------------
``memory`` (written mu in the paper) is an exponential time constant measured
in *windows* (trials, epochs, or sliding-window steps; whatever the stream is
made of). After ``k`` updates the weight still carried by a window is
``exp(-k / memory)``; the per-update step is ``alpha = 1 - exp(-1/memory)``.
``memory=np.inf`` gives the cumulative (equal-weight) mean.

Compare ``memory`` with the median contiguous single-class block duration
``tau_blk`` measured in the same units: see :mod:`eegdrift.diagnostics`.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from . import spd

__all__ = ["alpha_from_memory", "ExponentialReference", "WindowedReference", "make_reference"]

_METRICS = ("riemann", "logeuclid", "euclid")


def alpha_from_memory(memory: float) -> float:
    """Per-update step size for an exponential memory of ``memory`` windows."""
    if memory is None or np.isinf(memory):
        return 0.0  # sentinel: cumulative mean
    if memory <= 0:
        raise ValueError("memory must be > 0")
    return float(-np.expm1(-1.0 / memory))


class ExponentialReference:
    """Exponentially weighted running mean of SPD matrices.

    Parameters
    ----------
    memory : float
        Time constant in windows (``np.inf`` = cumulative mean).
    metric : {"riemann", "logeuclid", "euclid"}
        ``riemann``: geodesic update ``M <- M #_alpha C`` (affine-invariant).
        ``logeuclid``: exact EWMA of matrix logarithms.
        ``euclid``: EWMA of the matrices (online Euclidean alignment).
    prior_weight : float
        Only used with ``memory=inf``: how many pseudo-observations the
        initial reference counts for (``0`` = forget it at the first update).
    """

    def __init__(self, memory: float = 64.0, metric: str = "riemann", prior_weight: float = 1.0):
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}")
        self.memory = memory
        self.metric = metric
        self.prior_weight = prior_weight
        self.alpha = alpha_from_memory(memory)
        self.reference_ = None
        self._log = None
        self._n0 = 0.0
        self.n_updates_ = 0

    def reset(self, init: np.ndarray | None = None):
        self.reference_ = None if init is None else spd.symmetrize(np.asarray(init, float)).copy()
        self._log = None if init is None else spd.logm(self.reference_)
        self._n0 = 0.0 if init is None else float(self.prior_weight)
        self.n_updates_ = 0
        return self

    def _step(self) -> float:
        if self.alpha > 0:
            return self.alpha
        # cumulative mean: a_k = 1 / (k + n0)
        return 1.0 / (self.n_updates_ + 1 + self._n0)

    def update(self, C: np.ndarray):
        """Fold one SPD matrix ``C`` (c, c) into the reference."""
        C = spd.symmetrize(np.asarray(C, float))
        if self.reference_ is None:
            self.reference_ = C.copy()
            self._log = spd.logm(C)
            self.n_updates_ = 1
            return self
        a = self._step()
        if self.metric == "riemann":
            self.reference_ = spd.geodesic(self.reference_, C, a)
        elif self.metric == "logeuclid":
            self._log = (1 - a) * self._log + a * spd.logm(C)
            self.reference_ = spd.expm(self._log)
        else:
            self.reference_ = (1 - a) * self.reference_ + a * C
        self.n_updates_ += 1
        return self


class WindowedReference:
    """Mean of the last ``window`` covariances (sliding, equal weights).

    Before the buffer is full the initial reference fills the missing slots,
    so the estimate moves smoothly away from the training reference.
    """

    def __init__(self, window: int = 64, metric: str = "riemann"):
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}")
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = int(window)
        self.metric = metric
        self.memory = float(window)  # comparable time scale for diagnostics
        self.reference_ = None
        self._init = None
        self._buf: deque = deque(maxlen=self.window)
        self.n_updates_ = 0

    def reset(self, init: np.ndarray | None = None):
        self._init = None if init is None else spd.symmetrize(np.asarray(init, float)).copy()
        self.reference_ = None if init is None else self._init.copy()
        self._buf = deque(maxlen=self.window)
        self.n_updates_ = 0
        return self

    def update(self, C: np.ndarray):
        self._buf.append(spd.symmetrize(np.asarray(C, float)))
        self.n_updates_ += 1
        mats = list(self._buf)
        w = [1.0] * len(mats)
        missing = self.window - len(mats)
        if missing > 0 and self._init is not None:
            mats.append(self._init)
            w.append(float(missing))
        mats = np.stack(mats)
        if self.metric == "riemann":
            init = self.reference_
            self.reference_ = spd.mean_riemann(mats, w, init=init, maxiter=20, tol=1e-8)
        elif self.metric == "logeuclid":
            self.reference_ = spd.mean_logeuclid(mats, w)
        else:
            self.reference_ = spd.mean_euclid(mats, w)
        return self


def make_reference(memory=64.0, metric="riemann", kind="exponential", prior_weight=1.0):
    if kind == "exponential":
        return ExponentialReference(memory, metric, prior_weight)
    if kind == "windowed":
        return WindowedReference(int(memory), metric)
    raise ValueError("kind must be 'exponential' or 'windowed'")
