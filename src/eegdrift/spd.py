"""Numerically stable operations on symmetric positive-definite (SPD) matrices.

Every matrix function is computed through a symmetric eigendecomposition
(``numpy.linalg.eigh``), which is exact for symmetric input and much more
stable than general-purpose ``scipy.linalg.logm``/``expm``/``sqrtm``.
Eigenvalues are clipped at ``EPS`` before ``log``/``sqrt``/inverse so that
nearly singular covariances (short windows, rank-deficient montages) do not
produce NaNs.

All functions accept a single matrix ``(c, c)`` or a stack ``(..., c, c)``.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-10

__all__ = [
    "symmetrize",
    "is_spd",
    "funm",
    "sqrtm",
    "invsqrtm",
    "logm",
    "expm",
    "powm",
    "inv",
    "distance_riemann",
    "distance_logeuclid",
    "geodesic",
    "log_map",
    "exp_map",
    "upper",
    "unupper",
    "mean_riemann",
    "mean_logeuclid",
    "mean_euclid",
    "mean",
]


def symmetrize(A: np.ndarray) -> np.ndarray:
    """Return ``(A + A^T) / 2`` over the last two axes."""
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def is_spd(A: np.ndarray, tol: float = 0.0) -> bool:
    """True if every matrix in ``A`` is symmetric with eigenvalues > ``tol``."""
    A = np.asarray(A, dtype=float)
    if not np.allclose(A, np.swapaxes(A, -1, -2), atol=1e-8 * max(1.0, np.abs(A).max())):
        return False
    return bool(np.all(np.linalg.eigvalsh(A) > tol))


def funm(A: np.ndarray, f, clip: bool = True) -> np.ndarray:
    """Apply a scalar function ``f`` to the eigenvalues of symmetric ``A``."""
    A = symmetrize(np.asarray(A, dtype=float))
    w, V = np.linalg.eigh(A)
    if clip:
        w = np.maximum(w, EPS)
    return symmetrize((V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2))


def sqrtm(A):
    return funm(A, np.sqrt)


def invsqrtm(A):
    return funm(A, lambda w: 1.0 / np.sqrt(w))


def logm(A):
    return funm(A, np.log)


def expm(A):
    """Matrix exponential of a *symmetric* matrix (no clipping)."""
    return funm(A, np.exp, clip=False)


def powm(A, p: float):
    return funm(A, lambda w: w**p)


def inv(A):
    return funm(A, lambda w: 1.0 / w)


def distance_riemann(A, B) -> np.ndarray:
    """Affine-invariant Riemannian distance ``||log(A^{-1/2} B A^{-1/2})||_F``.

    Broadcasts over leading axes.
    """
    isA = invsqrtm(A)
    w = np.linalg.eigvalsh(symmetrize(isA @ B @ isA))
    w = np.maximum(w, EPS)
    return np.sqrt(np.sum(np.log(w) ** 2, axis=-1))


def distance_logeuclid(A, B) -> np.ndarray:
    return np.linalg.norm(logm(A) - logm(B), axis=(-2, -1))


def geodesic(A, B, t: float):
    """Point at fraction ``t`` along the affine-invariant geodesic from A to B.

    ``A #_t B = A^{1/2} (A^{-1/2} B A^{-1/2})^t A^{1/2}``.
    """
    sA = sqrtm(A)
    isA = invsqrtm(A)
    return symmetrize(sA @ powm(isA @ B @ isA, t) @ sA)


def log_map(C, ref):
    """Riemannian log map at ``ref`` expressed in the *whitened* frame.

    Returns ``log(ref^{-1/2} C ref^{-1/2})``, a symmetric matrix. This is the
    usual "re-centre then take the log" tangent-space projection used by
    pyRiemann's ``TangentSpace`` and by Riemannian re-centring (Zanini 2018).
    """
    isr = invsqrtm(ref)
    return logm(isr @ C @ isr)


def exp_map(S, ref):
    """Inverse of :func:`log_map`: ``ref^{1/2} exp(S) ref^{1/2}``."""
    sr = sqrtm(ref)
    return symmetrize(sr @ expm(S) @ sr)


def upper(S: np.ndarray) -> np.ndarray:
    """Vectorise symmetric matrices, weighting off-diagonals by sqrt(2).

    The weighting makes the Euclidean norm of the vector equal to the
    Frobenius norm of the matrix (same convention as pyRiemann).
    Output shape ``(..., c(c+1)/2)``.
    """
    c = S.shape[-1]
    iu = np.triu_indices(c)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return S[..., iu[0], iu[1]] * coef


def unupper(v: np.ndarray) -> np.ndarray:
    """Inverse of :func:`upper`."""
    n = v.shape[-1]
    c = int(round((np.sqrt(1 + 8 * n) - 1) / 2))
    iu = np.triu_indices(c)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    S = np.zeros(v.shape[:-1] + (c, c))
    S[..., iu[0], iu[1]] = v / coef
    S[..., iu[1], iu[0]] = v / coef
    return S


def _weights(n, w):
    if w is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(w, dtype=float)
    return w / w.sum()


def mean_euclid(C, weights=None):
    w = _weights(len(C), weights)
    return np.einsum("n,nij->ij", w, C)


def mean_logeuclid(C, weights=None):
    w = _weights(len(C), weights)
    return expm(np.einsum("n,nij->ij", w, logm(C)))


def mean_riemann(C, weights=None, init=None, tol: float = 1e-9, maxiter: int = 100):
    """Affine-invariant (Karcher / Frechet) mean by fixed-point iteration.

    ``M <- M^{1/2} exp( sum_i w_i log(M^{-1/2} C_i M^{-1/2}) ) M^{1/2}``.
    Converges for any set of SPD matrices (the AIRM manifold is
    Hadamard); initialised at the log-Euclidean mean unless ``init`` is given.
    """
    C = np.asarray(C, dtype=float)
    w = _weights(len(C), weights)
    M = mean_logeuclid(C, w) if init is None else np.asarray(init, dtype=float)
    for _ in range(maxiter):
        sM, isM = sqrtm(M), invsqrtm(M)
        T = np.einsum("n,nij->ij", w, logm(isM @ C @ isM))
        M = symmetrize(sM @ expm(T) @ sM)
        if np.linalg.norm(T) < tol:
            break
    return M


def mean(C, metric: str = "riemann", weights=None):
    if metric == "riemann":
        return mean_riemann(C, weights)
    if metric == "logeuclid":
        return mean_logeuclid(C, weights)
    if metric == "euclid":
        return mean_euclid(C, weights)
    raise ValueError(f"unknown metric {metric!r}")
