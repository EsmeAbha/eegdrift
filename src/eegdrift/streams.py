"""Temporally structured test streams: real reorderings and synthetic EEG-like covariances."""

from __future__ import annotations

import numpy as np

from . import spd

__all__ = ["reorder_into_blocks", "block_labels", "simulate_session"]


def reorder_into_blocks(labels, block_len: int, rng=None) -> np.ndarray:
    """Permutation that turns a stream into contiguous class blocks.

    Each class's windows keep their original temporal order and are cut into
    chunks of ``block_len``; chunks are then emitted class by class in a
    random order per cycle, never repeating the previous class (so blocks do
    not merge). Slow drift is therefore preserved while the block structure
    is controlled. ``block_len=1`` gives a randomly interleaved stream.

    Returns indices ``idx`` such that ``labels[idx]`` is the new stream.
    """
    rng = np.random.default_rng(rng)
    labels = np.asarray(labels)
    classes = list(np.unique(labels))
    chunks = {
        c: [idx[i:i + block_len] for i in range(0, len(idx), block_len)]
        for c in classes for idx in [np.flatnonzero(labels == c)]
    }
    order, prev = [], None
    while any(chunks.values()):
        avail = [c for c in classes if chunks[c]]
        cycle = list(rng.permutation(avail))
        if prev is not None and len(cycle) > 1 and cycle[0] == prev:
            cycle[0], cycle[-1] = cycle[-1], cycle[0]
        for c in cycle:
            order.append(chunks[c].pop(0))
        prev = cycle[-1]
    return np.concatenate(order)


def block_labels(n: int, n_classes: int, block_len: int, rng=None) -> np.ndarray:
    """A label stream of ``n`` windows in blocks of ``block_len`` (no repeats)."""
    rng = np.random.default_rng(rng)
    out, prev = [], None
    while len(out) < n:
        c = int(rng.integers(n_classes))
        if n_classes > 1 and c == prev:
            continue
        out.extend([c] * block_len)
        prev = c
    return np.array(out[:n])


def _rand_sym(c, rng):
    A = rng.standard_normal((c, c))
    S = (A + A.T) / 2
    return S / np.linalg.norm(S)


def simulate_session(
    labels,
    n_channels: int = 8,
    n_samples: int = 200,
    class_separation: float = 1.0,
    offset: float = 0.0,
    drift: float = 0.0,
    seed: int = 0,
    session_seed: int | None = None,
):
    """Synthetic covariances with class structure and session drift.

    ``C_i = G_i A_{y_i}^{1/2} W_i A_{y_i}^{1/2} G_i^T`` where ``A_k`` are fixed
    class covariances (shared across sessions via ``seed``), ``W_i`` is a
    Wishart sample covariance of ``n_samples`` white samples, and
    ``G_i = expm(offset * D0 + drift * (i/n) * D1)`` is a session-specific
    mixing that moves slowly in time (``session_seed``).
    """
    labels = np.asarray(labels)
    rng_cls = np.random.default_rng(seed)
    classes = np.unique(labels)
    A = {k: spd.expm(class_separation * _rand_sym(n_channels, rng_cls)) for k in classes}
    rng = np.random.default_rng(session_seed if session_seed is not None else seed + 1)
    D0, D1 = _rand_sym(n_channels, rng), _rand_sym(n_channels, rng)
    n = len(labels)
    out = np.empty((n, n_channels, n_channels))
    for i, y in enumerate(labels):
        G = spd.expm(offset * D0 + drift * (i / max(n - 1, 1)) * D1)
        sA = spd.sqrtm(A[y])
        Z = rng.standard_normal((n_channels, n_samples))
        W = Z @ Z.T / n_samples
        out[i] = spd.symmetrize(G @ sA @ W @ sA @ G.T)
    return out
