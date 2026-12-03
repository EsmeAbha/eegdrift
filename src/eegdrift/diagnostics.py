"""When will label-free adaptation hurt? The block-structure diagnostic.

A running reference with memory ``mu`` is a low-pass filter on the stream of
covariances. Session drift is slow, so a reference that averages over a few
minutes tracks it. But a test stream is rarely i.i.d. in time: cue-based
protocols, self-paced tasks and closed-loop BCI use produce *contiguous
blocks* of one class. If ``mu`` is comparable to or shorter than the median
block duration ``tau_blk``, the reference spends most of each block converging
to *that class's* mean, re-centring removes the class signal, and accuracy
drops. The reference tracks task state instead of session drift.

Rule of thumb (Chowdhury Abha et al., J. Neural Eng., provisionally accepted):

    mu <= tau_blk   -> adaptation is expected to hurt (warning)
    mu >> tau_blk   -> the reference averages over many blocks and follows drift

For exponential memory, after a full block of length ``tau`` the reference
carries weight ``1 - exp(-tau/mu)`` from that block (0.63 at ``mu = tau``).
:func:`recommend_memory` picks the smallest ``mu`` keeping that weight below
``max_block_weight``.

Labels are *not* needed at test time. ``tau_blk`` can come from the protocol
design (planned block lengths), from the calibration session's label
sequence, or from logged task metadata.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "BlockStructureWarning",
    "BlockStructureReport",
    "contiguous_blocks",
    "block_durations",
    "median_block_duration",
    "block_structure_report",
    "recommend_memory",
]


class BlockStructureWarning(UserWarning):
    """Reference memory is short relative to class blocks."""


def contiguous_blocks(labels) -> list[tuple[object, int, int]]:
    """Return ``(label, start, stop)`` for each maximal run of equal labels."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return []
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, labels.size]
    return [(labels[s], int(s), int(e)) for s, e in zip(starts, stops)]


def block_durations(labels, times=None) -> np.ndarray:
    """Durations of contiguous single-class blocks.

    Without ``times`` a duration is the number of windows in the block. With
    ``times`` (onset of each window, e.g. seconds) a block lasts from its
    first onset to the first onset of the next block; the final block is
    extended by the median inter-window interval.
    """
    blocks = contiguous_blocks(labels)
    if times is None:
        return np.array([e - s for _, s, e in blocks], dtype=float)
    t = np.asarray(times, dtype=float)
    if len(t) != len(np.asarray(labels)):
        raise ValueError("times and labels must have the same length")
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    out = []
    for _, s, e in blocks:
        end = t[e] if e < len(t) else t[-1] + step
        out.append(end - t[s])
    return np.array(out, dtype=float)


def median_block_duration(labels, times=None) -> float:
    """``tau_blk``: the median contiguous single-class block duration."""
    d = block_durations(labels, times)
    if d.size == 0:
        raise ValueError("empty label stream")
    return float(np.median(d))


def _parse_meta(meta, times):
    """Accept a label array, a dict, or a list of ``(label, duration)`` blocks."""
    if isinstance(meta, dict):
        labels = meta.get("labels", meta.get("label", meta.get("y")))
        times = meta.get("times", meta.get("onset", times))
        if labels is None and "blocks" in meta:
            meta = meta["blocks"]
        else:
            return np.asarray(labels), times, None
    if (isinstance(meta, (list, tuple)) and meta and isinstance(meta[0], (list, tuple))
            and len(meta[0]) == 2):
        # protocol description: [(label, duration), ...]; merge equal neighbours
        durs, labs = [], []
        for lab, dur in meta:
            if labs and labs[-1] == lab:
                durs[-1] += float(dur)
            else:
                labs.append(lab)
                durs.append(float(dur))
        return np.asarray(labs), None, np.asarray(durs)
    return np.asarray(meta), times, None


def _block_weight(tau, memory, kind):
    if memory is None or np.isinf(memory):
        return 0.0
    if memory <= 0:
        return 0.0  # no adaptation
    if kind == "windowed":
        return float(min(1.0, tau / memory))
    return float(-np.expm1(-tau / memory))


@dataclass
class BlockStructureReport:
    tau_blk: float
    memory: float
    unit: str
    n_blocks: int
    max_block: float
    current_block_weight: float
    recommended_memory: float
    risk: str
    message: str
    durations: np.ndarray = field(repr=False, default=None)

    @property
    def ratio(self) -> float:
        """``memory / tau_blk`` (> 1 is necessary, >> 1 is what you want)."""
        return float(self.memory / self.tau_blk)

    def __str__(self) -> str:
        return (
            f"tau_blk (median block) = {self.tau_blk:g} {self.unit} over {self.n_blocks} blocks "
            f"(longest {self.max_block:g})\n"
            f"memory mu = {self.memory:g} {self.unit}  (mu/tau_blk = {self.ratio:.2f})\n"
            f"weight of current block in reference after one block = "
            f"{self.current_block_weight:.2f}\n"
            f"risk: {self.risk.upper()}  - {self.message}\n"
            f"recommended memory >= {self.recommended_memory:.3g} {self.unit}"
        )


def block_structure_report(
    labels_or_stream_meta,
    memory: float,
    times=None,
    kind: str = "exponential",
    max_block_weight: float = 0.2,
    window_step: float | None = None,
    warn: bool = True,
) -> BlockStructureReport:
    """Compare a reference memory with the stream's class-block structure.

    Parameters
    ----------
    labels_or_stream_meta
        Time-ordered class labels of the stream (e.g. from the calibration
        session or the protocol), a dict ``{"labels": ..., "times": ...}``,
        or a protocol description ``[(label, duration), ...]``.
    memory
        Reference memory ``mu`` in windows. With ``times`` it is converted to
        seconds using ``window_step`` (default: median inter-window interval).
        With a protocol description it is taken to be in the protocol's time
        unit unless ``window_step`` is given.
    kind
        ``"exponential"`` or ``"windowed"`` reference.
    max_block_weight
        Tolerated share of the reference contributed by one block.
    warn
        Emit :class:`BlockStructureWarning` when ``memory <= tau_blk``.
    """
    labels, times, durs = _parse_meta(labels_or_stream_meta, times)
    mem = np.inf if memory is None else float(memory)
    if durs is not None:
        # protocol description: durations already in the user's time unit
        unit = "time units"
        if window_step is not None:
            mem *= float(window_step)
    elif times is not None:
        durs = block_durations(labels, times)
        unit = "s"
        step = window_step if window_step is not None else (
            float(np.median(np.diff(np.asarray(times, float)))) if len(times) > 1 else 1.0)
        mem *= float(step)
    else:
        durs = block_durations(labels)
        unit = "windows"
    if durs.size == 0:
        raise ValueError("empty label stream")
    tau = float(np.median(durs))
    w = _block_weight(tau, mem, kind)
    rec = recommend_memory(durs=durs, kind=kind, max_block_weight=max_block_weight)
    if mem == 0:
        risk, msg = "none", "adaptation disabled (fixed reference)."
    elif mem <= tau:
        risk = "high"
        msg = ("memory is at or below the median class-block duration: your reference "
               "will track task state, not drift. Expect adaptation to hurt.")
    elif w > max_block_weight:
        risk = "moderate"
        msg = (f"one class block still contributes {w:.0%} of the reference; "
               "adaptation may partly cancel the class signal.")
    else:
        risk = "low"
        msg = "memory spans many class blocks; the reference should follow slow drift."
    rep = BlockStructureReport(
        tau_blk=tau, memory=mem, unit=unit, n_blocks=int(durs.size), max_block=float(durs.max()),
        current_block_weight=w, recommended_memory=rec, risk=risk, message=msg, durations=durs,
    )
    if warn and risk == "high":
        warnings.warn(
            f"reference memory mu={mem:g} {unit} <= tau_blk={tau:g} {unit}: your reference "
            "will track task state, not drift.", BlockStructureWarning, stacklevel=2)
    return rep


def recommend_memory(
    labels=None,
    times=None,
    *,
    durs=None,
    kind: str = "exponential",
    max_block_weight: float = 0.2,
    drift_timescale: float | None = None,
) -> float:
    """Smallest memory for which one median block carries <= ``max_block_weight``.

    Exponential: ``mu = tau_blk / -ln(1 - max_block_weight)`` (about
    ``4.5 * tau_blk`` for the default 0.2). Windowed:
    ``W = tau_blk / max_block_weight``.

    If ``drift_timescale`` (same units) is given and is shorter than the
    recommendation, a :class:`BlockStructureWarning` says that no memory can
    separate drift from task structure, and fixed or offline re-centring is
    safer.
    """
    if not 0 < max_block_weight < 1:
        raise ValueError("max_block_weight must be in (0, 1)")
    if durs is None:
        if labels is None:
            raise ValueError("give labels or durs")
        labels, times, durs = _parse_meta(labels, times)
        if durs is None:
            durs = block_durations(labels, times)
    tau = float(np.median(durs))
    if kind == "windowed":
        rec = tau / max_block_weight
    else:
        rec = tau / -np.log1p(-max_block_weight)
    if drift_timescale is not None and drift_timescale < rec:
        warnings.warn(
            f"drift timescale {drift_timescale:g} is shorter than the memory needed to "
            f"average out class blocks ({rec:.3g}); adaptation cannot separate drift from "
            "task state for this stream.", BlockStructureWarning, stacklevel=2)
    return float(rec)
