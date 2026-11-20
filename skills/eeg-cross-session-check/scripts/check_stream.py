#!/usr/bin/env python3
"""Standalone tau_blk-vs-memory check (needs only numpy).

Usage:
  python check_stream.py LABELS_FILE --memory MU [--label-col C] [--time-col T] [--window-step S]
  python check_stream.py LABELS_FILE --recommend

LABELS_FILE: .npy, .csv/.tsv (header with label/trial_type/y and optional
onset column), or .txt (one label per line), in TIME ORDER.

Same rule as `eegdrift.block_structure_report` (kept dependency-free so
the skill works before the package is installed).
Exit status: 0 = ok, 2 = HIGH risk (memory <= tau_blk), 1 = input error.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np


def read(path, label_col=None, time_col=None):
    p = Path(path)
    if not p.exists():
        sys.exit(f"error: {p} not found")
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=False), None
    lines = p.read_text(encoding="utf-8-sig").splitlines()
    delim = "\t" if p.suffix == ".tsv" else ","
    if p.suffix in (".csv", ".tsv"):
        rows = list(csv.DictReader(lines, delimiter=delim))
        cols = list(rows[0].keys()) if rows else []
        lc = label_col or next((c for c in ("label", "labels", "y", "trial_type", "class", "value")
                                if c in cols), None)
        if lc is None:
            sys.exit(f"error: no label column among {cols}; pass --label-col")
        tc = time_col or next((c for c in ("onset", "time", "times") if c in cols), None)
        return np.array([r[lc] for r in rows]), (np.array([float(r[tc]) for r in rows]) if tc else None)
    return np.array([ln.strip() for ln in lines if ln.strip()]), None


def durations(labels, times=None):
    labels = np.asarray(labels)
    ch = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts, stops = np.r_[0, ch], np.r_[ch, labels.size]
    if times is None:
        return (stops - starts).astype(float)
    t = np.asarray(times, float)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    return np.array([(t[e] if e < len(t) else t[-1] + step) - t[s] for s, e in zip(starts, stops)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--memory", type=float)
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--label-col")
    ap.add_argument("--time-col")
    ap.add_argument("--window-step", type=float)
    ap.add_argument("--max-block-weight", type=float, default=0.2)
    a = ap.parse_args()
    y, t = read(a.labels, a.label_col, a.time_col)
    d = durations(y, t)
    if d.size == 0:
        sys.exit("error: empty label stream")
    tau = float(np.median(d))
    unit = "s" if t is not None else "windows"
    rec = tau / -math.log1p(-a.max_block_weight)
    print(f"tau_blk = {tau:g} {unit} (median of {d.size} contiguous single-class blocks, longest {d.max():g})")
    print(f"recommended exponential memory >= {rec:.3g} {unit} "
          f"(one block <= {a.max_block_weight:.0%} of the reference)")
    if a.recommend or a.memory is None:
        return 0
    mem = a.memory
    if t is not None:
        mem *= a.window_step if a.window_step else (float(np.median(np.diff(t))) if len(t) > 1 else 1.0)
    w = 1 - math.exp(-tau / mem) if mem > 0 and math.isfinite(mem) else 0.0
    print(f"memory = {mem:g} {unit}; mu/tau_blk = {mem / tau:.2f}; current-block weight = {w:.2f}")
    if mem <= tau:
        print("RISK HIGH: memory <= tau_blk. The reference will track task state, not drift. "
              "Expect label-free adaptation to HURT accuracy.")
        return 2
    if w > a.max_block_weight:
        print("RISK MODERATE: one class block still dominates the reference; increase memory.")
        return 0
    print("RISK LOW: memory spans many class blocks; the reference should follow slow drift.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
