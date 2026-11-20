"""Command line: ``eegdrift check`` / ``eegdrift recommend``.

Examples
--------
eegdrift check --labels events.csv --memory 64
eegdrift check --labels y.npy --memory 20 --json
eegdrift check --labels events.csv --label-col trial_type --time-col onset --memory 30
eegdrift recommend --labels events.csv

``check`` exits with status 2 when the risk is HIGH (memory <= tau_blk), so
it can gate a CI job or an experiment launcher.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from .diagnostics import block_structure_report, recommend_memory


def read_stream(path, label_col=None, time_col=None):
    """Read labels (and optional onsets) from .npy/.npz/.txt/.csv/.tsv."""
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=False), None
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        lab = z[label_col or ("labels" if "labels" in z.files else "y")]
        t = z[time_col] if time_col else (z["times"] if "times" in z.files else None)
        return lab, t
    text = p.read_text(encoding="utf-8-sig").splitlines()
    delim = "\t" if p.suffix == ".tsv" else ","
    first = text[0].split(delim) if text else []
    has_header = any(not _is_number(x) for x in first) and (len(first) > 1 or label_col)
    if p.suffix in (".csv", ".tsv") and has_header:
        rows = list(csv.DictReader(text, delimiter=delim))
        cols = rows[0].keys()
        lc = label_col or next((c for c in ("label", "labels", "y", "trial_type", "class", "value")
                                if c in cols), None)
        if lc is None:
            raise SystemExit(f"could not find a label column in {list(cols)}; use --label-col")
        tc = time_col or next((c for c in ("onset", "time", "times") if c in cols), None)
        lab = np.array([r[lc] for r in rows])
        t = np.array([float(r[tc]) for r in rows]) if tc else None
        return lab, t
    lab = np.array([ln.split(delim)[0].strip() for ln in text if ln.strip()])
    return lab, None


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eegdrift", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "recommend"):
        s = sub.add_parser(name)
        s.add_argument("--labels", required=True, help="time-ordered labels file (.npy/.npz/.csv/.tsv/.txt)")
        s.add_argument("--label-col")
        s.add_argument("--time-col")
        s.add_argument("--kind", default="exponential", choices=["exponential", "windowed"])
        s.add_argument("--max-block-weight", type=float, default=0.2)
        s.add_argument("--window-step", type=float, default=None,
                       help="seconds per window (to convert memory to seconds)")
        s.add_argument("--json", action="store_true")
        if name == "check":
            s.add_argument("--memory", type=float, required=True, help="reference memory mu in windows")
    a = ap.parse_args(argv)
    labels, times = read_stream(a.labels, a.label_col, a.time_col)
    if a.cmd == "recommend":
        rec = recommend_memory(labels, times, kind=a.kind, max_block_weight=a.max_block_weight)
        unit = "s" if times is not None else "windows"
        if a.json:
            print(json.dumps({"recommended_memory": rec, "unit": unit}))
        else:
            print(f"recommended memory >= {rec:.3g} {unit}")
        return 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = block_structure_report(labels, a.memory, times=times, kind=a.kind,
                                     max_block_weight=a.max_block_weight, window_step=a.window_step)
    if a.json:
        d = {k: v for k, v in rep.__dict__.items() if k != "durations"}
        d["ratio"] = rep.ratio
        print(json.dumps(d, indent=2))
    else:
        print(rep)
    return 2 if rep.risk == "high" else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
