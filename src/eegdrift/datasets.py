"""Minimal, dependency-light loader for BNCI 2014-001 (BCI Competition IV 2a).

9 subjects, 22 EEG channels at 250 Hz, 4-class motor imagery (left hand,
right hand, feet, tongue), two sessions recorded on different days
(``T`` = session 1, ``E`` = session 2), 6 runs x 48 trials per session.
Files come from the BNCI Horizon 2020 database (the same files MOABB uses),
about 43 MB each. Reads the ``.mat`` files with scipy, so MNE/MOABB are not
needed.

Reference: Tangermann et al. (2012) Front. Neurosci. 6:55; Brunner et al.
(2008) BCI Competition 2008 Graz data set A.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

__all__ = ["BNCI2014_001_URL", "fetch_bnci2014_001", "load_bnci2014_001"]

BNCI2014_001_URL = "https://lampx.tugraz.at/~bci/database/001-2014/"
CLASSES = ("left_hand", "right_hand", "feet", "tongue")


def _data_dir(path=None) -> Path:
    if path is None:
        path = os.environ.get("EEGDRIFT_DATA", Path.home() / "eegdrift_data")
    p = Path(path) / "BNCI2014_001"
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_bnci2014_001(subject: int, path=None, base_url: str = BNCI2014_001_URL) -> dict:
    """Download (once) the two session files of ``subject`` (1-9); return their paths."""
    if not 1 <= subject <= 9:
        raise ValueError("subject must be in 1..9")
    d = _data_dir(path)
    out = {}
    for sess in ("T", "E"):
        f = d / f"A{subject:02d}{sess}.mat"
        if not f.exists() or f.stat().st_size < 1_000_000:
            tmp = f.with_suffix(".part")
            urllib.request.urlretrieve(base_url + f.name, tmp)
            tmp.replace(f)
        out[sess] = f
    return out


def _load_session(fname, band, tmin, tmax, n_eeg=22):
    runs = loadmat(fname, struct_as_record=False, squeeze_me=True)["data"]
    sos = butter(4, band, btype="bandpass", fs=250, output="sos") if band else None
    X, y, onset, run_id = [], [], [], []
    t0 = 0.0
    for r_i, r in enumerate(np.atleast_1d(runs)):
        fs = float(r.fs)
        trial = np.atleast_1d(r.trial).astype(int)
        sig = np.asarray(r.X, float)[:, :n_eeg].T
        if trial.size:
            if sos is not None:
                sig = sosfiltfilt(sos, sig, axis=1)
            a, b = int(round(tmin * fs)), int(round(tmax * fs))
            # 'trial' marks trial start (fixation); the cue appears 2 s later
            for k, s in enumerate(trial - 1):
                cue = s + int(2 * fs)
                X.append(sig[:, cue + a: cue + b])
                y.append(int(np.atleast_1d(r.y)[k]) - 1)
                onset.append(t0 + s / fs)
                run_id.append(r_i)
        t0 += sig.shape[1] / fs
    return dict(X=np.stack(X), y=np.array(y), times=np.array(onset), run=np.array(run_id))


def load_bnci2014_001(subject: int, path=None, band=(8.0, 30.0), tmin=0.5, tmax=2.5,
                      download: bool = True) -> dict:
    """Return ``{"T": session1, "E": session2}`` with epochs in temporal order.

    Each session dict has ``X`` (n, 22, samples), ``y`` (0..3), ``times``
    (trial onset in seconds from session start, runs concatenated) and
    ``run``. Epochs span ``[tmin, tmax]`` seconds after the cue, band-passed
    with a zero-phase 4th-order Butterworth over each continuous run.
    """
    files = fetch_bnci2014_001(subject, path) if download else {
        s: _data_dir(path) / f"A{subject:02d}{s}.mat" for s in ("T", "E")}
    return {s: _load_session(f, band, tmin, tmax) for s, f in files.items()}
