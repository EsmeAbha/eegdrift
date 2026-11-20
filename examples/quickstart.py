"""60-second tour on synthetic data (no download).

Session 2 has a congruence offset plus slow drift. The same session is
decoded twice: once interleaved (tau_blk ~ 1) and once in blocks of 40
windows. Short memory helps on the first and hurts on the second, and the
diagnostic predicts it.
"""

import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

from eegdrift import (
    AdaptiveTangentSpace,
    block_labels,
    block_structure_report,
    recommend_memory,
    simulate_session,
)

rng = np.random.default_rng(0)
y1 = rng.integers(0, 2, 300)
X1 = simulate_session(y1, class_separation=0.8, seed=7, session_seed=1)

y2_inter = np.tile([0, 1], 150)
y2_block = block_labels(300, 2, 40, rng=1)

for name, y2 in [("interleaved", y2_inter), ("blocks of 40", y2_block)]:
    X2 = simulate_session(y2, class_separation=0.8, offset=1.2, drift=0.8, seed=7, session_seed=2)
    print(f"\n== session 2, {name}")
    for mu in [0, 4, recommend_memory(y2)]:
        clf = make_pipeline(AdaptiveTangentSpace(memory=mu), LDA(solver="lsqr", shrinkage="auto"))
        acc = clf.fit(X1, y1).score(X2, y2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            risk = block_structure_report(y2, mu, warn=False).risk if mu else "none (fixed)"
        print(f"  memory={mu:7.1f}  accuracy={acc:.3f}  diagnostic risk={risk}")
