"""Behavioural tests: adaptation must help under drift and hurt under long class blocks."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from eegdrift import (
    AdaptiveTangentSpace,
    FixedTangentSpace,
    StaticRecentering,
    block_labels,
    block_structure_report,
    simulate_session,
)

CLS_SEED = 7


def _fit(tr, y):
    return LDA(solver="lsqr", shrinkage="auto").fit(tr, y)


def _acc(transformer, Ctr, ytr, Cte, yte):
    Ftr = transformer.fit_transform(Ctr)
    clf = _fit(Ftr, ytr)
    return clf.score(transformer.transform(Cte), yte)


def test_adaptation_helps_under_session_drift():
    rng = np.random.default_rng(0)
    ytr = rng.integers(0, 2, 200)
    yte = rng.integers(0, 2, 300)  # interleaved: tau_blk ~ 1-2
    Ctr = simulate_session(ytr, class_separation=0.8, seed=CLS_SEED, session_seed=1)
    Cte = simulate_session(yte, class_separation=0.8, offset=1.2, drift=0.8,
                           seed=CLS_SEED, session_seed=2)
    fixed = _acc(FixedTangentSpace(), Ctr, ytr, Cte, yte)
    adapt = _acc(AdaptiveTangentSpace(memory=30), Ctr, ytr, Cte, yte)
    static = _acc(StaticRecentering(), Ctr, ytr, Cte, yte)
    assert block_structure_report(yte, 30, warn=False).risk == "low"
    assert adapt > fixed + 0.15, (fixed, adapt)
    assert static > fixed + 0.1


def test_adaptation_hurts_with_long_class_blocks():
    rng = np.random.default_rng(0)
    ytr = rng.integers(0, 2, 200)
    yte = block_labels(300, 2, 50, rng=3)  # tau_blk = 50 windows
    Ctr = simulate_session(ytr, class_separation=0.8, seed=CLS_SEED, session_seed=1)
    Cte = simulate_session(yte, class_separation=0.8, seed=CLS_SEED, session_seed=1)  # no drift
    fixed = _acc(FixedTangentSpace(), Ctr, ytr, Cte, yte)
    short = _acc(AdaptiveTangentSpace(memory=5), Ctr, ytr, Cte, yte)
    rep = block_structure_report(yte, 5, warn=False)
    assert rep.risk == "high"
    assert short < fixed - 0.15, (fixed, short)


def test_gain_flips_sign_with_memory_over_tau():
    """Same drifting session, two orders. Short memory wins on the interleaved stream
    and loses on the blocked stream; long memory is safe on both."""
    rng = np.random.default_rng(4)
    ytr = rng.integers(0, 2, 200)
    Ctr = simulate_session(ytr, class_separation=0.8, seed=CLS_SEED, session_seed=1)
    yte = np.repeat([0, 1], 150)
    Cte_all = simulate_session(yte, class_separation=0.8, offset=1.2, drift=0.8,
                               seed=CLS_SEED, session_seed=2)
    inter = np.argsort(np.r_[np.arange(150) * 2, np.arange(150) * 2 + 1])  # 0,1,0,1,...
    blocked = np.concatenate([np.arange(i, i + 30) for s in range(5)
                              for i in (s * 30, 150 + s * 30)])  # blocks of 30
    ok = {}
    for name, idx in [("inter", inter), ("blocked", blocked)]:
        Ct, yt = Cte_all[idx], yte[idx]
        fixed = _acc(FixedTangentSpace(), Ctr, ytr, Ct, yt)
        ok[name] = {mu: _acc(AdaptiveTangentSpace(memory=mu), Ctr, ytr, Ct, yt) - fixed
                    for mu in (2, 150)}
    assert ok["inter"][2] > 0.3  # tau_blk=1: memory 2 > tau_blk, big gain
    assert ok["blocked"][2] < ok["inter"][2] - 0.25  # tau_blk=30: memory 2 << tau_blk
    assert ok["blocked"][150] > 0.05
