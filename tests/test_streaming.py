import numpy as np
import pytest
from sklearn.covariance import ledoit_wolf

from eegdrift import (
    AdaptiveTangentSpace,
    ExponentialReference,
    ShrinkageCovariances,
    WindowedReference,
    alpha_from_memory,
    shrinkage_covariance,
    spd,
)
from eegdrift.streams import simulate_session

from .test_spd import rand_spd


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_alpha_from_memory():
    assert alpha_from_memory(np.inf) == 0.0
    a = alpha_from_memory(10)
    # weight remaining after `memory` updates is 1/e
    assert np.isclose((1 - a) ** 10, np.exp(-1))
    with pytest.raises(ValueError):
        alpha_from_memory(-1)


def test_logeuclid_streaming_equals_batch_infinite_memory(rng):
    C = rand_spd(40, 5, rng, cond=50)
    est = ExponentialReference(np.inf, metric="logeuclid").reset(None)
    for c in C:
        est.update(c)
    np.testing.assert_allclose(est.reference_, spd.mean_logeuclid(C), rtol=1e-9, atol=1e-11)


def test_euclid_streaming_equals_batch_infinite_memory(rng):
    C = rand_spd(30, 4, rng)
    est = ExponentialReference(np.inf, metric="euclid").reset(None)
    for c in C:
        est.update(c)
    np.testing.assert_allclose(est.reference_, C.mean(0), rtol=1e-10)


def test_riemann_streaming_equals_batch_for_commuting(rng):
    """For commuting matrices the inductive geodesic mean is exactly the Karcher mean."""
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    C = np.array([(Q * np.exp(rng.normal(size=5))) @ Q.T for _ in range(25)])
    est = ExponentialReference(np.inf, metric="riemann").reset(None)
    for c in C:
        est.update(c)
    np.testing.assert_allclose(est.reference_, spd.mean_riemann(C), rtol=1e-8, atol=1e-10)


def test_riemann_streaming_close_to_batch_general(rng):
    C = rand_spd(200, 4, rng, cond=5)
    est = ExponentialReference(np.inf, metric="riemann").reset(None)
    for c in C:
        est.update(c)
    d = spd.distance_riemann(est.reference_, spd.mean_riemann(C))
    spread = np.median(spd.distance_riemann(spd.mean_riemann(C), C))
    assert d < 0.05 * spread


def test_prior_weight_infinite_memory(rng):
    C = rand_spd(9, 3, rng)
    M0 = rand_spd(1, 3, rng)[0]
    est = ExponentialReference(np.inf, metric="logeuclid", prior_weight=3).reset(M0)
    for c in C:
        est.update(c)
    expect = spd.mean_logeuclid(np.concatenate([M0[None], C]), weights=[3] + [1] * 9)
    np.testing.assert_allclose(est.reference_, expect, atol=1e-10)


def test_windowed_reference_is_mean_of_last_window(rng):
    C = rand_spd(20, 4, rng)
    est = WindowedReference(5, metric="riemann").reset(C[0])
    for c in C:
        est.update(c)
    np.testing.assert_allclose(est.reference_, spd.mean_riemann(C[-5:]), rtol=1e-6, atol=1e-8)


def test_exponential_forgets(rng):
    A, B = rand_spd(2, 4, rng)
    est = ExponentialReference(3, metric="riemann").reset(A)
    for _ in range(60):
        est.update(B)
    assert spd.distance_riemann(est.reference_, B) < 1e-6


def test_infinite_memory_transform_matches_batch_features(rng):
    """Adaptive TS with memory=inf, update-then-predict, at the last window equals
    re-centring at the cumulative mean."""
    C = rand_spd(30, 4, rng)
    ats = AdaptiveTangentSpace(memory=np.inf, metric="logeuclid", init="first",
                               update_order="update-then-predict").fit(C)
    out = ats.transform(C)
    np.testing.assert_allclose(out[-1], spd.upper(spd.log_map(C[-1], spd.mean_logeuclid(C))),
                               atol=1e-9)


def test_memory_zero_equals_fixed(rng):
    from eegdrift import FixedTangentSpace
    Ctr, Cte = rand_spd(20, 4, rng), rand_spd(15, 4, rng)
    a = AdaptiveTangentSpace(memory=0).fit(Ctr).transform(Cte)
    b = FixedTangentSpace().fit(Ctr).transform(Cte)
    np.testing.assert_allclose(a, b, atol=1e-10)


@pytest.mark.parametrize("order", ["predict-then-update", "update-then-predict"])
def test_causal_no_lookahead(rng, order):
    """Changing future windows must not change any earlier output."""
    Ctr = rand_spd(20, 4, rng)
    Cte = rand_spd(30, 4, rng)
    ats = AdaptiveTangentSpace(memory=5, update_order=order).fit(Ctr)
    out1 = ats.transform(Cte)
    Cmod = Cte.copy()
    Cmod[15:] = rand_spd(15, 4, rng, cond=1000)
    out2 = ats.transform(Cmod)
    np.testing.assert_allclose(out1[:15], out2[:15], atol=1e-12)
    assert not np.allclose(out1[15:], out2[15:])


def test_predict_then_update_first_window_uses_train_reference(rng):
    Ctr, Cte = rand_spd(20, 4, rng), rand_spd(5, 4, rng)
    ats = AdaptiveTangentSpace(memory=2).fit(Ctr)
    out = ats.transform(Cte)
    np.testing.assert_allclose(out[0], spd.upper(spd.log_map(Cte[0], ats.reference_train_)))
    # window i's feature does not depend on window i itself beyond the projection
    ats.reset()
    ats.partial_fit(Cte[:3])
    np.testing.assert_allclose(out[3], ats.partial_transform(Cte[3:4])[0], atol=1e-12)


def test_partial_transform_chunks_equal_full_stream(rng):
    Ctr, Cte = rand_spd(20, 4, rng), rand_spd(40, 4, rng)
    ats = AdaptiveTangentSpace(memory=8).fit(Ctr)
    full = ats.transform(Cte)
    ats.reset()
    chunks = [ats.partial_transform(Cte[i:i + 7]) for i in range(0, 40, 7)]
    np.testing.assert_allclose(np.vstack(chunks), full, atol=1e-12)


def test_shrinkage_matches_sklearn(rng):
    X = rng.standard_normal((3, 6, 50))
    C = shrinkage_covariance(X, "lw")
    for i in range(3):
        Xc = X[i] - X[i].mean(1, keepdims=True)
        expect, _ = ledoit_wolf(Xc.T, assume_centered=True)
        np.testing.assert_allclose(C[i], expect, rtol=1e-10)
    assert spd.is_spd(ShrinkageCovariances(0.1).fit_transform(X))


def test_pipeline_end_to_end():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    y = np.arange(100) % 2
    Ctr = simulate_session(y, seed=3, session_seed=10)
    Cte = simulate_session(y, seed=3, session_seed=11, offset=0.5)
    clf = make_pipeline(AdaptiveTangentSpace(memory=30), LogisticRegression(max_iter=500))
    clf.fit(Ctr, y)
    assert clf.score(Cte, y) > 0.7
