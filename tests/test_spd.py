import numpy as np
import pytest

from eegdrift import spd


def rand_spd(n, c, rng, cond=10.0):
    out = []
    for _ in range(n):
        Q, _ = np.linalg.qr(rng.standard_normal((c, c)))
        w = np.exp(rng.uniform(0, np.log(cond), c))
        out.append((Q * w) @ Q.T)
    return np.array(out)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_log_exp_roundtrip(rng):
    C = rand_spd(5, 6, rng, cond=1e4)
    np.testing.assert_allclose(spd.expm(spd.logm(C)), C, rtol=1e-8, atol=1e-10)
    S = spd.logm(C)
    np.testing.assert_allclose(spd.logm(spd.expm(S)), S, atol=1e-9)


def test_sqrt_and_invsqrt(rng):
    C = rand_spd(4, 5, rng)
    s, i = spd.sqrtm(C), spd.invsqrtm(C)
    np.testing.assert_allclose(s @ s, C, atol=1e-10)
    np.testing.assert_allclose(i @ C @ i, np.broadcast_to(np.eye(5), C.shape), atol=1e-10)


def test_matches_scipy(rng):
    import scipy.linalg as sla
    C = rand_spd(1, 6, rng)[0]
    np.testing.assert_allclose(spd.logm(C), sla.logm(C).real, atol=1e-9)
    np.testing.assert_allclose(spd.sqrtm(C), sla.sqrtm(C).real, atol=1e-9)


def test_log_exp_map_roundtrip(rng):
    C, R = rand_spd(2, 5, rng)
    np.testing.assert_allclose(spd.exp_map(spd.log_map(C, R), R), C, atol=1e-9)


def test_upper_roundtrip_and_isometry(rng):
    S = spd.logm(rand_spd(3, 5, rng))
    v = spd.upper(S)
    assert v.shape == (3, 15)
    np.testing.assert_allclose(spd.unupper(v), S, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), np.linalg.norm(S, axis=(1, 2)))


@pytest.mark.parametrize("metric", ["riemann", "logeuclid", "euclid"])
def test_mean_of_identical_matrices(rng, metric):
    C = rand_spd(1, 6, rng)[0]
    M = spd.mean(np.stack([C] * 7), metric)
    np.testing.assert_allclose(M, C, atol=1e-9)


def test_riemann_mean_of_two_is_geodesic_midpoint(rng):
    A, B = rand_spd(2, 4, rng)
    np.testing.assert_allclose(spd.mean_riemann(np.stack([A, B])), spd.geodesic(A, B, 0.5), atol=1e-8)


def test_affine_invariance_of_distance_and_mean(rng):
    C = rand_spd(6, 5, rng)
    G = rng.standard_normal((5, 5)) + 3 * np.eye(5)
    GC = G @ C @ G.T
    d0 = spd.distance_riemann(C[0], C[1:])
    d1 = spd.distance_riemann(GC[0], GC[1:])
    np.testing.assert_allclose(d0, d1, rtol=1e-7)
    M = spd.mean_riemann(C)
    np.testing.assert_allclose(spd.mean_riemann(GC), G @ M @ G.T, rtol=1e-6, atol=1e-8)


def test_recentring_removes_congruence(rng):
    """Re-centring at each domain's own mean makes tangent vectors congruence-invariant
    up to an orthogonal rotation: norms (distances to the mean) are preserved."""
    C = rand_spd(10, 4, rng)
    G = rng.standard_normal((4, 4)) + 3 * np.eye(4)
    GC = G @ C @ G.T
    v0 = spd.upper(spd.log_map(C, spd.mean_riemann(C)))
    v1 = spd.upper(spd.log_map(GC, spd.mean_riemann(GC)))
    np.testing.assert_allclose(np.linalg.norm(v0, axis=1), np.linalg.norm(v1, axis=1), rtol=1e-6)


def test_karcher_mean_is_stationary(rng):
    C = rand_spd(8, 5, rng, cond=100)
    M = spd.mean_riemann(C)
    grad = spd.log_map(C, M).mean(axis=0)
    assert np.linalg.norm(grad) < 1e-8


def test_near_singular_is_finite():
    C = np.diag([1.0, 1e-14, 1e-300])
    assert np.all(np.isfinite(spd.logm(C)))
    assert np.all(np.isfinite(spd.invsqrtm(C)))


def test_matches_pyriemann(rng):
    pr = pytest.importorskip("pyriemann")
    from pyriemann.tangentspace import TangentSpace
    try:
        from pyriemann.geometry.mean import mean_riemann
    except ImportError:  # older pyriemann
        from pyriemann.utils.mean import mean_riemann

    C = rand_spd(10, 5, rng)
    np.testing.assert_allclose(spd.mean_riemann(C), mean_riemann(C), rtol=1e-6, atol=1e-8)
    ts = TangentSpace(metric="riemann").fit(C)
    ours = spd.upper(spd.log_map(C, spd.mean_riemann(C)))
    np.testing.assert_allclose(ours, ts.transform(C), rtol=1e-5, atol=1e-7)
    assert pr is not None
