"""Testy variant_power (syntetyczny master 4mm) i fourier_features."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourier_features as ff    # noqa: E402
import orient_fit as of          # noqa: E402
import variant_power as vp       # noqa: E402
from test_orient_fit import mp   # noqa: E402,F401  (fixture: syntetyczny master 4mm)


def _variants(mp, theta=40.0, seed=3):
    model = of.ConeModel(mp, theta)
    G = np.einsum("vij,jk->vik", of.pseudo_variants(), of.random_orientations(1, seed)[0])
    return model, G


def test_pair_types_counts(mp):
    _, G = _variants(mp)
    t = [p[2] for p in vp.pair_types(G)]
    assert t.count("180°") == 3 and t.count("90°") == 12


def test_jacobian_matches_rotation(mp):
    model, G = _variants(mp)
    P, J = vp.profiles_and_jac(model, G[:1])
    d = np.array([0.003, -0.002, 0.005])                      # [deg]
    from scipy.spatial.transform import Rotation
    P2 = model.profiles(G[:1] @ Rotation.from_rotvec(np.deg2rad(d)).as_matrix())
    assert of.pearson(P2[0] - P[0], (J @ d)[0]) > 0.9     # kierunek zmiany zgodny


def test_delta_rss_diagonal_zero_and_rotation_helps(mp):
    model, G = _variants(mp)
    P, J = vp.profiles_and_jac(model, G)
    D0 = vp.delta_rss(P)
    D1 = vp.delta_rss(P, J)
    assert np.allclose(np.diag(D0), 0, atol=1e-8) and np.allclose(np.diag(D1), 0, atol=1e-8)
    assert np.all(D1 <= D0 + 1e-9)                         # więcej regresorów -> mniejszy RSS


def test_fitted_templates_absorb_some_difference(mp):
    model, G = _variants(mp)
    P, J = vp.profiles_and_jac(model, G)
    T, steps = vp.fitted_templates(model, G, P)
    D0, DT = vp.delta_rss(P), vp.delta_rss(P, J, T=T)
    off = ~np.eye(6, dtype=bool)
    assert np.all(DT[off] <= D0[off] * 1.001) and np.all(steps[off] < 5.0)


def test_mc_accuracy_limits(mp):
    model, G = _variants(mp)
    P, J = vp.profiles_and_jac(model, G)
    assert vp.mc_accuracy(P, 1e4, J, n_trials=50) == 1.0
    assert vp.mc_accuracy(P, 1e-4, J, n_trials=600) < 0.35   # szum dominuje -> ~1/6


def test_window_and_band_shapes(mp):
    model, G = _variants(mp)
    P, J = vp.profiles_and_jac(model, G)
    c, m = vp.windows(P.shape[1], 30, 10)[0]
    assert m.sum() == 30
    S = vp.separation(P, 1.0, J, window=m, band=[(5, 12)])
    assert S.shape == (6, 6) and np.all(np.isfinite(S))


def test_fill_invalid_and_phase_shift():
    n = 120
    w = 2 * np.pi * np.arange(n) / n
    y = np.cos(3 * w) + 0.5 * np.sin(7 * w)
    Y = np.stack([y, np.roll(y, 2)])[None]                 # (1, 2, n)
    valid = np.ones_like(Y, bool)
    valid[0, 0, 10:13] = False
    Yb = Y.copy(); Yb[0, 0, 10:13] = 99.0
    Yf = ff.fill_invalid(Yb, valid)
    assert np.abs(Yf[0, 0, 10:13] - y[10:13]).max() < 0.2     # interpolacja liniowa
    X = ff.spectra(Y, np.ones_like(Y, bool))
    ks = np.array([3, 7])
    A = ff.amplitude_features(X, ks)
    assert np.allclose(A[0], A[1])                         # amplituda nie widzi przesunięcia
    ph = ff.phase_features(X, X[0], ks, weight=False)
    assert np.allclose(ph[1], -2 * np.pi * ks * 2 / n)     # faza = liniowa w k


def test_spatial_bin_median():
    Y = np.arange(4 * 4 * 3, dtype=float).reshape(4, 4, 3)
    v = np.ones_like(Y, bool)
    Yb, vb = ff.spatial_bin(Y, v, 2)
    assert Yb.shape == (2, 2, 3) and vb.all()
    assert np.isclose(Yb[0, 0, 0], np.median([Y[0, 0, 0], Y[0, 1, 0], Y[1, 0, 0], Y[1, 1, 0]]))
