"""
sensitivity_maps.py — mapy czułości profilu eCHORD na dezorientację i na polaryzację (+c / −c)
w funkcji kierunku osi stożka n (normalnej próbki w układzie kryształu).

Konwencje jak w echord_cone / orient_fit: g pasywne próbka -> kryształ, kierunki wiązki w układzie
kryształu d_c = g d_s, oś stożka (z próbki) w układzie kryształu = g e_z = n.

Orientacja odniesienia dla kierunku n = (sin ϑ cos φ, sin ϑ sin φ, cos ϑ):
    g(n) = R_z(φ) R_y(ϑ)          (kolumna 3 = n; obrót wokół n = przesunięcie w ω)
Dezorientacja: g -> g R(a, δ), oś a w układzie PRÓBKI (te same K osi dla wszystkich n). Dzięki temu
kierunki równoważne przez obroty grupy punktowej (S g) dają dokładnie te same profile, a więc te same miary.

Korelacje liczone w dwóch wariantach:
  * "full": Pearson (usunięta tylko średnia, czyli harmonika 0) — jak wykres korelacja_vs_dezorientacja,
  * "band": tylko harmoniki 21–60 w ω (to samo pasmo co real_config.BAND / orient_fit.band_projector).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation

import echord_cone as ec

BAND = (21, 60)


# --------------------------------------------------------------------------- siatka
def direction_grid(step_deg=1.25, theta_max=180.0, phi_max=45.0):
    """Siatka kierunków ~równomierna w kącie bryłowym w sektorze 0 <= φ <= phi_max, 0 <= ϑ <= theta_max.

    Pierścienie co step_deg w ϑ; na pierścieniu ~ sin ϑ · phi_max / step punktów, ZAWSZE z krawędziami
    φ = 0 ([100]) i φ = phi_max ([110]) — z nich są przekroje. Zwraca (theta, phi) w stopniach.
    """
    th_rings = np.linspace(0.0, theta_max, int(round(theta_max / step_deg)) + 1)
    T, P = [], []
    for th in th_rings:
        s = np.sin(np.deg2rad(th))
        if s < 1e-9:
            T.append(th); P.append(0.0)
            continue
        m = max(1, int(round(s * phi_max / step_deg)))
        ph = np.linspace(0.0, phi_max, m + 1)
        T += [th] * ph.size; P += list(ph)
    return np.asarray(T), np.asarray(P)


def directions(theta, phi):
    t, p = np.deg2rad(theta), np.deg2rad(phi)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)


def ref_orientations(theta, phi):
    """g(n) = R_z(φ) R_y(ϑ): (N,3,3), g e_z = n."""
    return Rotation.from_euler("ZY", np.column_stack([phi, theta]), degrees=True).as_matrix()


def stereo_xy(theta, phi):
    """Rzut stereograficzny półkuli, do której należy kierunek: (x, y)/(1 + |z|)."""
    d = directions(theta, phi)
    return d[..., :2] / (1.0 + np.abs(d[..., 2]))[..., None]


def random_axes(K=32, seed=0):
    a = np.random.default_rng(seed).normal(size=(K, 3))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


# --------------------------------------------------------------------------- filtry / korelacje
def band_mask(n_omega, band=BAND):
    """Maska harmonik rfft: None -> wszystkie oprócz 0 (Pearson); (lo, hi) -> tylko pasmo."""
    k = np.arange(n_omega // 2 + 1)
    if band is None:
        return k > 0
    return (k >= band[0]) & (k <= band[1]) & (k < n_omega / 2)


def spectra(P, mask):
    """rfft profili z wyzerowanymi harmonikami spoza maski, znormalizowane (norma Parsevala = 1)."""
    F = np.fft.rfft(P, axis=-1)
    F[..., ~mask] = 0.0
    w = np.full(F.shape[-1], 2.0)
    w[0] = 1.0
    if P.shape[-1] % 2 == 0:
        w[-1] = 1.0
    nrm = np.sqrt((w * np.abs(F) ** 2).sum(-1, keepdims=True))
    return F / np.maximum(nrm, 1e-300), w


def corr_noshift(A, B, mask):
    """Korelacja (po filtrze) w tych samych ω; A, B (..., M)."""
    FA, w = spectra(A, mask)
    FB, _ = spectra(B, mask)
    return (w * (FA * np.conj(FB)).real).sum(-1)


def corr_maxshift(A, B, mask):
    """max po przesunięciach cyklicznych k korelacji A(ω) z B(ω - k); zwraca (r_max, k_best)."""
    FA, _ = spectra(A, mask)
    FB, _ = spectra(B, mask)
    M = A.shape[-1]
    c = np.fft.irfft(FA * np.conj(FB), n=M, axis=-1) * M
    k = np.argmax(c, axis=-1)
    return np.take_along_axis(c, k[..., None], -1)[..., 0], k


# --------------------------------------------------------------------------- wykres 1
def misorientation_sensitivity(mp, theta, phi, coneAngle, angleStep, deltas, K=32, seed=0,
                               bands=(None, BAND), chunk=64, verbose=True, G=None):
    """Mediana (po K osiach) korelacji profilu g(n) z profilem g(n) R(a_k, δ) dla każdego δ.

    Zwraca dict: r_med[band_name] (N, nδ), oraz czas. band_name: 'full' albo 'band'.
    G: gotowe orientacje odniesienia (N,3,3) zamiast g(n) z (theta, phi) — do kontroli symetrii.
    """
    G = ref_orientations(theta, phi) if G is None else np.asarray(G)
    axes = random_axes(K, seed)
    deltas = np.asarray(deltas, float)
    R = Rotation.from_rotvec((axes[None] * np.deg2rad(deltas)[:, None, None]).reshape(-1, 3)).as_matrix()
    R = R.reshape(deltas.size, K, 3, 3)
    masks = {("full" if b is None else "band"): band_mask(int(round(360 / angleStep)), b) for b in bands}
    out = {k: np.empty((len(G), deltas.size)) for k in masks}
    t0 = time.time()
    for s in range(0, len(G), chunk):
        g = G[s:s + chunk]
        _, p0 = mp.cone_profiles(g, coneAngle, angleStep, rep="matrix")            # (n, M)
        gr = np.einsum("nij,dkjl->ndkil", g, R).reshape(-1, 3, 3)
        _, pr = mp.cone_profiles(gr, coneAngle, angleStep, rep="matrix")
        pr = pr.reshape(len(g), deltas.size, K, -1)
        for name, m in masks.items():
            r = corr_noshift(p0[:, None, None], pr, m)                               # (n, nδ, K)
            out[name][s:s + chunk] = np.median(r, axis=-1)
        if verbose and (s // chunk) % 10 == 0:
            print(f"  {s + len(g)}/{len(G)}  {time.time() - t0:.0f} s", flush=True)
    out["time_s"] = time.time() - t0
    return out


def delta50(r_med, deltas, level=0.5):
    """Kąt, przy którym mediana r pierwszy raz spada do `level` (interpolacja liniowa); NaN, gdy nie spada."""
    r_med = np.atleast_2d(r_med)
    out = np.full(len(r_med), np.nan)
    below = r_med <= level
    has = below.any(1)
    i = np.argmax(below, axis=1)
    for n in np.flatnonzero(has):
        j = i[n]
        if j == 0:
            out[n] = deltas[0]
            continue
        r0, r1 = r_med[n, j - 1], r_med[n, j]
        out[n] = deltas[j - 1] + (r0 - level) / (r0 - r1) * (deltas[j] - deltas[j - 1])
    return out


# --------------------------------------------------------------------------- wykres 2
def polarity_measures(mp, theta, phi, coneAngle, angleStep, bands=(None, BAND), chunk=512):
    """Profil zwykły I(g d) vs odwrócony I(-g d): r bez przesunięcia i max r po przesunięciach ω."""
    G = ref_orientations(theta, phi)
    M = int(round(360 / angleStep))
    out = {}
    t0 = time.time()
    P0, P1 = [], []
    for s in range(0, len(G), chunk):
        P0.append(mp.cone_profiles(G[s:s + chunk], coneAngle, angleStep, rep="matrix")[1])
        P1.append(mp.cone_profiles(G[s:s + chunk], coneAngle, angleStep, rep="matrix", invert=True)[1])
    P0, P1 = np.concatenate(P0), np.concatenate(P1)
    for b in bands:
        name = "full" if b is None else "band"
        m = band_mask(M, b)
        out[f"r_noshift_{name}"] = corr_noshift(P0, P1, m)
        out[f"r_shift_{name}"], out[f"k_shift_{name}"] = corr_maxshift(P0, P1, m)
    out["time_s"] = time.time() - t0
    return out


def polarity_refine(mp, theta, phi, coneAngle, angleStep, band=None, max_nfev=60, verbose=True):
    """Najlepsze r po swobodnym dopasowaniu orientacji profilu ODWRÓCONEGO (invert=True) do zwykłego
    w otoczeniu g(n): start z najlepszego przesunięcia w ω (obrót wokół normalnej), potem
    orient_fit.refine (3 kąty, gain i offset wyeliminowane; band -> tylko pasmo harmonik)."""
    import orient_fit as of

    G = ref_orientations(theta, phi)
    model = of.ConeModel(mp, coneAngle, invert=True, omega_step=angleStep)
    spec = 0 if band is None else [tuple(band)]
    m = band_mask(model.omega.size, band)
    r_out, step_out = np.empty(len(G)), np.empty(len(G))
    t0 = time.time()
    for i, g in enumerate(G):
        y = mp.cone_profiles(g[None], coneAngle, angleStep, rep="matrix")[1][0]
        # start: obrót wokół normalnej (z próbki) o najlepsze przesunięcie (oba znaki, wybór po r)
        alphas = np.arange(model.omega.size) * angleStep
        Gz = g[None] @ Rotation.from_euler("z", alphas[:, None], degrees=True).as_matrix()
        rz = corr_noshift(y[None], model.profiles(Gz), m)
        g0 = Gz[int(np.argmax(rz))]
        _, r, info = of.refine(model, y, g0, 0.0, +1, n_bg_harm=spec, max_nfev=max_nfev)
        r_out[i], step_out[i] = max(r, rz.max()), info["step_deg"]
        if verbose and i % 100 == 0:
            print(f"  refine {i}/{len(G)}  {time.time() - t0:.0f} s", flush=True)
    return dict(r=r_out, step_deg=step_out, time_s=time.time() - t0)
