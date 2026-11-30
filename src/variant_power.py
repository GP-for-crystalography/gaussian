"""
variant_power.py — moc rozróżniania wariantów pseudosymetrycznych w zależności od kąta.

Pytanie (docs/notatki/todo.md): w których miejscach profilu (kąt ψ wzdłuż stożka), w których pasmach harmonik
i przy jakim pochyleniu θ / jakiej orientacji 6 wariantów V_j g daje się od siebie odróżnić.

Ramy (regresja liniowa, szum gaussowski i.i.d. o odchyleniu σ):
  * dane z wariantu j: y = P_j + ε, P_j = profil modelu (cone) dla V_j g,
  * hipoteza i: y ≈ B b + a S_i (+ J_i δ), gdzie
      B   — harmoniki tła 0..n_bg (offset i wolne tło, jak bg_projector),
      a   — gain,
      S_i — szablon hipotezy i: P_i (orientacja ustalona) albo profil po pełnym dopasowaniu
            orientacji wariantu i do danych j (fitted_templates -> orient_fit.refine),
      J_i — jakobian profilu po małym obrocie g -> g R(δ) (3 kolumny, [1/deg]); małe korekty
            (linearyzacja). Profil jest silnie nieliniowy już przy ~0.05°, więc sama
            linearyzacja nie zastępuje refine — stąd szablony pseudo-prawdziwe.
  * odległość niezaszumiona: ΔRSS_ij = ||(I − Π_{A_i}) P_j||²  (RSS hipotezy i, gdy prawdą jest j),
  * separacja s_ij = sqrt(ΔRSS_ij) / σ — różnica log-wiarygodności to s²/2; przy dwóch
    hipotezach prawdopodobieństwo pomyłki ≈ Φ(−s/2).

Poziom szumu: SNR = std(profilu bez średniej) / σ — tak samo jak SNR z korelacji sąsiadów
w real_data.quality_maps (r = SNR² / (1 + SNR²)).

Wszystko liczy się na siatce ω pomiaru; okno (maska) wybiera fragment ψ, a pasmo
(band_projector) wybiera harmoniki.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

import orient_fit as of


# ==========================================================================
# Warianty i ich opis
# ==========================================================================
_AX = ["x", "y", "z"]


def variant_labels(G):
    """Krótki opis wariantów: kierunek osi c w układzie próbki, np. 'V3 c≈+z'."""
    out = []
    for j, g in enumerate(np.asarray(G)):
        c = g[2]                                  # oś c kryształu w układzie próbki = wiersz 2
        k = int(np.argmax(np.abs(c)))
        out.append(f"V{j} c≈{'+' if c[k] > 0 else '−'}{_AX[k]}")
    return out


def pair_types(G):
    """Lista par (i, j, typ) dla i < j; typ = '180°' (ta sama oś c, odwrócona polarność)
    albo '90°' (inna oś c)."""
    G = np.asarray(G)
    out = []
    for i, j in itertools.combinations(range(len(G)), 2):
        d = float(G[i, 2] @ G[j, 2])
        out.append((i, j, "180°" if d < -0.5 else ("0°" if d > 0.5 else "90°")))
    return out


# ==========================================================================
# Profile, jakobiany, macierze bazowe
# ==========================================================================
def profiles_and_jac(model, G, eps_deg=0.02):
    """Profile P (k, n) i jakobiany J (k, n, 3) [na stopień] dla orientacji G (k, 3, 3).

    J[:, :, m] = dP / dδ_m przy g -> g R(δ) (ta sama konwencja co orient_fit.refine),
    różnice centralne.
    """
    G = np.asarray(G, dtype=float).reshape(-1, 3, 3)
    P = model.profiles(G)
    J = np.empty(P.shape + (3,))
    for m in range(3):
        v = np.zeros(3)
        v[m] = np.deg2rad(eps_deg)
        Rp = Rotation.from_rotvec(v).as_matrix()
        Rm = Rotation.from_rotvec(-v).as_matrix()
        J[..., m] = (model.profiles(G @ Rp) - model.profiles(G @ Rm)) / (2 * eps_deg)
    return P, J


def nuisance_basis(n, n_bg=3):
    """Harmoniki 0..n_bg na pełnym okręgu (n, 1 + 2 n_bg)."""
    w = 2 * np.pi * np.arange(n) / n
    cols = [np.ones(n)]
    for k in range(1, n_bg + 1):
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.column_stack(cols)


def _orth(A, tol=1e-9):
    U, S, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, S > tol * S.max()] if S.size and S.max() > 0 else U[:, :0]


def _window_T(n, window=None, band=None):
    """Operator T (m, n): pełny profil -> klatki okna (i ewentualnie baza pasma na nich)."""
    keep = np.ones(n, bool) if window is None else np.asarray(window, bool)
    T = np.eye(n)[keep]
    if band is not None:
        U = _orth(of.band_projector(n, band, keep))
        T = U.T @ T
    return T


def fitted_templates(model, G, P, window=None, band=None, n_bg=3, max_nfev=100):
    """Szablony pseudo-prawdziwe T (k, k, n): T[i, j] = profil hipotezy i po pełnym dopasowaniu
    orientacji (orient_fit.refine, start z G_i) do NIEZASZUMIONYCH danych z wariantu j,
    w tym samym oknie/paśmie. T[j, j] = P_j. Zwraca też kroki obrotu [deg] (k, k).

    To jest to, co zrobi algorytm: wariant i "obróci się", żeby udawać j; zostaje różnica
    nieredukowalna. Koszt: k(k−1) wywołań refine (~5 ms każde).
    """
    P = np.asarray(P, float)
    k, n = P.shape
    spec = band if band is not None else n_bg
    T = np.repeat(P[None], k, 0).copy()
    steps = np.zeros((k, k))
    for j in range(k):
        for i in range(k):
            if i == j:
                continue
            g, _, info = of.refine(model, P[j], G[i], 0.0, +1, window, spec, max_nfev=max_nfev)
            T[i, j] = model.profiles(g)[0]
            steps[i, j] = info["step_deg"]
    return T, steps


def residual_makers(P, J=None, n_bg=3, window=None, band=None, T=None):
    """Macierze M[i, j] = I − Π_{A_ij} (k, k, m, m) w przestrzeni okna/pasma i operator Top (m, n).

    A_ij = [harmoniki tła 0..n_bg, szablon hipotezy i, (J_i)] — szablon to P_i (T=None)
    albo pseudo-prawdziwy T[i, j] (z fitted_templates), gdy prawdą jest wariant j.
    window: maska bool (n,) — tylko te klatki (fragment ψ),
    band:   lista pasm [(lo, hi)] — tylko te harmoniki (liczone NA klatkach okna),
    J:      jakobiany (k, n, 3) — małe korekty orientacji (linearyzacja), albo None.
    """
    P = np.asarray(P, float)
    k, n = P.shape
    Top = _window_T(n, window, band)
    m = Top.shape[0]
    B = Top @ nuisance_basis(n, n_bg)
    M = np.empty((k, k, m, m))
    for i in range(k):
        for j in range(k):
            if T is None and j > 0:            # szablon nie zależy od j -> kopia
                M[i, j] = M[i, 0]
                continue
            tmpl = P[i] if T is None else T[i, j]
            cols = [B, (Top @ tmpl)[:, None]]
            if J is not None:
                cols.append(Top @ J[i])
            Q = _orth(np.column_stack(cols))
            M[i, j] = np.eye(m) - Q @ Q.T
    return M, Top


def noise_sigma(P, snr):
    """σ szumu dla danego SNR (std profilu bez średniej / σ), uśrednione po wariantach."""
    return float(np.mean(np.std(P, axis=1))) / snr


def delta_rss(P, J=None, n_bg=3, window=None, band=None, T=None):
    """ΔRSS_ij (k, k): RSS hipotezy i dla niezaszumionych danych z wariantu j (przekątna = 0)."""
    M, Top = residual_makers(P, J, n_bg, window, band, T)
    Y = P @ Top.T                                              # (k, m)
    return np.einsum("jm,ijmn,jn->ij", Y, M, Y)


def separation(P, snr, J=None, n_bg=3, window=None, band=None, T=None):
    """s_ij = sqrt(ΔRSS_ij) / σ (k, k). Asymetryczna: wiersz = hipoteza, kolumna = prawda."""
    return np.sqrt(np.clip(delta_rss(P, J, n_bg, window, band, T), 0, None)) / noise_sigma(P, snr)


def residual_profiles(P, J=None, n_bg=3, T=None):
    """Reszty r_ij(ω) (k, k, n) na pełnym okręgu — różnica, której hipoteza i NIE potrafi
    wyjaśnić, gdy prawdą jest j. Kwadrat r_ij(ω) = udział klatki ω w ΔRSS_ij."""
    M, _ = residual_makers(P, J, n_bg, T=T)
    return np.einsum("ijmn,jn->ijm", M, P)


# ==========================================================================
# Monte Carlo: skuteczność wyboru wariantu
# ==========================================================================
def mc_accuracy(P, snr, J=None, n_bg=3, window=None, band=None, T=None, n_trials=1000, seed=0,
                return_confusion=False):
    """Odsetek poprawnych wyborów wariantu (argmin RSS po hipotezach) przy szumie gaussowskim.

    Dla każdego wariantu prawdziwego j: n_trials profili y = P_j + σ ε (szum na WSZYSTKICH
    klatkach, potem okno/pasmo). Zwraca średnią skuteczność (i macierz pomyłek k×k:
    wiersz = prawda, kolumna = wybór).
    """
    P = np.asarray(P, float)
    k, n = P.shape
    rng = np.random.default_rng(seed)
    sig = noise_sigma(P, snr)
    M, Top = residual_makers(P, J, n_bg, window, band, T)
    conf = np.zeros((k, k))
    for j in range(k):
        Yn = (P[j] + sig * rng.standard_normal((n_trials, n))) @ Top.T     # (N, m)
        rss = (np.matmul(Yn[None], M[:, j]) * Yn[None]).sum(-1).T           # (N, k), BLAS
        conf[j] = np.bincount(rss.argmin(1), minlength=k) / n_trials
    acc = float(np.trace(conf) / k)
    return (acc, conf) if return_confusion else acc


def windows(n, width_frames, step_frames=1):
    """Okna cykliczne: lista (środek [indeks], maska (n,))."""
    out = []
    for c in range(0, n, step_frames):
        idx = (c - width_frames // 2 + np.arange(width_frames)) % n
        m = np.zeros(n, bool)
        m[idx] = True
        out.append((c, m))
    return out


def summarize_sep(S, pairs):
    """Minimalna separacja (obie strony pary) dla każdego typu par: dict typ -> min s."""
    out = {}
    for i, j, t in pairs:
        s = min(S[i, j], S[j, i])
        out[t] = min(out.get(t, np.inf), s)
    out["wszystkie"] = min(out.values())
    return out
