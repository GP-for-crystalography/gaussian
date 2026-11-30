"""
real_helpers.py — funkcje pomocnicze używane w kilku notebookach `real_*` (wcześniej zdefiniowane
lokalnie w real_data.ipynb). Wszystko, czego potrzebują, dostają w argumentach.
"""
import numpy as np
import pandas as pd

import orient_fit as of

BANDS_DIAG = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 60), (61, 90)]


def zunit(x):
    """Profil bez średniej, o normie 1 (do 1 − r jako iloczynu skalarnego)."""
    x = np.asarray(x, float)
    return (x - x.mean()) / np.linalg.norm(x - x.mean())


def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def variant_vs_class(model, g_ref, cprof, spec, variants, sense=+1):
    """1 − r między symulowanymi wariantami V·g_ref i między zmierzonymi klasami, po rzucie spec.
    Zwraca (Zs, Zc, 1 − Zs Zsᵀ, 1 − Zc Zcᵀ)."""
    n = np.shape(cprof)[-1]
    Pp = of.make_projector(n, spec)
    Zs_ = unit(model.profiles(variants @ g_ref, 0.0, sense) @ Pp.T)
    Zc_ = unit(np.asarray(cprof) @ Pp.T)
    return Zs_, Zc_, 1 - Zs_ @ Zs_.T, 1 - Zc_ @ Zc_.T


def coherence_table(y, mu, Zs_, bands=BANDS_DIAG):
    """Zgodność model–pomiar w pasmach harmonik i udział różnic wariantów w każdym paśmie."""
    FY, FM = np.fft.rfft(y), np.fft.rfft(mu)
    rows = []
    for lo, hi in bands:
        s = slice(lo, hi + 1)
        coh = np.real(np.sum(FY[s] * np.conj(FM[s]))) / np.sqrt(np.sum(abs(FY[s]) ** 2) * np.sum(abs(FM[s]) ** 2))
        dv = np.mean([np.sum(abs(np.fft.rfft(Zs_[i] - Zs_[j])[s]) ** 2) / np.sum(abs(np.fft.rfft(Zs_[i] - Zs_[j])) ** 2)
                      for i in range(len(Zs_)) for j in range(len(Zs_)) if i != j])
        rows.append(dict(harmoniki=f"{lo}–{hi}", zgodność=coh,
                         udział_pomiaru=np.sum(abs(FY[s]) ** 2) / np.sum(abs(FY) ** 2), udział_różnic_wariantów=dv))
    return pd.DataFrame(rows)


def class_pairs(Zs_, Zc_):
    """Dla każdej pary klas: która para wariantów najlepiej tłumaczy różnicę ich profili."""
    rows = []
    for i in range(len(Zc_)):
        for j in range(i + 1, len(Zc_)):
            dm = Zc_[i] - Zc_[j]
            cand = sorted([((dm @ (Zs_[a] - Zs_[b])) / np.linalg.norm(dm) / np.linalg.norm(Zs_[a] - Zs_[b]), a, b)
                           for a in range(len(Zs_)) for b in range(len(Zs_)) if a != b], reverse=True)
            rows.append(dict(klasy=f"{i}−{j}", r_1=cand[0][0], pary_1=f"V{cand[0][1]}−V{cand[0][2]}",
                             r_2=cand[1][0], pary_2=f"V{cand[1][1]}−V{cand[1][2]}"))
    return pd.DataFrame(rows)


def stripe_coordinate(XY, alpha_deg):
    """Współrzędna w poprzek pasków [px] dla kierunku pasków α (układ obrazu)."""
    a = np.deg2rad(alpha_deg)
    return XY @ np.array([-np.sin(a), np.cos(a)])


def cross_profile(V, m, u_perp, step=0.5, min_n=6):
    """Mediana wielkości V (P,) albo (P, k) w przedziałach współrzędnej u_perp (tylko piksele m).
    Zwraca (środki przedziałów, profil (n_bins, k))."""
    V = np.asarray(V).reshape(len(u_perp), -1)
    edges = np.arange(np.floor(u_perp[m].min()), np.ceil(u_perp[m].max()) + step, step)
    idx = np.digitize(u_perp, edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    out = np.array([np.nanmedian(V[m & (idx == b)], axis=0) if (m & (idx == b)).sum() >= min_n
                    else np.full(V.shape[1], np.nan) for b in range(1, len(edges))])
    return mid, out
