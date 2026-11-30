"""
fourier_features.py — cechy profili eCHORD w dziedzinie częstotliwości (harmoniki w ω)
do klasteryzacji map bez modelu.

Profil piksela y(ω) na pełnym okręgu -> X_k = rfft(z-score(y)), k = 0..n/2.
Cechy (każda funkcja zwraca macierz (n_pix, d)):
  * amplitude_features — log|X_k|: niezmiennicze względem przesunięcia w ω (obrotu wokół osi
    stolika, czyli φ1); widzą zmianę KSZTAŁTU profilu,
  * phase_features     — faza względem profilu wspólnego, arg(X_k · conj(C_k)), ważona |C_k|;
    mały obrót sieci przesuwa/odkształca profil i siedzi głównie w fazie,
  * complex_residual   — Re/Im reszty X_k − a C_k (a — gain z MNK w paśmie); z Parsevala to
    reszty z real_data.residuals_vs_common, tylko ograniczone do pasma,
  * band_power         — log mocy w pasmach harmonik (zgrubny "odcisk" widma).

FFT wymaga pełnego próbkowania, więc klatki nieważne (nasycenie, zera z rejestracji)
są najpierw uzupełniane interpolacją cykliczną (fill_invalid).
"""

from __future__ import annotations

import warnings

import numpy as np


def fill_invalid(Y, valid, min_valid=10):
    """Uzupełnia nieważne klatki interpolacją liniową po okręgu (H, W, n) -> kopia.
    Piksele z < min_valid ważnymi klatkami zostają bez zmian (i tak odpadają w `clean`)."""
    H, W, n = Y.shape
    Yf = Y.reshape(-1, n).copy()
    vf = np.asarray(valid).reshape(-1, n)
    x = np.arange(n)
    for p in np.flatnonzero(~vf.all(1)):
        k = vf[p]
        if k.sum() < min_valid:
            continue
        Yf[p, ~k] = np.interp(x[~k], x[k], Yf[p, k], period=n)
    return Yf.reshape(H, W, n)


def spatial_bin(Y, valid, b, stat="median"):
    """Binning przestrzenny b×b (tylko ważne wartości; 'median' odporna na artefakty, albo 'mean').
    Zwraca (Yb, validb); validb = co najmniej połowa wartości w bloku była ważna."""
    if b <= 1:
        return Y, valid
    H, W, n = Y.shape
    Hb, Wb = H // b, W // b
    A = np.where(valid, Y, np.nan)[:Hb * b, :Wb * b].reshape(Hb, b, Wb, b, n)
    A = np.moveaxis(A, 2, 1).reshape(Hb, Wb, b * b, n)
    with warnings.catch_warnings():                 # bloki bez ważnych wartości -> NaN -> 0
        warnings.simplefilter("ignore", RuntimeWarning)
        Yb = np.nanmedian(A, axis=2) if stat == "median" else np.nanmean(A, axis=2)
    vb = np.isfinite(A).sum(2) >= (b * b + 1) // 2
    return np.nan_to_num(Yb), vb


def spectra(Y, valid):
    """Y (H, W, n) -> X (H*W, n//2+1) complex: rfft z-score'ów po uzupełnieniu klatek."""
    H, W, n = Y.shape
    Z = fill_invalid(Y, valid).reshape(-1, n)
    Z = Z - Z.mean(1, keepdims=True)
    Z = Z / np.maximum(Z.std(1, keepdims=True), 1e-300)
    return np.fft.rfft(Z, axis=1)


def harmonics(band, n_harm):
    """Lista pasm [(lo, hi)] -> tablica indeksów harmonik (bez 0 i bez Nyquista)."""
    ks = np.concatenate([np.arange(lo, hi + 1) for lo, hi in band])
    return np.unique(ks[(ks >= 1) & (ks < n_harm - 1)])


def common_spectrum(X, rows):
    """Widmo profilu wspólnego: rfft mediany (po pikselach `rows`) z-score'ów w dziedzinie ω."""
    n = 2 * (X.shape[1] - 1)
    z = np.median(np.fft.irfft(X[rows], n=n, axis=1), axis=0)
    return np.fft.rfft(z)


def amplitude_features(X, ks):
    return np.log(np.abs(X[:, ks]) + 1e-6)


def phase_features(X, C, ks, weight=True):
    ph = np.angle(X[:, ks] * np.conj(C[ks]))
    return ph * (np.abs(C[ks]) / np.abs(C[ks]).max() if weight else 1.0)


def complex_residual(X, C, ks):
    Xb, Cb = X[:, ks], C[ks]
    a = (Xb @ np.conj(Cb)).real / np.real(Cb @ np.conj(Cb))      # gain (rzeczywisty) z MNK
    R = Xb - a[:, None] * Cb[None]
    return np.column_stack([R.real, R.imag])


def band_power(X, edges):
    """edges: krawędzie pasm, np. [1, 6, 11, 21, 41, 61, 90] -> log mocy w [e_i, e_{i+1})."""
    P = np.abs(X) ** 2
    return np.column_stack([np.log(P[:, a:b].sum(1) + 1e-12) for a, b in zip(edges[:-1], edges[1:])])


def standardize(F, rows):
    """z-score kolumn na wierszach `rows` (pozostałe wiersze przeliczone tą samą skalą)."""
    mu, sd = F[rows].mean(0), F[rows].std(0)
    return (F - mu) / np.where(sd > 0, sd, 1.0)


def eta_squared(F, labels):
    """η² każdej kolumny F względem etykiet (≥ 0): wariancja międzyklasowa / całkowita."""
    m = labels >= 0
    F, lab = F[m], labels[m]
    tot = F.var(0) * len(F)
    between = sum((lab == c).sum() * (F[lab == c].mean(0) - F.mean(0)) ** 2 for c in np.unique(lab))
    return between / np.where(tot > 0, tot, 1.0)
