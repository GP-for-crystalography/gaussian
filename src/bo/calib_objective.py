"""
calib_objective.py — wspólna kalibracja (theta, sigma_conv) jako funkcja celu dla BO.

Funkcja celu jest ta sama co w calibration.py, tylko dla pary parametrów:

    S(theta, sigma) = sum_p max_v [ -n/2 * log(1 - r_pv(theta, sigma)^2) ],

gdzie r_pv to korelacja po dopasowaniu orientacji piksela p startującego z V_v G0_p
(orient_fit.variant_scores). BO pracuje na kostce [0, 1]^2, a obiekt przelicza punkty
na wartości fizyczne w stopniach.

Zawartość:
    CalibObjective   funkcja celu (N, 2) w [0, 1]^2 -> (N,), z historią wywołań
    grid_map         S na regularnej siatce (mapa odniesienia)
    quad_peak        maksimum, krzywizna i korelacja z dopasowania paraboloidy 2D
    gp_peak          maksimum średniej GP na gęstej siatce (wynik BO)
"""
from __future__ import annotations

import time

import numpy as np
import torch

import calibration as cal
import orient_fit as of


class CalibObjective:
    """S(theta, sigma) dla zbioru pikseli kalibracyjnych.

    mp      MasterPattern
    Y       (P, n) profile pikseli kalibracyjnych
    G0      (P, 3, 3) orientacje startowe (np. g_ref powielone albo z dopasowania)
    bounds  ((theta_lo, theta_hi), (sigma_lo, sigma_hi)) [deg]
    pozostałe argumenty jak w calibration.theta_scan
    """

    def __init__(self, mp, Y, G0, bounds, phi0=0.0, sense=-1, invert=False, mask=None,
                 n_bg_harm=0, variants=None, omega_step=None, verbose=False):
        self.mp = mp
        self.Y, self.G0 = np.asarray(Y, float), np.asarray(G0, float)
        self.lo = np.array([bounds[0][0], bounds[1][0]], float)
        self.hi = np.array([bounds[0][1], bounds[1][1]], float)
        self.phi0, self.sense, self.invert = phi0, sense, invert
        self.mask, self.n_bg_harm, self.variants = mask, n_bg_harm, variants
        self.omega_step = cal._omega_step(self.Y, omega_step)
        self.verbose = verbose
        self.history = []            # (theta, sigma, S, czas [s]) każdego wywołania

    def to_physical(self, U):
        U = np.atleast_2d(U)
        return self.lo + U * (self.hi - self.lo)

    def to_unit(self, P):
        P = np.atleast_2d(P)
        return (P - self.lo) / (self.hi - self.lo)

    def evaluate(self, theta, sigma):
        """S dla jednej pary (theta, sigma) [deg]."""
        t0 = time.perf_counter()
        model = of.ConeModel(self.mp, theta, self.invert, sigma_conv_deg=sigma,
                             omega_step=self.omega_step)
        res = cal.scan_models([model], [theta], self.Y, self.G0, self.phi0, self.sense,
                              self.variants, self.mask, self.n_bg_harm, verbose=False)
        S = float(res["Lbest"].sum())
        dt = time.perf_counter() - t0
        self.history.append((theta, sigma, S, dt))
        if self.verbose:
            print(f"  theta = {theta:.4f}, sigma = {sigma:.4f}: S = {S:.2f}  ({dt:.1f} s)")
        return S

    def __call__(self, U):
        return np.array([self.evaluate(th, sg) for th, sg in self.to_physical(U)])

    @property
    def n_calls(self):
        return len(self.history)

    @property
    def time_total(self):
        return float(sum(h[3] for h in self.history))


def grid_map(obj: CalibObjective, n_theta=13, n_sigma=9):
    """Mapa odniesienia: S na siatce n_theta x n_sigma w granicach obj.
    Zwraca (thetas (T,), sigmas (K,), S (T, K))."""
    th = np.linspace(obj.lo[0], obj.hi[0], n_theta)
    sg = np.linspace(obj.lo[1], obj.hi[1], n_sigma)
    S = np.array([[obj.evaluate(t, s) for s in sg] for t in th])
    return th, sg, S


def quad_peak(theta, sigma, S, half_window=(2, 2)):
    """Maksimum z dopasowania paraboloidy 2D na oknie wokół argmax siatki.

    Zwraca słownik: theta_hat, sigma_hat, H (2x2, krzywizna S w deg^-2),
    cov = inv(-H) [deg^2] (przybliżona kowariancja z log-wiarygodności, zwykle
    zbyt optymistyczna przy strukturalnym niedopasowaniu), corr (korelacja theta-sigma).
    """
    i, k = np.unravel_index(np.argmax(S), S.shape)
    wi, wk = half_window
    i0, i1 = max(0, i - wi), min(len(theta), i + wi + 1)
    k0, k1 = max(0, k - wk), min(len(sigma), k + wk + 1)
    T, K = np.meshgrid(theta[i0:i1] - theta[i], sigma[k0:k1] - sigma[k], indexing="ij")
    x, y, z = T.ravel(), K.ravel(), S[i0:i1, k0:k1].ravel()
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
    g = np.array([c[1], c[2]])
    out = dict(H=H, theta_grid=float(theta[i]), sigma_grid=float(sigma[k]), on_edge=False)
    if np.all(np.linalg.eigvalsh(H) < 0):           # rzeczywiste maksimum paraboloidy
        delta = -np.linalg.solve(H, g)
        cov = np.linalg.inv(-H)
        out.update(theta_hat=float(theta[i] + delta[0]), sigma_hat=float(sigma[k] + delta[1]),
                   cov=cov, corr=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])))
    else:                                            # np. maksimum na brzegu siatki
        out.update(theta_hat=float(theta[i]), sigma_hat=float(sigma[k]), cov=None, corr=np.nan,
                   on_edge=True)
    return out


def gp_peak(model, obj: CalibObjective, n=201):
    """Maksimum średniej a posteriori GP na siatce n x n w [0, 1]^2 -> (theta, sigma) [deg]."""
    u = np.linspace(0, 1, n)
    U = np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)
    # (N, 1, 2): każdy punkt osobno (q = 1), bez łącznej kowariancji N x N
    with torch.no_grad():
        Ut = torch.as_tensor(U, dtype=torch.float64).unsqueeze(1)
        mu = model.posterior(Ut).mean.reshape(-1).numpy()
    return obj.to_physical(U[np.argmax(mu)])[0]
