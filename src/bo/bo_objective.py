"""
Funckja celu do optymalizacj Bayesowskiej


model -> uczony model GP,
profile -> profil kanoniczny, do którego dopasowujemy się
band -> zakres harmonik sferycznych brany pod uwagę przy obliczaniu korelacji FFT (np. (21, 60) dla harmonik 21-60) -> wartośc wzięta z analizy danych
mode -> tryb działania: "marginal" lub "max"
    marginal -> obliczamy wiarygodność brzegową
    max -> szukamy maksimum korelacji
sigma2 -> wariancja szumu, jeśli jest znana, to podajemy, jeśli nie, to zostawiamy None i GP będzie ją estymował

"""
import numpy as np
from scipy.special import logsumexp
from src.orient_fit import Bank, shift_correlation, make_projector
from src import echord_cone as ec



# ---------------------------------------------------------------- n <-> (Phi, phi2)
def angles_to_n(angles):
    """(N, 2) [deg] (Phi, phi2) -> (N, 3); n = R e_z = (s2 sPhi, c2 sPhi, cPhi)."""
    Phi, phi2 = np.deg2rad(np.atleast_2d(angles)).T
    return np.column_stack([np.sin(phi2) * np.sin(Phi),
                            np.cos(phi2) * np.sin(Phi),
                            np.cos(Phi)])


def n_to_angles(n):
    """(N, 3) -> (N, 2) [deg]."""
    n = np.atleast_2d(n)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    Phi = np.rad2deg(np.arccos(np.clip(n[:, 2], -1.0, 1.0)))
    phi2 = np.rad2deg(np.arctan2(n[:, 0], n[:, 1])) % 360.0   # x = s2 sPhi, y = c2 sPhi
    return np.column_stack([Phi, phi2])


def bandpass_psi(F, band):
    """Zostawia harmoniki band[0]..band[1] profilu kanonicznego (w psi tak samo jak w omega)."""
    X = np.fft.rfft(F, axis=1)
    k = np.arange(X.shape[1])
    X[:, (k < band[0]) | (k > band[1])] = 0.0
    return np.fft.irfft(X, n=F.shape[1], axis=1)


# ---------------------------------------------------------------- funkcja celu
class ScreenObjective:
    """f(n) dla jednego zmierzonego profilu: max po przesunięciach albo wiarygodność brzegowa po phi1."""

    def __init__(self, model, profile, phi0=0.0, sense=-1, mask=None,
                 band=(21, 60), mode="max", sigma2=None):
        self.model, self.phi0, self.sense = model, phi0, sense
        self.band, self.mode, self.sigma2 = band, mode, sigma2
        self.mask = None if mask is None else np.asarray(mask, bool)

        y = np.asarray(profile, dtype=float).copy()
        keep = np.ones(y.size, bool) if self.mask is None else self.mask
        
        if band is not None:                                  # rzut pomiaru na pasmo
            y[keep] = make_projector(y.size, [band], keep) @ y[keep]
        
        
        self.y = y
        yk = y[keep]
        
        self.S = np.sum((yk - yk.mean()) ** 2)                # do wiarygodności -> odchllenie od średniej

        if mode == "marginal" and sigma2 is None:
            raise ValueError("mode='marginal' wymaga sigma2")
        self.n_eval = 0                                       # licznik wywołań modelu


    def _r_all(self, n):
        """r[i, j]: korelacja z profilem dla kierunku n_i przy przesunięciu j (wszystkie j naraz)."""
        ang = n_to_angles(n)
        F = self.model.canonical(ang).astype(np.float64)
        
        if self.band is not None:
            F = bandpass_psi(F, self.band)
        
        bank = Bank(ang, F.astype(np.float32), self.model.dpsi).prepare()
        self.n_eval += len(ang)
        return shift_correlation(bank, self.y, self.model.omega,
                                 self.phi0, self.sense, self.mask)   # (N, M)


    def __call__(self, n):

        r = self._r_all(n)
        # gdy max
        if self.mode == "max":
            return r.max(axis=1)
        
        #  marginal: wiarygodność brzegowa po phi1 (jednorodny prior); ujemne r = ujemne wzmocnienie, odrzucamy
        rp = np.clip(r, 0.0, None)
        logL = -self.S * (1.0 - rp ** 2) / (2.0 * self.sigma2)
        return logsumexp(logL, axis=1) - np.log(r.shape[1])


    def best_R(self, n):
        """Macierz R (N, 3, 3) dla najlepszego przesunięcia — start do refine."""
        ang = n_to_angles(n)
        j = self._r_all(n).argmax(axis=1)
        e = np.column_stack([j * self.model.dpsi, ang])       # (phi1, Phi, phi2), jak w global_search
        return ec.bunge_to_matrix(e)