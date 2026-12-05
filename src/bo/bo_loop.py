"""
Pętla optymalizacji bayesowskiej (BoTorch) na skończonym zbiorze kandydatów.

make_gp  -- buduje i dopasowuje GP (SingleTaskGP) do danych (X, Y)
run_bo   -- przeszukuje kandydatów: start losowy, potem w każdej iteracji
            dopasowanie GP -> akwizycja na wszystkich kandydatach -> jedna ewaluacja

Funkcja celu (np. ScreenObjective) przyjmuje tablicę numpy (N, d) i zwraca (N,).
"""
import time

import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement, LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

ACQ = {"logei": LogExpectedImprovement, "ei": ExpectedImprovement}


def make_gp(train_X, train_Y, kernel="matern52", noise=1e-4, fit=True, ard=False) -> SingleTaskGP:
    """GP z jedną skalą długości (izotropowy) albo osobną na wymiar (ard=True).
    noise=None -> szum dopasowywany."""
    ard_dims = train_X.shape[-1] if ard else None
    if kernel == "matern52":
        covar_module = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=ard_dims))
    elif kernel == "rbf":
        covar_module = ScaleKernel(RBFKernel(ard_num_dims=ard_dims))
    else:
        raise ValueError(f"Nieznany kernel: {kernel}")

    train_Yvar = None if noise is None else torch.full_like(train_Y, noise)
    model = SingleTaskGP(train_X, train_Y, train_Yvar=train_Yvar,
                         covar_module=covar_module,
                         outcome_transform=Standardize(m=1))
    if fit:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def _eval(objective, X: torch.Tensor) -> torch.Tensor:
    """Funkcja celu na numpy -> tensor float64 (N, 1)."""
    y = objective(X.detach().cpu().numpy())
    return torch.as_tensor(np.asarray(y), dtype=torch.float64).reshape(-1, 1)


def run_bo(objective, candidates, n_init=20, budget=200, acq="logei", seed=0,
           kernel="matern52", noise=1e-4, ard=False, init_idx=None, verbose=False) -> dict:
    """BO na skończonym zbiorze kandydatów; budget = łączna liczba ewaluacji (ze startowymi).

    Zwraca słownik:
        idx           (budget,)   indeksy sprawdzonych kandydatów, w kolejności
        X, Y          (budget, d), (budget,)
        best_so_far   (budget,)   najlepsza wartość po k+1 ewaluacjach
        lengthscale   (budget - n_init,)  dopasowana skala długości w kolejnych iteracjach
        times         (budget - n_init,)  czas iteracji [s] (dopasowanie GP + akwizycja + ewaluacja)
    """
    
    if acq not in ACQ:
        raise ValueError(f"Nieznana funkcja akwizycji: {acq}")
    acq_cls = ACQ[acq]

    candidates = torch.as_tensor(np.asarray(candidates), dtype=torch.float64)
    n_cand = len(candidates)
    budget = min(budget, n_cand)

    # punkty startowe: losowe indeksy (spirala Fibonacciego jest uporządkowana od bieguna)
    if init_idx is not None:                     # własne punkty startowe (np. siatka 3x3)
        idx = [int(i) for i in init_idx]
        n_init = len(idx)
    else:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n_cand, generator=g)[:n_init].tolist()
    X = candidates[idx]
    Y = _eval(objective, X)

    visited = torch.zeros(n_cand, dtype=torch.bool)
    visited[idx] = True
    lengthscale, times = [], []

    for it in range(n_init, budget):
        t0 = time.perf_counter()

        # 1. GP na wszystkich dotychczasowych punktach
        model = make_gp(X, Y, kernel=kernel, noise=noise, ard=ard)
        lengthscale.append(model.covar_module.base_kernel.lengthscale.detach().numpy().ravel())

        # 2. akwizycja na kandydatach (q = 1 -> kształt (N, 1, d)), bez sprawdzonych
        with torch.no_grad():
            acq_f = acq_cls(model, best_f=Y.max().item())
            vals = acq_f(candidates.unsqueeze(1))
            vals[visited] = -torch.inf

        # 3. jedna nowa ewaluacja
        j = int(vals.argmax())
        visited[j] = True
        idx.append(j)
        x_next = candidates[j:j + 1]
        X = torch.cat([X, x_next])
        Y = torch.cat([Y, _eval(objective, x_next)])

        times.append(time.perf_counter() - t0)
        if verbose:
            print(f"[{it + 1}/{budget}] best = {Y.max().item():.4f}, "
                  f"l = {np.round(lengthscale[-1], 4)}, {times[-1]:.2f} s")

    Yf = Y.squeeze(-1)
    return {
        "idx": np.asarray(idx),
        "X": X.numpy(),
        "Y": Yf.numpy(),
        "best_so_far": torch.cummax(Yf, dim=0).values.numpy(),
        "lengthscale": np.asarray(lengthscale).squeeze(),   # (iteracje,) albo (iteracje, d)
        "times": np.asarray(times),
        "model": model if budget > n_init else None,          # ostatni GP (do gp_peak)
    }


# ---------------------------------------------------------------- test na funkcji testowej
if __name__ == "__main__":
    # kandydaci: spirala Fibonacciego na sferze, ~0.7° odstępu
    N = int(np.ceil(4 * np.pi / np.deg2rad(0.7) ** 2))
    i = np.arange(N) + 0.5
    z = 1 - 2 * i / N
    az = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    cand = np.column_stack([r * np.cos(az), r * np.sin(az), z])

    # wąski pik wokół n0: szerokość ~ 1/sqrt(kappa) rad
    n0 = np.array([0.3, -0.5, 0.8]); n0 /= np.linalg.norm(n0)
    kappa = 1.0 / np.deg2rad(5.0) ** 2           # pik o szerokości ~5°
    f = lambda n: np.exp(kappa * (n @ n0 - 1.0))

    res = run_bo(f, cand, n_init=20, budget=120, seed=0)
    best = cand[res["idx"][np.argmax(res["Y"])]]
    ang = np.rad2deg(np.arccos(np.clip(best @ n0, -1, 1)))
    print(f"kandydatów: {N}, najlepsze f = {res['Y'].max():.4f}, odległość od n0 = {ang:.2f}°")
    print("best_so_far co 20 ewaluacji:", np.round(res["best_so_far"][19::20], 3))
    print(f"skala długości (ost.): {res['lengthscale'][-1]:.3f}, "
          f"średni czas iteracji: {res['times'].mean():.2f} s")