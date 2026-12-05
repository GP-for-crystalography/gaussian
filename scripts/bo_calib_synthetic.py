"""
Test syntetyczny wspólnej kalibracji (theta, sigma_conv): mapa siatki vs BO vs kalibracja sekwencyjna.

Profile P losowych orientacji liczone przy znanych (THETA_TRUE, SIGMA_TRUE) z szumem SNR,
orientacje startowe = prawdziwe zaburzone o ~0.3°. Wyniki -> results/bo_calib_synthetic.npz.

Uruchomienie z katalogu repo:  python scripts/bo_calib_synthetic.py [--master PLIK.h5]
Bez --master używany jest syntetyczny master (synthetic_master.py).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
from scipy.spatial.transform import Rotation         # noqa: E402

import calibration as cal                            # noqa: E402
import echord_cone as ec                             # noqa: E402
import orient_fit as of                              # noqa: E402
import synthetic_master as sm                        # noqa: E402
from bo.bo_loop import run_bo                        # noqa: E402
from bo.calib_objective import CalibObjective, grid_map, quad_peak, gp_peak  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--master", default=None)
ap.add_argument("--theta", type=float, default=40.5)
ap.add_argument("--sigma", type=float, default=0.28)
ap.add_argument("--pixels", type=int, default=20)
ap.add_argument("--snr", type=float, default=10.0)
ap.add_argument("--budget", type=int, default=30)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default=str(ROOT / "results" / "bo_calib_synthetic.npz"))
a = ap.parse_args()

BOUNDS = ((a.theta - 0.5, a.theta + 0.5), (0.0, 0.6))
SENSE, NBG = -1, 3

# ---------------------------------------------------------------- dane syntetyczne
if a.master is None:
    a.master = str(Path(a.out).with_name("synthetic_master_npx200.h5"))
    Path(a.master).parent.mkdir(parents=True, exist_ok=True)
    if not Path(a.master).exists():
        sm.write_synthetic_master(a.master, npx=200)
mp = ec.MasterPattern(a.master)

rng = np.random.default_rng(0)
G = of.random_orientations(a.pixels, seed=3)
Y = of.ConeModel(mp, a.theta, False, sigma_conv_deg=a.sigma).profiles(G, 0.0, SENSE)
Y = Y + rng.normal(0, 1, Y.shape) * Y.std(1, keepdims=True) / a.snr
dR = Rotation.from_rotvec(rng.normal(0, np.deg2rad(0.3), (a.pixels, 3))).as_matrix()
G0 = np.einsum("pij,pjk->pik", G, dR)
print(f"prawda: theta = {a.theta}, sigma = {a.sigma}; P = {a.pixels}, SNR = {a.snr}")

# ---------------------------------------------------------------- 1. mapa odniesienia
obj = CalibObjective(mp, Y, G0, BOUNDS, sense=SENSE, n_bg_harm=NBG)
t0 = time.perf_counter()
th_g, sg_g, S_g = grid_map(obj, n_theta=13, n_sigma=9)
t_grid = time.perf_counter() - t0
qp = quad_peak(th_g, sg_g, S_g)
print(f"[siatka 13x9] {obj.n_calls} wywołań, {t_grid:.0f} s: theta = {qp['theta_hat']:.4f}, "
      f"sigma = {qp['sigma_hat']:.4f}, corr = {qp['corr']:.3f}")
if qp["cov"] is not None:
    print(f"   odch. z krzywizny: theta {np.sqrt(qp['cov'][0, 0]):.4f}, "
          f"sigma {np.sqrt(qp['cov'][1, 1]):.4f}")

# ---------------------------------------------------------------- 2. kalibracja sekwencyjna (obecna)
t0 = time.perf_counter()
th_seq, scan_th = cal.calibrate_theta(mp, Y, G0, a.theta, sense=SENSE, n_bg_harm=NBG,
                                      verbose=False)
n_seq_th = len(scan_th["thetas"])
G_th = scan_th["G"][np.argmin(abs(scan_th["thetas"] - th_seq))]
sigmas = np.arange(0.0, 0.601, 0.05)
scan_sg = cal.sigma_scan(mp, Y, G_th, th_seq, sigmas, sense=SENSE, n_bg_harm=NBG, verbose=False)
sg_seq = cal.peak(sigmas, scan_sg["Lbest"].sum(1))
t_seq = time.perf_counter() - t0
n_seq = n_seq_th + len(sigmas)
print(f"[sekwencyjnie] {n_seq} wywołań, {t_seq:.0f} s: theta = {th_seq:.4f}, sigma = {sg_seq:.4f}")

# ---------------------------------------------------------------- 3. BO
u = np.linspace(0, 1, 41)
cand = np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)     # siatka 41x41
init = [np.argmin(((cand - p) ** 2).sum(1))                               # 3x3 bez środka
        for p in [(0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.1, 0.5), (0.9, 0.5),
                  (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)]]
bo_runs = []
for seed in range(a.seeds):
    objb = CalibObjective(mp, Y, G0, BOUNDS, sense=SENSE, n_bg_harm=NBG)
    # ziarno 0: deterministyczny start z siatki; kolejne: losowy start (8 punktów)
    res = run_bo(objb, cand, n_init=8, budget=a.budget, seed=seed, noise=None, ard=True,
                 init_idx=init if seed == 0 else None)
    th_b, sg_b = gp_peak(res["model"], objb)
    # po ilu wywołaniach maksimum średniej GP jest blisko maksimum siatki
    print(f"[BO seed {seed}] {objb.n_calls} wywołań, {objb.time_total:.0f} s: "
          f"theta = {th_b:.4f}, sigma = {sg_b:.4f}, "
          f"l = {np.round(res['lengthscale'][-1], 3)}")
    bo_runs.append(dict(theta=th_b, sigma=sg_b, X=objb.to_physical(res["X"]), Y=res["Y"],
                        t=objb.time_total))

np.savez(a.out, theta_true=a.theta, sigma_true=a.sigma, th_g=th_g, sg_g=sg_g, S_g=S_g,
         grid_theta=qp["theta_hat"], grid_sigma=qp["sigma_hat"], grid_corr=qp["corr"],
         grid_cov=qp["cov"] if qp["cov"] is not None else np.full((2, 2), np.nan),
         seq_theta=th_seq, seq_sigma=sg_seq, n_seq=n_seq, t_seq=t_seq, t_grid=t_grid,
         bo_theta=[r["theta"] for r in bo_runs], bo_sigma=[r["sigma"] for r in bo_runs],
         bo_X=np.array([r["X"] for r in bo_runs]), bo_Y=np.array([r["Y"] for r in bo_runs]),
         bo_t=[r["t"] for r in bo_runs])
print("zapisano", a.out)
