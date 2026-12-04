"""
state1_bez_gp.py — stan `state_1.npz` dla notebooków real_2..4 BEZ GP przestrzennego.

Powtarza z `real_1` tylko część niezależną od GP: kontrola jakości, reszty względem profilu wspólnego,
PCA reszt i klasy k-średnich (sekcje 1–2). Pola zależne od GP (`mu`, `sd`, `f_gp`, `frac_gp`, `alpha_s`,
parametry GP) zapisuje jako NaN. Używać dla dużych map (np. KTN_014 bez binningu 372×372), na których
dokładny GP nie mieści się w pamięci. real_2 sam pomija wtedy komórki GP (RUN_GP = False).

Użycie (z korzenia repo):  REAL_DATASET=KTN_014_full python scripts/state1_bez_gp.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import real_config as RC
import real_data as rd

os.chdir(RC.RUN_DIR)
t0 = time.perf_counter()
Y, omega, raw = rd.load_stack(RC.TIF, RC.OMEGA_STEP)
H, W, NW = Y.shape
valid = rd.valid_mask(raw)
q = rd.quality_maps(Y, valid)
clean, thr = rd.clean_pixels(q)
print(f"{RC.DATASET}: stos {raw.shape}, czyste piksele {clean.sum()} / {H * W} (próg r_median = {thr:.4f})", flush=True)

Rres, common = rd.residuals_vs_common(Y, valid, n_bg_harm=RC.RESID_BG_HARM)
sc, comp, ex = rd.residual_pca(Rres, clean, n_comp=8)
del Rres
labs = {k: rd.cluster_map(sc, clean, k=k, n_use=4, seed=RC.SEED) for k in (2, 3, 4)}
labK = labs[RC.K_CLUSTERS]
cprof, ccnt = rd.class_profiles(Y, valid, labK)
print("udział wariancji reszt PC1..8:", np.round(ex, 3), " liczności klas:", ccnt.tolist(), flush=True)

nan_map = np.full(H * W, np.nan)
RC.save_state(1, gp_pc1_params=np.array(dict(alpha_deg=np.nan, l_par=np.nan, l_perp=np.nan, note="bez GP"), dtype=object),
              clean=clean, thr=thr, common=common, sc=sc, comp=comp, ex=ex, labs2=labs[2], labs3=labs[3],
              labs4=labs[4], labK=labK, cprof=cprof, ccnt=ccnt, mu=nan_map, sd=nan_map, alpha_s=np.nan,
              f_raw=np.full((H, W), np.nan), f_gp=np.full((H, W), np.nan), frac_gp=np.full((H, W), np.nan))
print(f"gotowe w {time.perf_counter() - t0:.0f} s")
