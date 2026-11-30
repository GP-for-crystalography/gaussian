"""Jednorazowy podział notebooks/real_data.ipynb na notebooks/real_1..4_*.ipynb (bez wyników).

Użycie: python scripts/split_real_data.py   (czyta real_data.ipynb, jeśli istnieje; inaczej git show HEAD:...)
Treść komórek jest przenoszona bez zmian poza: wspólnym nagłówkiem (real_config), wczytaniem stanu
z poprzedniego notebooka, krokiem ω w ConeModel, n_jobs w fit_map_variants i funkcjami z real_helpers.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_NB = ROOT / "notebooks" / "real_data.ipynb"
if SRC_NB.exists():
    old = json.loads(SRC_NB.read_text())
else:
    old = json.loads(subprocess.check_output(["git", "show", "HEAD:notebooks/real_data.ipynb"], cwd=ROOT))
OC = ["".join(c["source"]) for c in old["cells"]]
OT = [c["cell_type"] for c in old["cells"]]


def cell(kind, src):
    c = dict(cell_type=kind, metadata={}, source=src.strip("\n"))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def take(i, *repl):
    s = OC[i]
    for a, b in repl:
        assert a in s, (i, a[:60])
        s = s.replace(a, b)
    return cell(OT[i], s)


SETUP = r'''
%load_ext autoreload
%autoreload 2
%matplotlib inline
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "paths.py").exists())
sys.path.insert(0, str(ROOT / "src"))
import paths
import echord_cone as ec, orient_fit as of, calibration as cal, real_data as rd
import spatial_gp as sg, domain_tests as dt, real_helpers as rh
import real_config as RC
from real_config import *        # DATASET, TIF, OMEGA_STEP, THETA0, SENSE, INVERT, N_BG_HARM, BAND, ... (src/real_config.py)
os.chdir(RC.RUN_DIR)             # wszystkie pliki pośrednie: results/real/<DATASET>/

plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})
VARIANTS = of.pseudo_variants()
D4, O24 = of.d4_ops(), of.cubic_ops()
print(f"DATASET = {DATASET}: {Path(TIF).name}, krok ω = {OMEGA_STEP}°, θ0 = {THETA0}°;  wyniki: {RC.RUN_DIR}")
'''

LOAD_DATA = r'''
Y, omega, raw = rd.load_stack(TIF, OMEGA_STEP)
H, W, NW = Y.shape
valid = rd.valid_mask(raw)
XY = sg.grid_coords(H, W)
S1 = RC.load_state(1)
clean, common, sc, labK, cprof = S1["clean"], S1["common"], S1["sc"], S1["labK"], S1["cprof"]
mu = S1["mu"]                                    # średnia GP na PC1 (real_1, sekcja 3), (H*W,)
gp_pc1 = SimpleNamespace(params=S1["gp_pc1_params"])   # tylko parametry (α, l_par, l_perp, ...)
z = rh.zunit
print(f"stos {raw.shape}, czyste piksele {clean.sum()} / {H * W}")
'''

LOAD_MODEL = r'''
S2 = RC.load_state(2)
th_hat, sg_hat = float(S2["th_hat"]), float(S2["sg_hat"])
g_ref, G_refs, ref_profiles = S2["g_ref"], S2["G_refs"], S2["ref_profiles"]
ref_names = [str(s) for s in S2["ref_names"]]
mp = ec.MasterPattern(MASTER)
model = of.ConeModel(mp, th_hat, INVERT, sigma_conv_deg=sg_hat, omega_step=OMEGA_STEP)
print(f"θ̂ = {th_hat:.3f}°, σ̂_conv = {sg_hat:.2f}°, g_ref (Bunge) = {np.round(of.euler_from_matrix(g_ref)[0], 2)}")
'''

HELPERS = r'''
BANDS_DIAG = rh.BANDS_DIAG
unit = rh.unit
lblV = [f"V{v}" for v in range(len(VARIANTS))]
variant_vs_class = lambda spec: rh.variant_vs_class(model, g_ref, cprof, spec, VARIANTS, SENSE)
coherence_table = rh.coherence_table
class_pairs = rh.class_pairs
'''


def write(name, cells):
    nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"},
                                      "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:02d}"
        lines = c["source"].split("\n")
        c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    (ROOT / "notebooks" / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    print("zapisano", name, len(cells), "komórek")


# ---------------------------------------------------------------- real_1
nb1 = [cell("markdown", r'''
# real_1. Jakość danych i domeny bez modelu

Pierwsza część analizy danych rzeczywistych (dawniej `real_data.ipynb`, sekcje 0–3 i 2b–2e). Wszystko, co da się
powiedzieć **bez mastera**: jakość pomiaru, struktura domen z samych profili (reszty względem profilu wspólnego, PCA,
klasteryzacja), GP przestrzenny na PC1 (kierunek i szerokość pasków), struktura pasków i przesunięcia klatek.

Ciąg dalszy: `real_2` (model, kalibracja, mapa orientacji) → `real_3` (diagnostyka, pasmo, wspólne pole GP)
→ `real_4` (testy hipotez o paskach). Zbiór danych i parametry: **`src/real_config.py`** (wspólne dla wszystkich
czterech); wyniki w `results/real/<DATASET>/`, stan dla kolejnych notebooków w `state_1.npz`.

**Uwaga o konwencjach:** sense i invert są niewyznaczalne z profili (lustra 4mm) — ustalone umownie; orientacje
bezwzględne trzeba przeliczyć do konwencji metody słownikowej. φ0 = 0: błąd φ0 siedzi w φ1.
'''), cell("code", SETUP)]
nb1 += [take(i) for i in range(4, 7)]
nb1 += [take(7, ("Rres, common = rd.residuals_vs_common(Y, valid)",
                 "Rres, common = rd.residuals_vs_common(Y, valid, n_bg_harm=RESID_BG_HARM)   # tło: real_config"))]
nb1 += [take(i) for i in range(8, 22)]
nb1 += [take(22, ("Rc, _ = rd.residuals_vs_common(Yc, vc)",
                  "Rc, _ = rd.residuals_vs_common(Yc, vc, n_bg_harm=RESID_BG_HARM)"))]
nb1 += [take(i) for i in range(23, 25)]
nb1 += [cell("markdown", "## Zapis stanu dla real_2..4"), cell("code", r'''
# z GP zapisujemy tylko parametry i średnią: pełny obiekt trzyma Cholesky'ego N×N (dla 16 tys. pikseli ~2 GB)
RC.save_state(1, gp_pc1_params=np.array(gp_pc1.params, dtype=object), clean=clean, thr=thr, common=common, sc=sc, comp=comp, ex=ex, labs2=labs[2], labs3=labs[3],
              labs4=labs[4], labK=labK, cprof=cprof, ccnt=ccnt, mu=mu, sd=sd, alpha_s=alpha_s,
              f_raw=f_raw, f_gp=f_gp, frac_gp=frac_gp)
''')]
write("real_1_jakosc_i_domeny_bez_modelu.ipynb", nb1)

# ---------------------------------------------------------------- real_2
nb2 = [cell("markdown", r'''
# real_2. Model: orientacja odniesienia, kalibracja θ i σ_conv, mapa orientacji, GP na wynikach

Dawniej `real_data.ipynb`, sekcje 4–10. Wymaga `real_1` (stan `state_1.npz`).
Orientacja odniesienia z profilu wspólnego i średnich profili klas (bank + FFT + 6 wariantów), kalibracja θ i
rozmycia wiązki bez etykiet, dopasowanie całej mapy w trybie referencyjnym (6 wariantów V·g_ref na piksel, punkt
kontrolny, `N_JOBS` procesów), GP przestrzenny na polu obrotu sieci i dowodzie o wariancie.
'''), cell("code", SETUP), cell("code", LOAD_DATA)]
nb2 += [take(25),
        take(26, ("fit0 = of.ConeModel(mp, THETA0, INVERT)",
                  "fit0 = of.ConeModel(mp, THETA0, INVERT, omega_step=OMEGA_STEP)"))]
nb2 += [take(i) for i in range(27, 33)]
nb2 += [take(33, ("model = of.ConeModel(mp, th_hat, INVERT, sigma_conv_deg=sg_hat)",
                  "model = of.ConeModel(mp, th_hat, INVERT, sigma_conv_deg=sg_hat, omega_step=OMEGA_STEP)")),
        take(34),
        take(35, ("variants=VARIANTS, checkpoint=CHECKPOINT, every=200)",
                  "variants=VARIANTS, checkpoint=CHECKPOINT, every=200, n_jobs=N_JOBS)"))]
nb2 += [take(i) for i in range(36, 46)]
nb2 += [cell("markdown", "## Zapis stanu dla real_3..4"), cell("code", r'''
RC.save_state(2, th_hat=th_hat, sg_hat=sg_hat, g_ref0=g_ref0, g_ref=g_ref, G_refs=G_refs,
              ref_profiles=ref_profiles, ref_names=np.array(ref_names), checkpoint=CHECKPOINT, cal_pix=cal_pix)
''')]
write("real_2_kalibracja_i_mapa_orientacji.ipynb", nb2)

# ---------------------------------------------------------------- real_3
nb3 = [cell("markdown", r'''
# real_3. Diagnostyka modelu, dopasowanie w paśmie harmonik, wspólne pole ukryte GP

Dawniej `real_data.ipynb`, sekcje 11–13. Wymaga `real_1` i `real_2` (stan, punkt kontrolny mapy).
* **11** — podobieństwo wariantów vs różnice klas, zgodność model–pomiar w pasmach harmonik, obrót sieci w poprzek pasków,
* **12** — dopasowanie tylko w paśmie `BAND` (domyślnie 21–60) i powtórzenie testów: klasy, θ dla klas, mapa wariantów,
* **13** — GP z jednym wspólnym polem ukrytym dla PC1 i składowych obrotu sieci.
'''), cell("code", SETUP), cell("code", LOAD_DATA), cell("code", LOAD_MODEL + r'''
CHECKPOINT = str(S2["checkpoint"])
fitmap = dict(np.load(CHECKPOINT))               # mapa w pełnym widmie (real_2, sekcja 8)
dec = rd.variant_decision(fitmap)
best, okp = dec["best"], dec["ok"]
pix = np.flatnonzero(clean.ravel())
''')]
c48 = OC[48]
i0, i1 = c48.index("BANDS_DIAG = "), c48.index("Zs, Zc, simV, measC = ")
nb3 += [take(47), cell("code", HELPERS.strip("\n") + "\n\n\n" + c48[i1:])]
c49 = OC[49]
j0, j1 = c49.index("a_str = "), c49.index("m_ok = ")
nb3 += [cell("code", c49[:j0] + 'u_perp = rh.stripe_coordinate(XY, gp_pc1.params["alpha_deg"])   # w poprzek pasków [px]\n'
             'cross_profile = lambda V, m, **kw: rh.cross_profile(V, m, u_perp, **kw)\n\n' + c49[j1:])]
nb3 += [take(50), take(51, ("BAND = [(21, 60)]\n", "# BAND — z src/real_config.py (domyślnie [(21, 60)])\n"))]
nb3 += [take(i) for i in range(52, 56)]
nb3 += [take(56, ("variants=VARIANTS, checkpoint=CHECKPOINT_B, every=200)",
                  "variants=VARIANTS, checkpoint=CHECKPOINT_B, every=200, n_jobs=N_JOBS)"))]
nb3 += [take(57), take(58, ("pc1_gp_mu, _ = gp_pc1.predict(XY)", "pc1_gp_mu = mu"))]
nb3 += [take(i) for i in range(59, 64)]
nb3 += [cell("markdown", "## Zapis stanu dla real_4"), cell("code", r'''
RC.save_state(3, N_EFF=N_EFF, VB=VB, G_m=G_m, frac_pc1=frac_pc1, rot_b=rot_b, rot_bd=rot_bd, bend=bend, cov_b=cov_b,
              ok_rb=ok_rb, okb=okb, u_perp=u_perp, u_blk=u_blk, mid=mid, prof_pc1=prof_pc1, simV_b=simV_b,
              checkpoint_b=CHECKPOINT_B)
''')]
write("real_3_diagnostyka_pasmo_wspolne_pole.ipynb", nb3)

# ---------------------------------------------------------------- real_4
nb4 = [take(64, ("# Część 3: czym są paski? Testy hipotez na grupach pikseli (sekcje 14–20)",
                 "# real_4. Czym są paski? Testy hipotez na grupach pikseli (sekcje 14–20)\n\n"
                 "Dawniej `real_data.ipynb`, część 3. Wymaga `real_1`, `real_2` i `real_3`.")),
       cell("code", SETUP), cell("code", LOAD_DATA), cell("code", LOAD_MODEL + r'''
S3 = RC.load_state(3)
N_EFF, VB = int(S3["N_EFF"]), int(S3["VB"])
G_m, frac_pc1, rot_bd, bend = S3["G_m"], S3["frac_pc1"], S3["rot_bd"], S3["bend"]
ok_rb, okb, u_blk, simV_b = S3["ok_rb"], S3["okb"], S3["u_blk"], S3["simV_b"]
mid, prof_pc1 = S3["mid"], S3["prof_pc1"]
fitmap_b = dict(np.load(str(S3["checkpoint_b"])))     # mapa w paśmie (real_3, sekcja 12c)
dec_b = rd.variant_decision(fitmap_b, n_eff=N_EFF)
''' + "\n" + HELPERS)]
nb4 += [take(i) for i in range(65, 87)]
write("real_4_testy_hipotez_paski.ipynb", nb4)
