"""Generuje notebooks/05_pseudosymetria_psi_i_fft.ipynb (bez wyników). Użycie: python scripts/build_nb05.py notebooks/05_pseudosymetria_psi_i_fft.ipynb"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=s.strip("\n")))


# =====================================================================================
md(r"""
# 05. Moc rozróżniania pseudosymetrii w zależności od kąta + klasteryzacja po widmie Fouriera

Punkty z `docs/notatki/todo.md`:
1. *„zobaczyć jak zmienia się rozpoznawanie / różnica między pseudosymetriami w zależności od kąta ψ”*,
2. *„charakterystyki częstotliwościowe dla pseudosymetrii porównać ze sobą”*,
3. *„klasteryzacja po widmie fourierowskim”* — na danych rzeczywistych.

**Część A (symulacja, master KTN_014)**: 6 wariantów V_j·g_ref (3 osie c × 2 polarności). Pytamy, *gdzie* w profilu
(kąt ψ wzdłuż stożka, ψ = ω − φ1 przy φ0 = 0, sense = +1), *w jakich harmonikach*, przy *jakim pochyleniu θ*
i dla *jakiej orientacji* da się je odróżnić.

Miara (szum gaussowski i.i.d., σ; SNR = std profilu / σ — tak samo jak SNR z sąsiadów w `real_data.quality_maps`):
* ΔRSS_ij = RSS hipotezy *i* dopasowanej do niezaszumionych danych z wariantu *j* (gain, offset, harmoniki tła 0..3 wolne),
* **separacja s_ij = √ΔRSS_ij / σ** — różnica log-wiarygodności = s²/2; dla dwóch hipotez P(pomyłki) ≈ Φ(−s/2).
  s ≥ 4 ⇒ pomyłka w parze ≲ 2%. „**SNR potrzebny**” = 4 / s(SNR = 1).
* trzy poziomy swobody hipotezy konkurencyjnej: **ustalona orientacja** → **linearyzacja** (jakobian J, małe obroty)
  → **refine + J** (pełne dopasowanie orientacji `orient_fit.refine`, czyli to, co robi algorytm),
* skuteczność = Monte Carlo: wybór wariantu o najmniejszym RSS spośród 6.

**Część B (dane)**: cechy z FFT profilu każdego piksela (amplituda, faza względem profilu wspólnego, reszta zespolona,
moc w pasmach) → PCA → GMM; porównanie z dotychczasową klasteryzacją reszt w dziedzinie ω (`real_data.ipynb`).

Kod: `src/variant_power.py`, `src/fourier_features.py` (testy: `tests/test_variant_power.py`).
""")

code(r"""
%matplotlib inline
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from matplotlib.colors import LogNorm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "paths.py").exists())
sys.path.insert(0, str(ROOT / "src"))
import paths
import echord_cone as ec, orient_fit as of, real_data as rd
import variant_power as vp, fourier_features as ff

OUT = paths.RESULTS
plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})

# --- część A: geometria i model (KTN_014) ---------------------------------------------
TIF_A, OMEGA_STEP = paths.TIF_BIN, 2.0
SENSE, INVERT, NBG = +1, False, 3          # harmoniki tła 0..3 wolne na pełnym obrocie (jak w real_data)
NB_WIN = 0                                 # w oknie ψ tylko offset (tło znane z pełnego obrotu)
THETA_FALLBACK = 40.5                      # gdy brak results/ref.npz (notebook 00)
EULER_START = (359.0, 93.0, 1.6)           # CONTEXT §5: orientacja odniesienia przy θ = 40°
SNR_MAIN = 3.0                             # SNR do Monte Carlo
SNR_PIXEL = 12.0                           # SNR pojedynczego piksela KTN_014 (bin 6×6)
WIDTHS_DEG = [20, 30, 40, 60, 90, 120, 180]
N_TRIALS = 400
# zgodność model–pomiar w pasmach harmonik (CONTEXT §5) — do przeliczenia na „SNR modelu”
# (pasmo 1–5, r = 0.96, pominięte: harmoniki 0..3 są tłem, reszta to 4 stopnie swobody)
BAND_R = {(6, 10): 0.60, (11, 20): 0.44, (21, 40): 0.81, (41, 60): 0.68, (61, 90): 0.12}
DELTA_PIX = np.array([0.023, -0.027, 0.080])   # obrót paski − matryca z pikseli [deg] (CONTEXT §5b)

# --- część B: dane do klasteryzacji -----------------------------------------------------
DATASETS = {
    "KTN_014 (bin 6×6)": dict(tif=paths.TIF_BIN, step=2.0, bin=1, detrend=10.0),
    "KTN_015 (mediana 2×2)": dict(tif=paths.TIF_015, step=1.0, bin=2, detrend=20.0),
}
K_SHOW = 3                                 # liczba klastrów na mapach
SEED = 0
""")

# ------------------------------------------------------------------------------------
md(r"""
## 0. Model i orientacja odniesienia

Jeśli jest `results/ref.npz` (notebook 00), bierzemy θ̂, σ̂_conv i g_ref stamtąd. Inaczej: θ = 40.5°, start z orientacji
z CONTEXT i 6× `refine` na profilu wspólnym (pełne widmo, harmoniki 0..3 usunięte) — jak w notebooku 00, sekcja 5.
""")
code(r"""
mp = ec.MasterPattern(str(paths.MASTER))
VAR = of.pseudo_variants()
Y14, omega, raw14 = rd.load_stack(str(TIF_A), OMEGA_STEP)
valid14 = rd.valid_mask(raw14)
_, common14 = rd.residuals_vs_common(Y14, valid14)
NW = len(omega)

ref_file = OUT / "ref.npz"
if ref_file.exists():
    r_ = np.load(ref_file)
    TH, SG, g_ref, src = float(r_["th_hat"]), float(r_["sg_hat"]), r_["g_ref"], "results/ref.npz"
    model = of.ConeModel(mp, TH, INVERT, sigma_conv_deg=SG)
else:
    TH, SG, src = THETA_FALLBACK, 0.0, "refine od orientacji z CONTEXT"
    model = of.ConeModel(mp, TH, INVERT, sigma_conv_deg=SG)
    Gv, Rv = of.variant_scores(model, common14, ec.bunge_to_matrix(np.array([EULER_START]))[0],
                               VAR, 0.0, SENSE, None, NBG)
    g_ref = Gv[np.argmax(Rv)]
G = np.einsum("vij,jk->vik", VAR, g_ref)           # 6 wariantów, G[0] = g_ref
LAB = vp.variant_labels(G)
PAIRS = vp.pair_types(G)
phi1_ref = of.euler_from_matrix(g_ref)[0, 0]
psi = (omega - phi1_ref) % 360                     # ψ wariantu odniesienia (φ0 = 0, sense = +1)
r_ref = of.cost_r(model, common14, G, 0.0, SENSE, None, NBG)
print(f"źródło: {src};  θ = {TH:.3f}°, σ_conv = {SG:.3f}°")
print("g_ref (Bunge):", np.round(of.euler_from_matrix(g_ref)[0], 2), "  ψ = ω − %.1f°" % phi1_ref)
print("r(model, profil wspólny) dla wariantów:", dict(zip(LAB, np.round(r_ref, 4))))
print("pary 180° (polarność):", [(LAB[i], LAB[j]) for i, j, t in PAIRS if t == "180°"])
""")

# ------------------------------------------------------------------------------------
md(r"""
## A1. Gdzie wzdłuż ψ leży różnica wariantów

Reszta r_ij(ω) = część profilu wariantu *j*, której hipoteza *i* nie umie odtworzyć (po gainie, tle i — w trybie
„refine + J” — po dopasowaniu własnej orientacji). r_ij(ω)² to udział klatki ω w ΔRSS_ij, więc wykres r² w funkcji ψ
mówi, **które fragmenty obrotu niosą informację o wariancie**.
""")
code(r"""
t0 = time.time()
P, J = vp.profiles_and_jac(model, G)
T_full, steps_full = vp.fitted_templates(model, G, P, n_bg=NBG)
MODES = {"ustalona orientacja": dict(), "linearyzacja (J)": dict(J=J), "refine + J": dict(J=J, T=T_full)}
E = np.mean(np.sum((P - P.mean(1, keepdims=True)) ** 2, 1))      # energia profilu (bez średniej)
rows = []
for i, j, t in PAIRS:
    row = dict(para=f"{LAB[i]} | {LAB[j]}", typ=t, obrót_refine_deg=max(steps_full[i, j], steps_full[j, i]))
    for name, kw in MODES.items():
        D = vp.delta_rss(P, n_bg=NBG, **kw)
        row[f"ΔRSS/E [{name}]"] = min(D[i, j], D[j, i]) / E
    rows.append(row)
tab_pairs = pd.DataFrame(rows)
for name, kw in MODES.items():
    S1 = vp.separation(P, 1.0, n_bg=NBG, **kw)
    print(f"{name:22s} s_min(SNR=1) = {vp.summarize_sep(S1, PAIRS)}")
display(tab_pairs.style.format(precision=4).background_gradient(subset=[c for c in tab_pairs if "refine + J" in c]))
print(f"({time.time() - t0:.1f} s)  ΔRSS/E ≈ 1 − r² między wariantem a najlepszym dopasowaniem konkurenta")
""")
code(r"""
Rr = vp.residual_profiles(P, J, NBG, T=T_full)          # (6, 6, n): hipoteza i, prawda j
Rr2 = Rr ** 2 / np.mean(np.std(P, 1)) ** 2               # jednostki: σ² przy SNR = 1
typ_mask = {t: np.array([[(min(i, j), max(i, j), t) in PAIRS for j in range(6)] for i in range(6)])
            for t in ("180°", "90°")}
fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
Z = of.highpass(P, NBG); Z = Z / Z.std(1, keepdims=True)
for j in range(6):
    ax[0].plot(omega, Z[j], lw=0.8, label=LAB[j])
ax[0].set_ylabel("profil (z, bez harmonik 0..3)"); ax[0].legend(ncol=6, fontsize=8)
for i, j, t in PAIRS:
    if t == "180°":
        ax[1].plot(omega, Rr[i, j] / np.std(P[j]), lw=0.8, label=f"r[{LAB[i]} ← {LAB[j]}]")
ax[1].set_ylabel("reszta / std profilu"); ax[1].legend(fontsize=8); ax[1].set_title("pary 180° (polarność), refine + J")
from scipy.ndimage import uniform_filter1d
for t, c in (("180°", "tab:red"), ("90°", "tab:blue")):
    m_ = typ_mask[t] | typ_mask[t].T
    loc = Rr2[m_].mean(0)
    ax[2].plot(omega, loc, color=c, lw=0.5, alpha=0.4)
    ax[2].plot(omega, uniform_filter1d(loc, 5, mode="wrap"), color=c, lw=1.8, label=f"pary {t} (średnia, wygładz. 10°)")
ax[2].set_ylabel("udział klatki w ΔRSS\n[σ² przy SNR=1]"); ax[2].set_xlabel("ω [°]"); ax[2].legend()
phi1_s = (phi1_ref + 180) % 360 - 180                 # φ1 w (−180, 180] -> oś ψ liniowa
sec = ax[0].secondary_xaxis("top", functions=(lambda w: w - phi1_s, lambda p: p + phi1_s))
sec.set_xlabel("ψ = ω − φ1 (mod 360) [°]")
plt.tight_layout(); plt.show()

loc_all = Rr2[typ_mask["180°"] | typ_mask["180°"].T | typ_mask["90°"] | typ_mask["90°"].T].mean(0)
cum = np.cumsum(np.sort(loc_all)[::-1]) / loc_all.sum()
print(f"połowa informacji o wariancie siedzi w {np.searchsorted(cum, 0.5) + 1} z {NW} klatek "
      f"({(np.searchsorted(cum, 0.5) + 1) / NW:.0%}), 80% w {(np.searchsorted(cum, 0.8) + 1) / NW:.0%} klatek")
""")
md(r"""
Ta sama informacja na masterze: ścieżka stożka wariantu odniesienia w układzie kryształu (rzut Lamberta),
kolor = udział klatki w rozróżnianiu (średnia po wszystkich parach). Miejsca jasne to przecięcia pasm Kikuchiego,
w których rozszczepienie tetragonalne / łamanie prawa Friedla jest widoczne.
""")
code(r"""
dc = mp.cone_path_crystal(g_ref[None], TH, OMEGA_STEP, rep="matrix", invert=INVERT)
dc /= np.linalg.norm(dc, axis=1, keepdims=True)
xy = ec.sphere_to_lambert(dc); north = dc[:, 2] >= 0
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
for a_, img, m_, t in ((ax[0], mp.NH, north, "półkula N"), (ax[1], mp.SH, ~north, "półkula S")):
    a_.imshow(img, origin="lower", extent=(-1, 1, -1, 1), cmap="gray")
    if m_.any():
        sc_ = a_.scatter(xy[m_, 0], xy[m_, 1], c=loc_all[m_], s=14, cmap="inferno",
                         vmin=0, vmax=np.percentile(loc_all, 99))
    a_.set_title(t)
plt.colorbar(sc_, ax=ax, label="udział klatki w ΔRSS"); plt.show()
""")

# ------------------------------------------------------------------------------------
md(r"""
## A2. Moc przewidywania w oknie ψ (fragment obrotu)

W oknie zostawiamy tylko offset i gain (`NB_WIN = 0`): tło (harmoniki 0..3) i tak wyznacza się z pełnego obrotu,
a dopasowywanie 7 funkcji tła do 10–20 klatek zjadłoby cały sygnał.
Dla okna o szerokości *w* i środku ω_c liczymy s_min = najmniejszą separację spośród 15 par (tryb linearyzacji —
analitycznie, szybko) i przeliczamy na **SNR potrzebny do odróżnienia wszystkich par** (s_min = 4). Potem Monte Carlo
skuteczności przy SNR_MAIN i kontrola: czy pełny `refine` w oknie zjada więcej różnicy niż linearyzacja.
""")
code(r"""
t0 = time.time()
STEP_C = 2                                             # krok środka okna [klatki]
centers = omega[::STEP_C]
need = np.full((len(WIDTHS_DEG), len(centers)), np.nan)
need_t = {t: need.copy() for t in ("180°", "90°")}
for a, wd in enumerate(WIDTHS_DEG):
    wf = int(round(wd / OMEGA_STEP))
    for b, (c, m_) in enumerate(vp.windows(NW, wf, STEP_C)):
        s = vp.summarize_sep(vp.separation(P, 1.0, J, NB_WIN, window=m_), PAIRS)
        need[a, b] = 4.0 / max(s["wszystkie"], 1e-9)
        for t in need_t:
            need_t[t][a, b] = 4.0 / max(s[t], 1e-9)
print(f"({time.time() - t0:.1f} s)")
fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
for a_, (M_, t) in zip(ax, [(need, "wszystkie pary"), (need_t["180°"], "pary 180° (polarność)"),
                             (need_t["90°"], "pary 90° (oś c)")]):
    im = a_.pcolormesh(centers, WIDTHS_DEG, M_, cmap="viridis_r", norm=LogNorm(0.3, 30),
                       shading="nearest")
    cs = a_.contour(centers, WIDTHS_DEG, M_, levels=[SNR_MAIN, SNR_PIXEL], colors=["w", "r"], linewidths=1)
    a_.clabel(cs, fmt={SNR_MAIN: f"SNR {SNR_MAIN:g}", SNR_PIXEL: f"SNR {SNR_PIXEL:g}"}, fontsize=8)
    a_.set_ylabel("szerokość okna [°]"); a_.set_title(f"SNR potrzebny (s = 4) — {t}")
    plt.colorbar(im, ax=a_)
ax[-1].set_xlabel("środek okna ω_c [°]   (ψ_c = ω_c − %.1f°)" % phi1_ref)
plt.tight_layout(); plt.show()

summ = pd.DataFrame({
    "szerokość [°]": WIDTHS_DEG,
    "SNR potrzebny: najlepsze okno": need.min(1), "ω_c najlepsze [°]": centers[need.argmin(1)],
    "mediana": np.median(need, 1),
    "najgorsze okno": need.max(1), "ω_c najgorsze [°]": centers[need.argmax(1)],
    "max/min": need.max(1) / need.min(1)})
display(summ.style.format(precision=2))
""")
code(r"""
t0 = time.time()
W_MC = [30, 60, 90]
STEP_MC = 4
acc = {}
for wd in W_MC:
    wf = int(round(wd / OMEGA_STEP))
    acc[wd] = np.array([vp.mc_accuracy(P, SNR_MAIN, J, NB_WIN, window=m_, n_trials=N_TRIALS, seed=SEED)
                        for c, m_ in vp.windows(NW, wf, STEP_MC)])
# kontrola: pełny refine w oknie 60° (szablony pseudo-prawdziwe liczone osobno dla każdego okna)
wf = int(round(60 / OMEGA_STEP))
s_lin, s_ref, acc_ref = [], [], []
for c, m_ in vp.windows(NW, wf, STEP_MC):
    Tw, _ = vp.fitted_templates(model, G, P, window=m_, n_bg=NB_WIN)
    s_lin.append(vp.summarize_sep(vp.separation(P, 1.0, J, NB_WIN, window=m_), PAIRS)["wszystkie"])
    s_ref.append(vp.summarize_sep(vp.separation(P, 1.0, J, NB_WIN, window=m_, T=Tw), PAIRS)["wszystkie"])
    acc_ref.append(vp.mc_accuracy(P, SNR_MAIN, J, NB_WIN, window=m_, T=Tw, n_trials=N_TRIALS, seed=SEED))
print(f"({time.time() - t0:.1f} s)")
cm = omega[::STEP_MC]
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for wd in W_MC:
    ax[0].plot(cm, acc[wd], "-", lw=1.2, label=f"okno {wd}° (linearyzacja)")
ax[0].plot(cm, acc_ref, "k--", lw=1.2, label="okno 60° (refine w oknie)")
ax[0].axhline(1 / 6, color="gray", ls=":", lw=1); ax[0].set_ylim(0, 1.02)
ax[0].set_ylabel(f"skuteczność (SNR = {SNR_MAIN:g})"); ax[0].legend(fontsize=8)
ax[1].plot(cm, s_lin, label="linearyzacja"); ax[1].plot(cm, s_ref, label="refine w oknie")
ax[1].set_ylabel("s_min przy SNR = 1 (okno 60°)"); ax[1].set_xlabel("środek okna ω_c [°]"); ax[1].legend()
plt.tight_layout(); plt.show()
print("refine / linearyzacja (s_min, okno 60°): mediana %.3f, min %.3f"
      % (np.median(np.array(s_ref) / np.array(s_lin)), np.min(np.array(s_ref) / np.array(s_lin))))
""")

# ------------------------------------------------------------------------------------
md(r"""
## A3. Ile klatek: rzadszy krok ω vs krótszy wycinek

Przy tej samej liczbie klatek (ten sam czas pomiaru): czy lepiej mierzyć cały obrót rzadziej, czy gęsto wycinek?
Szum na klatkę stały (SNR = 1); s_min rośnie jak √(liczba klatek), jeśli informacja jest rozłożona równomiernie.
Rzadki pomiar pełnego obrotu: tło 0..3 dopasowywane; wycinek: tylko offset (jak w A2).
""")
code(r"""
rows = []
for k in (1, 2, 3, 4, 6, 9, 12):
    n_fr = NW // k
    m_sub = np.zeros(NW, bool); m_sub[::k] = True
    s_sub = vp.summarize_sep(vp.separation(P, 1.0, J, NBG, window=m_sub), PAIRS)["wszystkie"]
    s_win = [vp.summarize_sep(vp.separation(P, 1.0, J, NB_WIN, window=m_), PAIRS)["wszystkie"]
             for c, m_ in vp.windows(NW, n_fr, 6)] if n_fr < NW else [s_sub]
    rows.append(dict(klatek=n_fr, krok_deg=k * OMEGA_STEP, s_rzadko=s_sub, s_wycinek_najlepszy=max(s_win),
                     s_wycinek_mediana=np.median(s_win), SNR_potrz_rzadko=4 / s_sub,
                     SNR_potrz_wycinek_najl=4 / max(s_win)))
tab_sub = pd.DataFrame(rows)
display(tab_sub.style.format(precision=2))
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(tab_sub.klatek, tab_sub.s_rzadko, "o-", label="cały obrót, rzadziej")
ax.loglog(tab_sub.klatek, tab_sub.s_wycinek_najlepszy, "s-", label="gęsty wycinek (najlepszy)")
ax.loglog(tab_sub.klatek, tab_sub.s_wycinek_mediana, "s--", label="gęsty wycinek (mediana)")
ax.loglog(tab_sub.klatek, tab_sub.s_rzadko.iloc[0] * np.sqrt(tab_sub.klatek / NW), "k:", label="∝ √n")
ax.set_xlabel("liczba klatek"); ax.set_ylabel("s_min przy SNR = 1"); ax.legend(); ax.grid(alpha=0.3, which="both")
plt.show()
""")

# ------------------------------------------------------------------------------------
md(r"""
## A4. Charakterystyki częstotliwościowe pseudosymetrii

Widmo reszt r_ij (tryb refine + J) w harmonikach k (k cykli na 360° obrotu), osobno dla par 180° i 90°; dla porównania
widmo samego profilu i widmo zmiany profilu od obrotu sieci δ (paski − matryca z CONTEXT §5b).
Tło: pasma, w których model zgadza się z pomiarem (r z CONTEXT).
""")
code(r"""
nh = NW // 2 + 1
kk = np.arange(nh)
spec = lambda x: np.abs(np.fft.rfft(x, axis=-1)) ** 2
S_t = {t: spec(Rr[typ_mask[t] | typ_mask[t].T]).mean(0) for t in ("180°", "90°")}
S_prof = spec(of.highpass(P, NBG)).mean(0)
S_rot = spec(of.highpass(J[0] @ DELTA_PIX, NBG))
fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for (lo, hi), r in BAND_R.items():
    for a_ in ax:
        a_.axvspan(lo - 0.5, hi + 0.5, color=plt.cm.RdYlGn(r), alpha=0.18, lw=0)
    ax[0].text((lo + hi) / 2, 1.02, f"r={r}", ha="center", fontsize=8, transform=ax[0].get_xaxis_transform())
for lab_, s_, c in [("profil", S_prof, "gray"), ("pary 180°", S_t["180°"], "tab:red"),
                    ("pary 90°", S_t["90°"], "tab:blue"), ("obrót δ paski−matryca", S_rot, "tab:green")]:
    ax[0].semilogy(kk[1:], s_[1:] / s_[1:].sum(), color=c, lw=1, label=lab_)
    ax[1].plot(kk, np.cumsum(s_) / s_.sum(), color=c, lw=1.5, label=lab_)
ax[0].set_ylabel("udział mocy (unormowane)"); ax[0].legend(fontsize=8)
ax[1].set_ylabel("skumulowany udział"); ax[1].set_xlabel("harmonika k"); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
med_k = {lab_: int(np.searchsorted(np.cumsum(s_) / s_.sum(), 0.5)) for lab_, s_ in
         [("profil", S_prof), ("pary 180°", S_t["180°"]), ("pary 90°", S_t["90°"]), ("obrót", S_rot)]}
print("mediana widma (harmonika, poniżej której jest 50% mocy):", med_k)
""")
md(r"""
**Separacja w pasmach.** Dla każdego pasma osobno (szablony refine liczone w paśmie): s_min przy szumie piksela
(SNR = 12) oraz przy „szumie modelu” — gdyby niedopasowanie model–pomiar w paśmie (r z CONTEXT) zachowywało się jak
biały szum: σ_b² = E_b (1 − r²) / (r² · dof_b). To **heurystyka** (niedopasowanie jest systematyczne, wspólne dla pikseli),
ale pokazuje, w których pasmach różnica wariantów wystaje ponad to, czego model nie umie.
""")
code(r"""
t0 = time.time()
rows = []
for (lo, hi), r in BAND_R.items():
    band = [(lo, hi)]
    Tb, _ = vp.fitted_templates(model, G, P, band=band, n_bg=NBG)
    Sb = vp.separation(P, SNR_PIXEL, J, NBG, band=band, T=Tb)
    sb = vp.summarize_sep(Sb, PAIRS)
    Top = vp._window_T(NW, None, band)
    dof = Top.shape[0]
    Eb = np.mean(np.sum((P @ Top.T) ** 2, 1))
    sig_b = np.sqrt(Eb * (1 - r ** 2) / (r ** 2 * dof))
    snr_model = np.mean(np.std(P, 1)) / sig_b                 # równoważny SNR (definicja jak w vp)
    sm = vp.summarize_sep(vp.separation(P, snr_model, J, NBG, band=band, T=Tb), PAIRS)
    rows.append(dict(pasmo=f"{lo}–{hi}", dof=dof, r_model=r, **{f"s 180° (SNR {SNR_PIXEL:g})": sb["180°"],
                     f"s 90° (SNR {SNR_PIXEL:g})": sb["90°"], "s 180° (szum modelu)": sm["180°"],
                     "s 90° (szum modelu)": sm["90°"],
                     "skuteczność (szum modelu)": vp.mc_accuracy(P, snr_model, J, NBG, band=band, T=Tb,
                                                                  n_trials=N_TRIALS, seed=SEED)}))
tab_band = pd.DataFrame(rows)
display(tab_band.style.format(precision=2).background_gradient(subset=["s 180° (szum modelu)", "s 90° (szum modelu)"]))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
x = np.arange(len(tab_band)); wb = 0.38
for a_, cols, ttl in [(ax[0], [f"s 180° (SNR {SNR_PIXEL:g})", f"s 90° (SNR {SNR_PIXEL:g})"], f"szum piksela (SNR {SNR_PIXEL:g})"),
                      (ax[1], ["s 180° (szum modelu)", "s 90° (szum modelu)"], "niedopasowanie modelu jako szum")]:
    a_.bar(x - wb / 2, tab_band[cols[0]], wb, color="tab:red", label="180°")
    a_.bar(x + wb / 2, tab_band[cols[1]], wb, color="tab:blue", label="90°")
    a_.axhline(4, color="k", ls=":", lw=1); a_.set_xticks(x, tab_band.pasmo); a_.set_title(ttl)
    a_.set_xlabel("pasmo harmonik"); a_.set_ylabel("s_min"); a_.legend()
plt.tight_layout(); plt.show()
print(f"({time.time() - t0:.1f} s)")
""")

# ------------------------------------------------------------------------------------
md(r"""
## A5. Zależność od pochylenia θ (kąt stożka)

Dla g_ref (krzywe) i 100 losowych orientacji (mediana i 10–90%), cały profil, s_min na SNR = 1.
Uwaga: SNR liczony względem kontrastu profilu przy danym θ (zmiana kontrastu z θ nie jest tu karana).
""")
code(r"""
t0 = time.time()
THETAS = np.arange(15, 75.1, 2.5)
g_rand = of.random_orientations(100, seed=SEED)
G_rand = np.einsum("vij,njk->nvik", VAR, g_rand).reshape(-1, 3, 3)
pairs_rand = [vp.pair_types(G_rand.reshape(-1, 6, 3, 3)[n]) for n in range(len(g_rand))]
th_rows, th_rand = [], []
for th in THETAS:
    m_th = of.ConeModel(mp, th, INVERT, sigma_conv_deg=SG)
    P_, J_ = vp.profiles_and_jac(m_th, G)
    T_, _ = vp.fitted_templates(m_th, G, P_, n_bg=NBG)
    s_ = vp.summarize_sep(vp.separation(P_, 1.0, J_, NBG, T=T_), PAIRS)
    th_rows.append(dict(theta=th, **s_, acc=vp.mc_accuracy(P_, 1.0, J_, NBG, T=T_, n_trials=N_TRIALS, seed=SEED)))
    PR, JR = vp.profiles_and_jac(m_th, G_rand)
    PR, JR = PR.reshape(len(g_rand), 6, -1), JR.reshape(len(g_rand), 6, NW, 3)
    th_rand.append([vp.summarize_sep(vp.separation(PR[n], 1.0, JR[n], NBG), pairs_rand[n])["wszystkie"]
                    for n in range(len(g_rand))])
tab_th = pd.DataFrame(th_rows); th_rand = np.array(th_rand)
print(f"({time.time() - t0:.1f} s)")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].fill_between(THETAS, *np.percentile(th_rand, [10, 90], 1), color="gray", alpha=0.25, label="losowe orient. 10–90%")
ax[0].plot(THETAS, np.median(th_rand, 1), "k--", label="losowe orient. mediana (lin.)")
for t, c in (("180°", "tab:red"), ("90°", "tab:blue")):
    ax[0].plot(THETAS, tab_th[t], "o-", color=c, ms=3, label=f"g_ref, pary {t} (refine)")
ax[0].axvline(TH, color="k", lw=0.8); ax[0].set_xlabel("θ [°]"); ax[0].set_ylabel("s_min przy SNR = 1")
ax[0].legend(fontsize=8)
ax[1].plot(THETAS, tab_th.acc, "o-"); ax[1].axvline(TH, color="k", lw=0.8)
ax[1].set_xlabel("θ [°]"); ax[1].set_ylabel("skuteczność (g_ref, SNR = 1)"); ax[1].set_ylim(0, 1)
plt.tight_layout(); plt.show()
best = tab_th.iloc[tab_th["wszystkie"].argmax()]
print(f"g_ref: najlepsze θ = {best.theta:.1f}° (s_min = {best['wszystkie']:.2f}); przy θ̂ = {TH:.1f}°: "
      f"{np.interp(TH, THETAS, tab_th['wszystkie']):.2f};  losowe orientacje: mediana s_min najwyżej przy "
      f"θ = {THETAS[np.median(th_rand, 1).argmax()]:.1f}°")
""")

# ------------------------------------------------------------------------------------
md(r"""
## A6. Zależność od orientacji (kierunek normalnej próbki w układzie kryształu)

Siatka (Φ, φ2) co ~3° (φ1 nie gra roli przy pełnym obrocie), θ = θ̂, tryb linearyzacji. Rzut stereograficzny normalnej
próbki w układzie kryształu; mapa powielona przez C4. Krzyżyk = g_ref.
""")
code(r"""
t0 = time.time()
cand = of.canonical_candidates(3.0)
g_c = ec.bunge_to_matrix(np.column_stack([np.zeros(len(cand)), cand]))
G_c = np.einsum("vij,njk->nvik", VAR, g_c)
PC, JC = vp.profiles_and_jac(model, G_c.reshape(-1, 3, 3))
PC, JC = PC.reshape(len(cand), 6, -1), JC.reshape(len(cand), 6, NW, 3)
smap = pd.DataFrame([vp.summarize_sep(vp.separation(PC[n], 1.0, JC[n], NBG), vp.pair_types(G_c[n]))
                     for n in range(len(cand))])
print(f"({time.time() - t0:.1f} s)")
nrm = g_c[:, :, 2]                                        # normalna próbki w układzie kryształu (g z)
def c4(v):
    return np.concatenate([v @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]).T
                           for a in np.deg2rad([0, 90, 180, 270])])
nr4 = c4(nrm)
fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
for col, key in enumerate(["wszystkie", "180°", "90°"]):
    val4 = np.tile(smap[key].to_numpy(), 4)
    for row, (hemi, sgn) in enumerate([("z_kr > 0", 1), ("z_kr < 0", -1)]):
        m_ = sgn * nr4[:, 2] >= 0
        v = nr4[m_] * np.array([1, 1, sgn])
        X_, Y_ = v[:, 0] / (1 + v[:, 2]), v[:, 1] / (1 + v[:, 2])
        im = ax[row, col].scatter(X_, Y_, c=val4[m_], s=9, cmap="magma",
                                  vmin=np.percentile(smap[key], 2), vmax=np.percentile(smap[key], 98))
        nref = g_ref[:, 2] * np.array([1, 1, sgn])
        if sgn * g_ref[2, 2] >= 0:
            ax[row, col].plot(nref[0] / (1 + nref[2]), nref[1] / (1 + nref[2]), "c+", ms=14, mew=2)
        ax[row, col].set_aspect("equal"); ax[row, col].set_title(f"s_min {key}, {hemi}")
        for lbl, d in [("[100]", (1, 0)), ("[010]", (0, 1)), ("[001]", (0, 0))]:
            ax[row, col].annotate(lbl, d, fontsize=8, color="c")
        plt.colorbar(im, ax=ax[row, col], shrink=0.8)
plt.tight_layout(); plt.show()
display(smap.describe().T[["min", "25%", "50%", "75%", "max"]].style.format(precision=2))
print("g_ref: percentyl s_min wśród orientacji = %.0f%%" %
      (100 * np.mean(smap["wszystkie"] < vp.summarize_sep(vp.separation(P, 1.0, J, NBG), PAIRS)["wszystkie"])))
""")

# =====================================================================================
md(r"""
# Część B. Klasteryzacja po widmie Fouriera (dane rzeczywiste)

Profil piksela → uzupełnienie nieważnych klatek (interpolacja po okręgu) → z-score → `rfft`. Harmoniki 0..3 pomijamy
(tło). Zestawy cech (każda kolumna standaryzowana, potem PCA → 4 składowe → odjęcie gładkiego trendu przestrzennego
`detrend_scores` → GMM):
* **amplituda** log|X_k| — nie widzi przesunięcia w ω (obrotu wokół osi stolika), tylko zmianę kształtu,
* **faza** arg(X_k·C_k*) względem profilu wspólnego C, ważona |C_k| — mały obrót sieci,
* **reszta zespolona** X_k − a·C_k — (Parseval) to samo co reszty w ω, ale bez harmonik 0..3,
* **moc w pasmach** — zgrubny odcisk widma,
* **faza 21–60** — tylko pasmo, w którym model zgadza się z pomiarem.

Linie bazowe: dotychczasowe reszty w ω (`residuals_vs_common`) bez usuwania tła (jak w `real_data.ipynb`) i z
usuniętymi harmonikami 1..3 — żeby oddzielić efekt FFT od samego usunięcia tła.
""")
code(r"""
def neighbor_agreement(lab):
    # Odsetek par sąsiadów (4-sąsiedztwo, oba w masce), które mają tę samą etykietę.
    a, b, c_ = lab[:, :-1], lab[:, 1:], lab[:-1, :]
    d_ = lab[1:, :]
    m1, m2 = (a >= 0) & (b >= 0), (c_ >= 0) & (d_ >= 0)
    return ((a == b)[m1].sum() + (c_ == d_)[m2].sum()) / (m1.sum() + m2.sum())

DS = {}
t0 = time.time()
for name, cfg in DATASETS.items():
    Y, om, raw = rd.load_stack(str(cfg["tif"]), cfg["step"])
    valid = rd.valid_mask(raw)
    Y, valid = ff.spatial_bin(Y, valid, cfg["bin"])
    H, W, n = Y.shape
    q = rd.quality_maps(Y, valid)
    clean, _ = rd.clean_pixels(q)
    rows_ = np.flatnonzero(clean.ravel())
    X = ff.spectra(Y, valid)
    C = ff.common_spectrum(X, rows_)
    nh_ = X.shape[1]
    k_all = ff.harmonics([(NBG + 1, nh_ - 2)], nh_)
    k_band = ff.harmonics([(21, 60)], nh_)
    feats = {
        "amplituda": ff.amplitude_features(X, k_all),
        "faza": ff.phase_features(X, C, k_all),
        "reszta zespolona": ff.complex_residual(X, C, k_all),
        "moc w pasmach": ff.band_power(X, [NBG + 1, 8, 12, 16, 21, 30, 41, 60, 90, nh_ - 1]),
        "faza 21–60": ff.phase_features(X, C, k_band),
    }
    scores = {}
    for fn, F in feats.items():
        Fs = ff.standardize(F, rows_).reshape(H, W, -1)
        scores[fn] = rd.residual_pca(Fs, clean, n_comp=8)
    for nb_ in (0, NBG):
        Rres, _ = rd.residuals_vs_common(Y, valid, n_bg_harm=nb_)
        scores[f"reszty ω (tło 1..{nb_})" if nb_ else "reszty ω (bez tła)"] = rd.residual_pca(Rres, clean, n_comp=8)
    gmm = {fn: rd.gmm_scan(rd.detrend_scores(s_[0], clean, cfg["detrend"]), clean, n_use=4,
                           k_list=range(1, 7), seed=SEED) for fn, s_ in scores.items()}
    DS[name] = dict(Y=Y, valid=valid, clean=clean, X=X, C=C, omega=om, q=q, scores=scores, gmm=gmm,
                    k_all=k_all, H=H, W=W)
    print(f"{name}: mapa {H}×{W}, {n} klatek, czyste {clean.sum()}, "
          f"SNR z sąsiadów {np.nanmedian(q['snr_neigh'][clean]):.1f}  ({time.time() - t0:.0f} s)")
METHODS = list(next(iter(DS.values()))["scores"])
""")
md(r"""
### B1. Które harmoniki w ogóle różnią się między pikselami

Dla każdej harmoniki: rozrzut między pikselami względem profilu wspólnego, |X_k − a C_k| / |C_k| (mediana), oraz
„sygnał przestrzenny” — korelacja tej wielkości z sąsiadem (szum jest niezależny między pikselami, domeny nie).
""")
code(r"""
fig, ax = plt.subplots(len(DS), 1, figsize=(13, 3.6 * len(DS)), squeeze=False)
for a_, (name, d) in zip(ax[:, 0], DS.items()):
    X, C, cl, H, W = d["X"], d["C"], d["clean"], d["H"], d["W"]
    nh_ = X.shape[1]; ks = np.arange(1, nh_ - 1)
    R = ff.complex_residual(X, C, ks)
    Rc = (R[:, :len(ks)] + 1j * R[:, len(ks):]).reshape(H, W, -1)
    rel = np.median(np.abs(Rc[cl]), 0) / np.abs(C[ks])
    # korelacja części rzeczywistej reszty z sąsiadem w prawo (oba czyste)
    m2 = cl[:, :-1] & cl[:, 1:]
    A_, B_ = Rc[:, :-1][m2], Rc[:, 1:][m2]
    rho = np.real(np.sum(A_ * np.conj(B_), 0)) / np.sqrt(np.sum(np.abs(A_) ** 2, 0) * np.sum(np.abs(B_) ** 2, 0))
    a_.semilogy(ks, rel, color="gray", lw=1, label="|reszta| / |C_k| (mediana)")
    a2 = a_.twinx(); a2.plot(ks, rho, color="tab:purple", lw=1.2, label="korelacja z sąsiadem")
    a2.set_ylim(-0.1, 1); a2.set_ylabel("korelacja z sąsiadem", color="tab:purple")
    a_.axvspan(21, 60, color="tab:green", alpha=0.1); a_.set_title(name); a_.set_xlabel("harmonika k")
    a_.set_ylabel("rozrzut względny"); a_.set_xlim(1, min(nh_, 180))
    d["rho_k"] = (ks, rho)
plt.tight_layout(); plt.show()
""")
md(r"""
### B2. Mapy: PC1 cech i klasy GMM (k = K_SHOW)
""")
code(r"""
for name, d in DS.items():
    cl = d["clean"]
    fig, ax = plt.subplots(2, len(METHODS), figsize=(2.9 * len(METHODS), 7.0), constrained_layout=True)
    for c_, fn in enumerate(METHODS):
        sc_, comp_, ex_ = d["scores"][fn]
        v = sc_[..., 0][cl]
        ax[0, c_].imshow(np.where(cl, sc_[..., 0], np.nan), cmap="RdBu_r",
                         vmin=np.percentile(v, 2), vmax=np.percentile(v, 98))
        ax[0, c_].set_title(f"{fn}\nPC1 ({ex_[0]:.0%})", fontsize=9)
        lab_ = d["gmm"][fn]["labels"][K_SHOW]
        ax[1, c_].imshow(np.where(lab_ >= 0, lab_, np.nan), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
        ax[1, c_].set_title(f"GMM k={K_SHOW}\nzgodność sąsiadów {neighbor_agreement(lab_):.2f}", fontsize=8)
        for a_ in ax[:, c_]:
            a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(name); plt.show()
""")
md(r"""
### B3. Porównanie ilościowe: BIC, zgodność przestrzenna, ARI między metodami

Brak prawdy podstawowej, więc: (a) **zgodność sąsiadów** — odsetek par sąsiednich pikseli z tą samą etykietą
(domeny są przestrzennie spójne, szum nie; uwaga: gładki artefakt też da wysoką wartość),
(b) **ARI** — jak bardzo podziały z różnych metod się pokrywają.
""")
code(r"""
from sklearn.metrics import adjusted_rand_score as ari
for name, d in DS.items():
    cl = d["clean"]
    rows = []
    for fn in METHODS:
        g_ = d["gmm"][fn]
        rows.append(dict(metoda=fn, **{f"zgodn. k={k}": neighbor_agreement(g_["labels"][k]) for k in (2, 3, 4)},
                         **{f"ΔBIC {k}→{k + 1}": g_["bic"][k] - g_["bic"][k - 1] for k in (2, 3, 4)}))
    display(pd.DataFrame(rows).set_index("metoda").style.format(precision=3)
            .background_gradient(subset=[f"zgodn. k={k}" for k in (2, 3, 4)]).set_caption(name))
    A = pd.DataFrame([[ari(d["gmm"][a]["labels"][K_SHOW][cl], d["gmm"][b]["labels"][K_SHOW][cl]) for b in METHODS]
                      for a in METHODS], index=METHODS, columns=METHODS)
    display(A.style.format(precision=2).background_gradient(vmin=0, vmax=1).set_caption(f"{name}: ARI, k={K_SHOW}"))
""")
md(r"""
### B4. Które harmoniki rozdzielają klastry — i czy to wygląda na obrót, czy na wariant

Dla podziału z cech **faza** (k = 2): η² (wariancja międzyklasowa / całkowita) amplitudy i fazy w każdej harmonice
oraz widmo różnicy średnich profili klas. Dla KTN_014 porównanie kształtu z symulacją z części A: widmo reszt
wariantów (180°, 90°) i widmo zmiany od obrotu J·δ, gdzie δ dopasowane metodą najmniejszych kwadratów do różnicy klas.
""")
code(r"""
METHOD_B4 = "faza"
fig, ax = plt.subplots(len(DS), 2, figsize=(14, 3.8 * len(DS)), squeeze=False)
for row, (name, d) in enumerate(DS.items()):
    X, C, cl = d["X"], d["C"], d["clean"].ravel()
    lab2 = d["gmm"][METHOD_B4]["labels"][2].ravel()
    nh_ = X.shape[1]; ks = np.arange(1, nh_ - 1)
    eta_a = ff.eta_squared(ff.amplitude_features(X, ks), lab2)
    eta_p = ff.eta_squared(ff.phase_features(X, C, ks, weight=False), lab2)
    a_ = ax[row, 0]
    a_.plot(ks, eta_a, lw=1, label="amplituda"); a_.plot(ks, eta_p, lw=1, label="faza")
    a_.axvspan(21, 60, color="tab:green", alpha=0.1); a_.set_xlabel("harmonika k"); a_.set_ylabel("η²")
    a_.set_title(f"{name}: η² względem podziału ({METHOD_B4}, k=2)"); a_.legend()
    # różnica średnich profili klas (ω) -> widmo
    n_ = 2 * (nh_ - 1)
    Z = np.fft.irfft(X, n=n_, axis=1)
    dprof = of.highpass(Z[lab2 == 1].mean(0) - Z[lab2 == 0].mean(0), NBG)
    S_d = spec(dprof)
    a_ = ax[row, 1]
    a_.plot(np.arange(len(S_d)), np.cumsum(S_d) / S_d.sum(), "k", lw=2, label="różnica klas (dane)")
    if len(S_d) == nh:                                    # ta sama siatka ω co symulacja (KTN_014)
        Jz = of.highpass(J[0].T, NBG).T / np.std(P[0])     # zmiana z-score profilu na 1° obrotu
        delta_fit, *_ = np.linalg.lstsq(Jz, dprof, rcond=None)
        rot = Jz @ delta_fit
        expl = 1 - np.sum((dprof - rot) ** 2) / np.sum(dprof ** 2)
        for lab_, s_, c in [("pary 180° (sym.)", S_t["180°"], "tab:red"), ("pary 90° (sym.)", S_t["90°"], "tab:blue"),
                            (f"obrót J·δ dopasowany", spec(rot), "tab:green")]:
            a_.plot(kk, np.cumsum(s_) / s_.sum(), color=c, lw=1.2, label=lab_)
        print(f"{name}: δ dopasowane do różnicy klas = {np.round(delta_fit, 3)}° (|δ| = {np.linalg.norm(delta_fit):.3f}°), "
              f"obrót wyjaśnia {expl:.0%} różnicy profili klas")
    a_.set_xlabel("harmonika k"); a_.set_ylabel("skumulowany udział mocy"); a_.legend(fontsize=8); a_.grid(alpha=0.3)
    a_.set_title("widmo różnicy klas")
    top = ks[np.argsort(-(eta_a + eta_p))[:10]]
    print(f"{name}: harmoniki o największym η² (amp+faza): {sorted(top.tolist())}")
plt.tight_layout(); plt.show()
""")
code(r"""
np.savez(OUT / "fft_clusters.npz",
         **{f"{name}|{fn}|k{k}": DS[name]["gmm"][fn]["labels"][k] for name in DS for fn in METHODS for k in (2, 3, 4)})
summ.to_csv(OUT / "variant_power_windows.csv", index=False)
tab_band.to_csv(OUT / "variant_power_bands.csv", index=False)
tab_th.to_csv(OUT / "variant_power_theta.csv", index=False)
print("zapisano: fft_clusters.npz, variant_power_{windows,bands,theta}.csv w", OUT)
""")
md(r"""
## Wnioski

Liczby z uruchomienia 2026-11-29 (g_ref z `refine` od orientacji z CONTEXT, θ = 40.5°, σ_conv = 0, bez `ref.npz`).

**A. Rozróżnialność wariantów (symulacja)**
1. *Cały profil:* wariant i najlepiej dopasowany konkurent różnią się o ΔRSS/E ≈ 1 − r² = 0.065–0.10. Swoboda orientacji
   zjada niewiele: ustalona orientacja → refine + J zmniejsza s_min tylko z 3.60 do 3.43 (na SNR = 1). Przy szumie białym
   wystarczy SNR ≈ 1.2 (s = 4), czyli **szum piksela (SNR 12) nie jest ograniczeniem — ograniczeniem jest niedopasowanie modelu**.
2. *Zależność od ψ:* informacja jest skupiona — 50% w 19% klatek, 80% w 47%. Dla okna 60° s_min zmienia się ~2.5×
   z położeniem, z czterema maksimami co ~90° (ω_c ≈ 40, 145, 225, 315°) i minimami pomiędzy (ω_c ≈ 0, 95, 185, 265°);
   normalna próbki ≈ [001] kryształu, więc stożek obiega 4 podobne obszary mastera. SNR potrzebny w oknie
   (najlepsze / mediana / najgorsze): 30° → 7 / 14 / 40, 60° → 4.4 / 6.5 / 14, 90° → 3.5 / 4.4 / 6.1, 180° → 1.8 / 2.3 / 2.7.
3. *W krótkich oknach polarność (pary 180°) jest łatwiejsza niż oś c (pary 90°):* izolinia SNR 3 leży przy ~50–90° dla 180°
   i ~115–160° dla 90°. Na całym profilu oba typy są porównywalne (3.6 vs 3.4).
4. *Refine w oknie* zjada więcej niż linearyzacja (s_min ×0.88 mediana, ×0.66 najgorzej) — w krótkich oknach liczyć z refine.
5. *Ta sama liczba klatek:* rzadszy pełny obrót ≈ najlepszy gęsty wycinek (90 klatek: 2.11 vs 2.25), ale lepszy od typowego
   wycinka (1.74). Poniżej ~30 klatek spadek jest szybszy niż √n. Wniosek pomiarowy: skracać krok, nie zakres.
6. *Częstotliwości:* widmo różnicy wariantów jest przesunięte w górę względem profilu (mediana harmonik 34 vs 29), widmo
   obrotu δ jeszcze wyżej (40). **Widma par 180° i 90° są prawie identyczne** — w widmie mocy nie ma podpisu, który odróżniałby
   domeny 180° od 90°. Gdyby niedopasowanie model–pomiar działało jak szum, tylko pasma 21–40 i 41–60 dają s ≈ 1.3–1.8
   (skuteczność ~0.5), pozostałe s < 0.6. To potwierdza wybór pasma 21–60. Żadne pasmo samo nie daje s = 4, co jest
   spójne z ΔlogL ≈ 1–3 na piksel z CONTEXT.
7. *θ:* dla losowych orientacji mediana s_min rośnie z 1.9 (θ = 15°) do ~3.1 (θ = 50–55°), potem jest płaska. θ ≈ 40° jest
   blisko optimum. Przy θ = 20° (jeśli taki jest KTN_015) jest ~30% gorzej. Dla g_ref krzywa jest poszarpana (dołek par 180°
   przy 45°), więc **zależność od θ jest silnie orientacyjna**.
8. *Orientacja:* s_min wynosi 1.96–4.15 (mediana 2.93). g_ref jest w 93. percentylu, czyli KTN_014 to wygodny przypadek.

**B. Klasteryzacja po FFT (dane)**
1. *KTN_014:* wszystkie cechy poza mocą w pasmach dają te same paski (ARI 0.75–0.85, zgodność sąsiadów 0.74–0.77 przy k = 3).
   FFT nie wnosi tu nic nowego.
2. *KTN_015:* stara linia bazowa (reszty w ω bez usuwania tła, jak w `real_data.ipynb`) jest zdominowana przez pionowe
   smugi i wielkoskalowy gradient. Cechy z FFT (faza, reszta zespolona) dają czyste ukośne paski, **ale tak samo dobre są
   reszty w ω z usuniętymi harmonikami 1..3** (zgodność 0.83 vs 0.81). Zysk bierze się więc głównie z usunięcia tła, a nie
   z samej FFT. Najprostsza poprawka: `rd.residuals_vs_common(Y, valid, n_bg_harm=3)` w `real_data.ipynb`.
3. *Faza* daje najczystszą mapę pasków bez poziomych pasów. Amplituda pokazuje poziome pasy (prawdopodobnie artefakt
   skanowania/jasności — amplituda nie widzi przesunięcia w ω, widzi kształt i kontrast).
4. Na KTN_015 podziały k = 3 z różnych cech zgadzają się słabo (ARI 0.3–0.57): **paski są pewne, trzecia klasa nie**.
5. Harmoniki rozdzielające klasy są rozproszone w całym widmie (KTN_014: 7, 34–59, 66–76). Widmo różnicy klas z KTN_014
   przypomina kształtem bardziej obrót niż różnicę wariantów, ale dopasowany obrót wyjaśnia tylko 18% różnicy
   (|δ| = 0.023°, podział k = 2 z fazy to nie to samo co rdzeń pasków vs matryca z CONTEXT). Wniosek ostrożny.

**Do zrobienia dalej:** policzyć A z `ref.npz` (θ̂, σ̂_conv), powtórzyć A dla KTN_015, gdy będzie jego orientacja i θ;
w `real_data.ipynb` włączyć `n_bg_harm=3` dla KTN_015.
""")

nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}},
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("zapisano", OUT, len(cells), "komórek")
