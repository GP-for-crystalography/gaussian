"""
real_config.py — wspólne parametry notebooków `notebooks/real_1..4_*.ipynb` (dane rzeczywiste).

Zbiór danych wybierasz TU (albo zmienną środowiskową REAL_DATASET). Każdy zbiór ma własny katalog
wyników `results/real/<DATASET>/` — notebooki robią tam `os.chdir`, więc wszystkie pliki pośrednie
(bank, punkty kontrolne mapy, *.npz, *.csv) lądują osobno i przebiegi KTN_014 / KTN_015 się nie mieszają.

Kolejność: real_1 → real_2 → real_3 → real_4; każdy zapisuje stan (`state_<n>.npz`), który czytają następne.
"""

import os

import numpy as np

import paths

DATASETS = {
    # stos zbinowany 6×6 (62×62), 180 klatek co 2°; θ̂ ≈ 40.5° (CONTEXT)
    "KTN_014_bin": dict(tif=paths.TIF_BIN, omega_step=2.0, theta0=40.0,
                        tif_full=paths.TIF_FULL,          # paths.TIF_FULL: sekcja 19 (dane bez binningu, wolne)
                        bin=6, resid_bg_harm=0),    # 0: jak w CONTEXT (odtwarzalność liczb)

    "KTN_014_full": dict(tif=paths.TIF_FULL, omega_step=2.0, theta0=40.0,
                        tif_full=paths.TIF_FULL,          # paths.TIF_FULL: sekcja 19 (dane bez binningu, wolne)
                        bin=None, resid_bg_harm=0),    # 0: jak w CONTEXT (odtwarzalność liczb)
                                                    
    # wycinek 128×128 z KTN_015 (wiersze 154:282, kolumny 132:260), 360 klatek co 1°; θ niepewne
    # resid_bg_harm=3: bez usunięcia tła reszty KTN_015 są zdominowane przez pionowe smugi (notebook 05)
    "KTN_015_crop": dict(tif=paths.TIF_015_CROP, omega_step=1.0, theta0=20.0, tif_full=None, bin=None,
                         resid_bg_harm=3),
}

DATASET = os.environ.get("REAL_DATASET", "KTN_014_bin")
# DATASET = os.environ.get("REAL_DATASET", "KTN_015_crop")
# DATASET = os.environ.get("REAL_DATASET", "KTN_014_full")


_d = DATASETS[DATASET]
TIF = str(_d["tif"])
OMEGA_STEP = _d["omega_step"]
THETA0 = _d["theta0"]
TIF_FULL = None if _d["tif_full"] is None else str(_d["tif_full"])
BIN = _d["bin"]
RESID_BG_HARM = _d["resid_bg_harm"]   # harmoniki tła 1..K usuwane w resztach bez modelu (real_1)
MASTER = str(paths.MASTER)

SENSE, INVERT = -1, False          # umowne (niewyznaczalne z profili, lustra 4mm)
# SENSE, INVERT = -1, False
N_BG_HARM = 3                      # usuwane harmoniki tła w ω (symulacje: bez utraty informacji)
SPACING, TOP_K, N_REFINE = 0.7, 5, 6
BANK_CACHE = "bank"
N_CAL_PER_QUAD = 10                # pikseli kalibracyjnych na ćwiartkę mapy
K_CLUSTERS = 4
BAND = [(21, 60)]                  # pasmo harmonik, w którym model zgadza się z pomiarem (KTN_014)
SEED = 0
# GP przestrzenny (dokładny, Cholesky N×N) liczymy tylko dla map do tylu pikseli; dla większych (np. KTN_014 bez
# binningu, 372×372 = 138 tys. pikseli, macierz ~150 GB) komórki GP w real_1/real_2 są pomijane.
GP_MAX_PIXELS = int(os.environ.get("REAL_GP_MAX_PIXELS", 20000))
N_JOBS = max(1, min(8, (os.cpu_count() or 2) - 2))   # procesy do map (fit_map_variants); mniej, gdy brak RAM

RUN_DIR = paths.RESULTS / "real" / DATASET
RUN_DIR.mkdir(parents=True, exist_ok=True)


def state_path(n):
    """Plik stanu zapisywany przez notebook real_<n> (w RUN_DIR)."""
    return RUN_DIR / f"state_{n}.npz"


def save_state(n, **arrays):
    np.savez_compressed(state_path(n), **arrays)
    print(f"zapisano stan {state_path(n)}")


def load_state(n):
    p = state_path(n)
    if not p.exists():
        raise FileNotFoundError(f"brak {p} — najpierw uruchom notebook real_{n} (DATASET = {DATASET})")
    d = np.load(p, allow_pickle=True)
    return {k: (d[k].item() if d[k].dtype == object and d[k].ndim == 0 else d[k]) for k in d.files}
