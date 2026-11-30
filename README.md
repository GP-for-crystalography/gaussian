# eCHORD + GP — orientacja kryształów KTN z profili ECP

Projekt inżynierski (AGH): wyznaczanie orientacji i domen (pseudosymetria, oś c) w KTN
z profili eCHORD, model stożkowy na masterze EMsoftu + emulator / przestrzenny GP.
Kontekst merytoryczny: [docs/CONTEXT_eCHORD_KTN.md](docs/CONTEXT_eCHORD_KTN.md).

## Struktura

| folder | zawartość |
|---|---|
| `src/` | moduły: `echord_cone`, `orient_fit`, `gp_echord(_gpytorch)`, `real_data`, `calibration`, `spatial_gp`, `domain_tests`, `mismatch`, `synthetic_master`, `variant_power`, `fourier_features`, `real_helpers`; **`paths.py`** — wszystkie ścieżki, **`real_config.py`** — parametry notebooków `real_*` |
| `scripts/` | CLI: `train_gp.py`, `run_inversion_test.py`, `run_emsoft_ecp.py`, `px_full.py` |
| `scripts/echord_2026-11-21/` | łańcuch analizy danych KTN_014 (patrz niżej) |
| `scripts/preliminary/` | wstępny skrypt Dominika (ścieżki Windows, wymaga `pychord`) |
| `notebooks/` | `real_1–4_*` — analiza danych rzeczywistych (dawniej `real_data.ipynb`); `00–04_*` — kolejne kroki na KTN_014; `05_*` — pseudosymetria vs kąt i klasteryzacja po FFT; reszta — testy metody i wykresy |
| `tests/` | pytest |
| `data/raw/` | pomiary (`*.tif`), master EMsoftu (`*.h5`, Git LFS), `*.xtal`, kąty |
| `data/emsoft_config/` | namelisty EMsoftu (`*.nml`) i skrypty do ich generowania |
| `data/sim_ca_sweep/` | mastery dla różnych c/a |
| `design/` | plany punktów uczących GP (Sobol) |
| `results/` | **wyniki — ignorowane przez git** (`.npz`, `.csv`, `.npy`, `model.pt`) |
| `docs/` | notatki, zasady pracy dyplomowej, strona tytułowa |

## Środowisko

```bash
conda env create -f environment.yml
git lfs pull            # mastery *.h5
pytest                  # konfiguracja w pyproject.toml (pythonpath = src)
```

Inny plik master: `export ECHORD_MASTER=/ścieżka/master.h5`.

## Kolejność uruchamiania (dane KTN_014)

Wszystkie pliki pośrednie trafiają do `results/`.

1. `notebooks/00_odtworzenie_odniesienia.ipynb` (albo `scripts/echord_2026-11-21/setup_ref.py` + `step2a.py`)
   → `ref.npz`, `binned_chain.npz`
2. `scripts/echord_2026-11-21/step2b.py` → `frac_full.npy`, `cross_amp.npz`, `series_full.csv`;
   potem `step2c.py`, `satfit.py`, `step3.py`, `fig.py`
3. `scripts/px_full.py` → `px_full.npy` (długie, wieloprocesowe)
4. `notebooks/01–04_*.ipynb` — korzystają z powyższych wyników

## Dane rzeczywiste: `notebooks/real_1–4_*.ipynb`

Zbiór danych i parametry wybiera się w **`src/real_config.py`** (`DATASET`, albo zmienna `REAL_DATASET`);
wyniki trafiają do `results/real/<DATASET>/`. Kolejność (każdy zapisuje `state_<n>.npz` dla następnych):

1. `real_1_jakosc_i_domeny_bez_modelu` — jakość, reszty/PCA/klastry, GP na PC1, struktura pasków, przesunięcia klatek,
2. `real_2_kalibracja_i_mapa_orientacji` — orientacja odniesienia, kalibracja θ i σ_conv, mapa wariantów, GP na obrocie,
3. `real_3_diagnostyka_pasmo_wspolne_pole` — zgodność w pasmach, dopasowanie w paśmie, wspólne pole ukryte GP,
4. `real_4_testy_hipotez_paski` — testy hipotez o paskach (wariant, oś obrotu, polaryzacja, c/a).

Notebooki `inversion_tests`, `mismatch_tests`, `emulator_vs_cone` zapisują swoje
wyniki (`*.csv`, `bank_*.npz`, `model.pt`) również do `results/`.

## Uwagi

* W skryptach i notebookach ścieżki tylko przez `src/paths.py` — bez ścieżek bezwzględnych.
* 14 testów w `tests/test_echord_cone.py` (`TestConeProfiles`, `TestRealMaster`) nie przechodzi:
  `ValueError` przy rozpakowaniu w `echord_cone.py:176` (błąd sprzed reorganizacji).
