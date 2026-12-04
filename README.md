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

Zbiory w `real_config.py`: `KTN_014_bin` (62×62, 180 klatek co 2°), `KTN_014_full` (372×372, bez binningu),
`KTN_015_crop` (128×128, 360 klatek co 1°). Dla map większych niż `GP_MAX_PIXELS` (domyślnie 20 000) komórki GP
są pomijane (dokładny GP to macierz N×N, dla 372×372 ok. 150 GB). Stan `state_1.npz` bez GP robi
`REAL_DATASET=KTN_014_full python scripts/state1_bez_gp.py`.

### Dopasowanie globalne na każdym pikselu: `notebooks/06_cone_per_piksel_KTN014bin.ipynb`

`rd.fit_map_global` (bank + FFT po φ1 + dopracowanie + 6 wariantów, bez orientacji odniesienia, ok. 0.4 s na piksel na rdzeń),
`rd.variant_index` (wariant względem `g_ref`, modulo C4). Punkty kontrolne `global_fit_<TAG>.npz` w `results/real/<DATASET>/`
(tag = θ, σ, sense, invert); `RECOMPUTE = True` wymusza przeliczenie. Sekcja 8 liczy/wczytuje wszystkie 4 konwencje
(sense × invert); orientacje z `sense = −1` wracają do układu `+1` przez `g → σ_c g σ_s`, σ_c = diag(−1,1,1), σ_s = diag(1,−1,1).

## Co ustaliliśmy (stan na 2026-12-03)

Szczegółowy kontekst jest w `docs/CONTEXT_eCHORD_KTN.md`; poniżej tylko to, co doszło przy analizie KTN_014 i KTN_015.

* **Różnica paski − matryca to bardzo mały obrót, nie widoczny inny wariant.** Obrót ok. 0.1° zgadza się z c/a z mastera
  (2·atan(c/a) − 90° = 0.129°). Różnica profili klas to 1 − r ≈ 0.003–0.011, a między wariantami w modelu 0.026–0.067
  (V0 vs V1…V5, KTN_015). KTN_015 (mapa po klasach, `mis` do profilu wspólnego): 0.02–0.17°.
* **Kolejność wariantów po r jest (prawie) taka sama dla wszystkich klas** (KTN_015: V0 > V4 > V1 > V2 > V3 > V5; w klasie 0
  zamienia się tylko remis V1/V4, 0.7607 vs 0.7605; etykiety zależą od konwencji sense/invert). Tabele: `notebooks/07_porownanie_wariantow.ipynb`. Wynika to ze wspólnego
  niedopasowania modelu (r ≈ 0.79 w pełnym widmie), a nie z domen: zwycięzca zależy od pasma harmonik (V0 w 1–20, V2 w 21–60,
  V1 w 61–90) i od θ (przy 20.94° wygrywa V4). Absolutny wybór wariantu przy r ≈ 0.79 jest niewiarygodny;
  ΔlogL (12–24 dla klas) jest zawyżone, bo reszty nie są i.i.d. Do domen trzeba analizy różnicowej.
* **θ jest krytyczne.** Przy θ = 40.0° (zamiast skalibrowanego 40.52°) r spada z 0.625 do 0.568, prawie wszystkie piksele
  przechodzą z V0 na V3 (c wzdłuż normalnej), a orientacja przesuwa się o ok. 1°. Marginesy Δr i ΔlogL są wtedy **większe**,
  więc duży margines nie świadczy o pewności. Kalibracja θ maksymalizuje dopasowanie i przy niedopasowanym modelu może
  kompensować jego błąd. Dane bez binningu: θ̂ = 40.73° (z pikseli) / 40.58° (ze średnich klas), rozrzut po ćwiartkach 0.25°
  (tolerancja z symulacji ±0.07°), σ̂ = 0.31°.
* **`sense` i `invert` nie są wyznaczalne z profili** (lustra 4mm): zmiana `sense` daje to samo r, ale orientację lustrzaną
  (6.6° od `g_ref`); zmiana `invert` zamienia pary wariantów (V0↔V1, V3↔V2), czyli polaryzację. `SENSE = +1`,
  `INVERT = False` to konwencja umowna. Kąty Eulera i etykiety wariantów są porównywalne tylko z uzgodnioną konwencją
  (z metody słownikowej); inaczej porównujemy dezorientacje modulo symetria.
* **Pojedynczy piksel nie rozstrzyga wariantu** (KTN_014 bin, globalne dopasowanie): r ≈ 0.58–0.65, Δr ≲ 0.02, ΔlogL ≲ 3;
  paski widać w mapach Δr i ΔlogL, ale zmiany wariantu są rozproszone (szum), a nie ułożone w paski. W 60 losowych pikselach:
  ok. 90% V0 i 10% V3, zgodnie z trybem referencyjnym.
* **Porównanie z metodą słownikową Dominika (slajd 22.09, słownik 0.989 M orientacji, krok 8°).** Oba wyniki mają dwa stany w paskach
  o tej samej geometrii. Różnica „dwóch stanów" u Dominika może wynikać z kwantyzacji słownika (krok 8° ≫ efekt 0.1°), z różnych
  reprezentantów tej samej orientacji (obrót o 90° wokół c to symetria; trzeba redukować modulo C4/D4/O) albo z prawdziwej zmiany
  wariantu, której nasz model nie widzi. Nie rozstrzygnięte: potrzebny plik z jego orientacjami i konwencje (φ0, sense, invert);
  sekcja 6 notebooka 06 jest przygotowana (`DOMINIK_FILE`).
* **Miara podobieństwa** to korelacja po rzucie (usunięte harmoniki 0..K tła, wzmocnienie wyeliminowane analitycznie), czyli
  cosinus po centrowaniu i filtrze górnoprzepustowym; zmiana na cosinus bez centrowania nie naprawi niedopasowania modelu.

### Tabele diagnostyczne wariantów: `notebooks/07_porownanie_wariantow.ipynb`

Dla dowolnego zbioru (`REAL_DATASET`; wymaga `state_1.npz`, w razie braku `scripts/state1_bez_gp.py`): (1) r dla V0…V5 w profilu
wspólnym i klasach, (2) 1 − r między wariantami w modelu vs między klasami w danych, (3) wariant po pasmach harmonik,
(4) wariant vs Δθ, (5) cztery konwencje sense × invert (każda z własnym `G_REF`). CSV trafiają do `results/real/<DATASET>/variants_tab*.csv`.
KTN_015: model 0.026–0.067 (V0 vs V1…V5) vs dane 0.004–0.011, czyli najbliższy wariant (V1, polaryzacja) jest tylko ok. 2.4× większy od
największej różnicy klas (klasa 0), więc **mieszanina pikseli z odwróconą polaryzacją nie jest wykluczona**; dalsze warianty są 5–15× większe.

### Do zrobienia
* Analiza różnicowa klas (obrót vs wariant) dla KTN_015 i dla KTN_014 bez binningu; maska pasków z AFM zamiast klas k-średnich.
* Plik z orientacjami Dominika (KTN_014) i jego konwencje; test kwantyzacji słownika 8° na naszej orientacji.
* Master z poprawnym składem (Ta, DW dla K) i `real_2` z mapą wariantów dla `KTN_014_full` (sekcja 8, ok. 20–25 min).

## Uwagi

* W skryptach i notebookach ścieżki tylko przez `src/paths.py` — bez ścieżek bezwzględnych.
* 14 testów w `tests/test_echord_cone.py` (`TestConeProfiles`, `TestRealMaster`) nie przechodzi:
  `ValueError` przy rozpakowaniu w `echord_cone.py:176` (błąd sprzed reorganizacji).
