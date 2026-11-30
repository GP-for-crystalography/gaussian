"""Ścieżki projektu w jednym miejscu.

Użycie (skrypty / notebooki):
    import sys; sys.path.insert(0, "<repo>/src")
    from paths import MASTER, TIF_BIN, RESULTS

Plik master można podmienić zmienną środowiskową ECHORD_MASTER.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data" / "raw"
EMSOFT_CONFIG = ROOT / "data" / "emsoft_config"
SIM_CA_SWEEP = ROOT / "data" / "sim_ca_sweep"
ANGLES = ROOT / "data" / "angles"
DESIGN = ROOT / "design"
RESULTS = ROOT / "results"

MASTER = Path(os.environ.get("ECHORD_MASTER", DATA / "masterKTN_014_01.h5"))
# MASTER = Path(os.environ.get("ECHORD_MASTER", DATA / "masterKTN_015_s2_manual_align_cropped.h5"))
MASTER_SLIM = DATA / "masterKTN_014_01_slim.h5"
TIF_FULL = DATA / "KTN_014_s2_fin_crop_372x372.tif"
TIF_BIN = DATA / "KTN_014_s2_fin_crop_372x372_bin_62x62.tif"
TIF_015 = DATA / "KTN_015_s2_manual_align_cropped.tif"
# wycinek 128x128 z KTN_015: wiersze 154:282, kolumny 132:260 (najmniejszy dryf rejestracji,
# 99% czystych pikseli, ~5 pasków); 360 klatek co 1°
TIF_015_CROP = DATA / "KTN_015_s2_crop128_y154_x132.tif"
ANGLES_QUAT = DATA / "test_ang_quaterion.csv"

RESULTS.mkdir(exist_ok=True)
