"""Tworzy kopie pliku .xtal ze zmienionym c/a (a stałe). Użycie: python make_xtals.py KTN_lattice_modified_KNO.xtal 1.0 1.0015 1.003 1.0045"""
import sys, shutil, h5py
src, ratios = sys.argv[1], [float(x) for x in sys.argv[2:]]
for r in ratios:
    dst = src.replace(".xtal", f"_ca{r:.5f}.xtal")
    shutil.copy(src, dst)
    with h5py.File(dst, "r+") as f:
        lp = f["CrystalData/LatticeParameters"]
        v = lp[()]; v[2] = v[0] * r; lp[...] = v      # nm; pozostałe parametry bez zmian
    with h5py.File(dst) as f:
        print(dst, f["CrystalData/LatticeParameters"][()])
