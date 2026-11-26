"""Generuje nml (MC + master) i skrypt run_all.sh dla każdego pliku .xtal z siatki c/a.
Uruchom w folderze z openCL_014_01.nml i master_014_01.nml:
    python gen_nmls.py 1.00000 1.00150 1.00225 1.00300 1.00450
Zmień XTAL_PREFIX, jeśli EMsoft widzi pliki .xtal w podfolderze (ścieżka względna wobec EMXtalFolderpathname)."""
import re, sys
XTAL_PREFIX = ""          # np. "new_xtals_for_test/"
BASE = "KTN_lattice_modified_KNO"
def sub(text, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}\s*=\s*)'[^']*'", rf"\g<1>'{val}'", text, count=1)
    assert n == 1, key
    return new
mc0, ma0 = open("openCL_014_01.nml").read(), open("master_014_01.nml").read()
run = ["#!/bin/bash", "set -e"]
for r in sys.argv[1:]:
    tag, h5 = f"ca{r}", f"masterKTN_ca{r}.h5"
    mc = sub(sub(mc0, "xtalname", f"{XTAL_PREFIX}{BASE}_{tag}.xtal"), "dataname", h5)
    ma = sub(ma0, "energyfile", h5)                   # copyfromenergyfile zostaje 'undefined'
    open(f"openCL_{tag}.nml", "w").write(mc); open(f"master_{tag}.nml", "w").write(ma)
    run += [f"EMMCOpenCL openCL_{tag}.nml", f"EMECPmaster master_{tag}.nml"]
open("run_all.sh", "w").write("\n".join(run) + "\n")
print("OK:", len(sys.argv) - 1, "xtali; uruchom: bash run_all.sh")
