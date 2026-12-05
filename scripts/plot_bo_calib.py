"""Wykres wyników bo_calib_synthetic.py (albo wersji na danych rzeczywistych).

python scripts/plot_bo_calib.py [results/bo_calib_synthetic.npz] [figures/bo_calib.pdf]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "bo_calib_synthetic.npz"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
d = np.load(src, allow_pickle=True)

S = d["S_g"] - d["S_g"].max()                      # względem maksimum siatki
fig, ax = plt.subplots(figsize=(6.5, 4.8))
cs = ax.contourf(d["th_g"], d["sg_g"], S.T, levels=20, cmap="viridis")
ax.contour(d["th_g"], d["sg_g"], S.T, levels=[-32, -8, -2], colors="w", linewidths=0.6)
fig.colorbar(cs, ax=ax, label=r"$S - S_{\max}$")

for k, X in enumerate(d["bo_X"]):
    ax.plot(X[:, 0], X[:, 1], ".", ms=4, color=f"C{k + 1}", alpha=0.8,
            label="punkty BO" if k == 0 else None)
ax.plot(d["bo_theta"], d["bo_sigma"], "x", color="C1", ms=9, mew=2, label="BO (maks. średniej GP)")
ax.plot(d["grid_theta"], d["grid_sigma"], "s", mfc="none", mec="w", ms=10, mew=1.5,
        label="siatka 13×9")
ax.plot(d["seq_theta"], d["seq_sigma"], "D", mfc="none", mec="r", ms=9, mew=1.5,
        label="sekwencyjnie")
if "theta_true" in d.files and np.isfinite(d["theta_true"]):
    ax.plot(d["theta_true"], d["sigma_true"], "*", color="r", ms=14, label="prawda")
ax.set_xlabel(r"$\theta$ [°]")
ax.set_ylabel(r"$\sigma_{\mathrm{conv}}$ [°]")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(out)
print("zapisano", out)
