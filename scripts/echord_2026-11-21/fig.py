import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s=pd.read_csv("series_full.csv"); ca=np.load("cross_amp.npz"); ff=np.load("frac_full.npy"); al=float(np.load("binned_chain.npz")["alpha"])
amp=s.amp.values; mat=amp<0.12*np.percentile(amp,99.5)
fig,ax=plt.subplots(4,1,figsize=(11,11),sharex=True)
AB=ca["AB"]; AB=AB-np.median(AB); AF=ca["AF"]-np.median(ca["AF"])
if np.percentile(AF,99)<-np.percentile(AF,1): AF,AB=-AF,-AB
ax[0].plot(ca["cenF"],AF,"k",lw=1,label="bez binningu (1 px)"); ax[0].plot(ca["cenB"]*6,AB,"tab:orange",lw=1.2,label="zbinowane (6 px)")
ax[0].set_ylabel("amplituda PC1"); ax[0].legend(fontsize=8)
for k,c in zip(("dx","dy","dz"),("tab:blue","tab:green","tab:red")):
    ax[1].plot(s.u_px,s[k]-np.median(s[k].values[mat]),c,lw=1,label=f"Δ{k[1]}")
ax[1].axhline(0.129,color="0.5",ls=":",lw=0.8); ax[1].set_ylabel("obrót względem matrycy [°]"); ax[1].legend(fontsize=8,ncol=3)
for j,c in zip((0,1,2,4,5),("C0","C1","C2","C4","C5")):
    ax[2].plot(s.u_px,s[f"dL{j}"],lw=0.9,label=f"V{j} − V3")
ax[2].axhline(0,color="k",lw=0.6); ax[2].set_ylabel("ΔlogL"); ax[2].legend(fontsize=7,ncol=5)
ax[3].plot(s.u_px,s.r_best,"k",lw=1); ax[3].set_ylabel("r_best (pasmo 21–60)"); ax[3].set_xlabel("u w poprzek pasków [px, bez binningu]")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("echord_bez_binningu_profile.png",dpi=130)
fig,ax=plt.subplots(1,2,figsize=(12,5.2))
im=ax[0].imshow(ff,vmin=-0.5,vmax=1.1,cmap="RdBu_r"); ax[0].set_title("ułamek pasków (natywna rozdzielczość, wygładzony wzdłuż pasków)")
a=np.deg2rad(al); ax[0].arrow(186,186,60*np.cos(a),60*np.sin(a),color="k",width=1.5); plt.colorbar(im,ax=ax[0],fraction=0.046)
v=ff[np.isfinite(ff)]; ax[1].hist(v,bins=80,color="0.5"); ax[1].set_xlabel("ułamek pasków (mediana = 0, q99 = 1)"); ax[1].set_title("rozkład ułamka pasków (kilka garbów)")
plt.tight_layout(); plt.savefig("echord_bez_binningu_mapa.png",dpi=130)
