import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, numpy as np, pandas as pd
import domain_tests as dt
s=pd.read_csv("series_full.csv"); print(len(s),"profili; NaN:",s.dx.isna().sum()); print(s.columns.tolist())
s=s.dropna(subset=["dx"]).reset_index(drop=True)
amp=s.amp.values; pk=amp.max()
mat=amp<0.12*np.percentile(amp,99.5)
print("bins matryca:",mat.sum(),"z",len(s))
rot={k:s[k].values-np.median(s[k].values[mat]) for k in ("dx","dy","dz")}
# kontrast: korelacja i nachylenie rotacji vs amp
A=np.column_stack([np.ones(len(s)),amp])
for k in rot:
    c,*_=np.linalg.lstsq(A,rot[k],rcond=None); r=np.corrcoef(amp,rot[k])[0,1]
    print(f"{k}: nachylenie na jednostkę amp = {c[1]:.3f}  r={r:.2f}  wartość przy szczycie amp={np.percentile(amp,99.5):.3f}: {c[1]*np.percentile(amp,99.5):.3f}°")
pks=np.flatnonzero((amp>0.55*np.percentile(amp,99.5))&(np.r_[0,amp[1:-1],0]>=np.r_[0,amp[:-2],0])&(np.r_[0,amp[1:-1],0]>=np.r_[amp[2:],0,0]))
print("piki (indeks, u, amp, dx,dy,dz, |d|):")
d=[]
for i in pks:
    v=np.array([rot["dx"][i],rot["dy"][i],rot["dz"][i]]); d.append(v)
    print(f"  u={s.u_px[i]:7.1f} amp={amp[i]:.3f} d=({v[0]:.3f},{v[1]:.3f},{v[2]:.3f}) |d|={np.linalg.norm(v):.3f} r_best={s.r_best[i]:.3f}")
d=np.array(d); print("średnia po pikach d=",np.round(d.mean(0),3),"sd",np.round(d.std(0),3),"|d|=",np.linalg.norm(d.mean(0)).round(3))
# wariant: dL_j w pikach vs matryca
dcols=[c for c in s.columns if c.startswith("dL")]; print(dcols)
print("ΔlogL (V_j − V_VB) macierz (mediana) vs piki (mediana):")
for c in dcols:
    print(f"  {c}: matryca {np.nanmedian(s[c].values[mat]):7.2f}   piki {np.nanmedian(s[c].values[pks]):7.2f}  (min..max piki {np.nanmin(s[c].values[pks]):.1f}..{np.nanmax(s[c].values[pks]):.1f})")
print("najlepszy wariant: matryca",pd.Series(s.best.values[mat]).value_counts().to_dict() if "best" in s else "-","piki",pd.Series(s.best.values[pks]).value_counts().to_dict() if "best" in s else "-")
# c/a
for nm,v in [("piksele zbinowane 0.087",0.087),("full: |d| piki",np.linalg.norm(d.mean(0))),("full: |d| przy szczycie (regresja)",None)]:
    if v is None: continue
    print(nm,"-> c/a =",round(float(dt.rotation_from_c_over_a.__doc__ is None) or 0,1) if False else dt.c_over_a_from_rotation(v))
print("master c/a=1.00225 -> rotacja",dt.rotation_from_c_over_a(1.00225) if hasattr(dt,"rotation_from_c_over_a") else "")
