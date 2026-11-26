import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, time, numpy as np, tifffile
import echord_cone as ec, orient_fit as of, real_data as rd, spatial_gp as sg, domain_tests as dt
MASTER=str(MASTER_SLIM)
D=str(DATA)+"/"
BAND=[(21,60)]; VAR=of.pseudo_variants(); SENSE=+1
t0=time.time()
ref=np.load("ref.npz"); g_ref=ref["g_ref"]; th=float(ref["th_hat"]); sgm=float(ref["sg_hat"]); VB=int(ref["VB"])
Y,omega,raw=rd.load_stack(D+"KTN_014_s2_fin_crop_372x372_bin_62x62.tif",2.0); H,W,NW=Y.shape
valid=rd.valid_mask(raw); q=rd.quality_maps(Y,valid); clean,thr=rd.clean_pixels(q)
Rres,common=rd.residuals_vs_common(Y,valid)
sc,comp,ex=rd.residual_pca(Rres,clean,n_comp=8)
print("PC var",np.round(ex,3))
XY=sg.grid_coords(H,W); m=clean.ravel()
gp=sg.SpatialGP("matern32").fit(XY[m],sc[...,0].ravel()[m],n_sub=1200,seed=0)
print(gp.summary()); alpha=gp.params["alpha_deg"]; print("alpha",alpha, time.time()-t0)
mu,_=gp.predict(XY)
frac=dt.stripe_fraction(mu.reshape(H,W),clean)
core,mat=dt.stripe_masks(frac,clean,core=0.6,bg=0.08)
print("core px",core.sum(),"matrix px",mat.sum())
model=of.ConeModel(ec.MasterPattern(MASTER),th,False,sigma_conv_deg=sgm)
G_m=VAR[VB]@g_ref
left=(XY[:,0]<W/2).reshape(H,W)
GR={"paski":core,"matryca":mat,"paski L":core&left,"matryca L":mat&left,"paski P":core&~left,"matryca P":mat&~left}
gp_={k:dt.group_profile(Y,valid,v) for k,v in GR.items()}
for a,b in [("paski","matryca"),("paski L","matryca L"),("paski P","matryca P"),("matryca L","matryca P")]:
    pa,ka,na=gp_[a]; pb,kb,nb=gp_[b]
    o=dt.differential_fit(model,G_m,pa,pb,mask=ka&kb,spec=BAND,variants=VAR,phi0=0.0,sense=SENSE)
    print(f"{a:10s} vs {b:10s} n={na},{nb} |D|={o['D_norm']:.3f} explR={o['expl_rot']:.2f} delta={np.round(o['delta_deg'],3)} |d|={np.linalg.norm(o['delta_deg']):.3f} bestV={o['best_variant']} s={o['s_best']:.2f} explV={o['expl_variant']:.2f} explRV={o['expl_joint']:.2f}")
np.savez("binned_chain.npz",alpha=alpha,comp0=comp[0],common=common,mu=mu,frac=frac,clean=clean,sc0=sc[...,0])
print("done",time.time()-t0)
