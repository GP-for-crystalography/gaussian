import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, time, os, numpy as np
import echord_cone as ec, orient_fit as of, calibration as cal, real_data as rd
MASTER=str(MASTER_SLIM)
TIF=str(DATA)+"/KTN_014_s2_fin_crop_372x372_bin_62x62.tif"
THETA0,SENSE,INVERT,NBG=40.0,+1,False,3
BAND=[(21,60)]
VAR=of.pseudo_variants()
t0=time.time()
mp=ec.MasterPattern(MASTER); print(mp)
print("lustra:",{k:round(v,4) for k,v in of.mirror_symmetry_check(mp).items()})
Y,omega,raw=rd.load_stack(TIF,2.0); H,W,NW=Y.shape
valid=rd.valid_mask(raw); q=rd.quality_maps(Y,valid); clean,thr=rd.clean_pixels(q)
print("clean",clean.sum(),"/",H*W)
Rres,common=rd.residuals_vs_common(Y,valid)
z=lambda x:(x-x.mean())/np.linalg.norm(x-x.mean())
fit0=of.ConeModel(mp,THETA0,INVERT)
bank=of.build_bank(fit0,0.7,n_bg_harm=NBG); print("bank",time.time()-t0)
res=of.fit_profile(fit0,bank,common,0.0,SENSE,top_k=5,variants=VAR,n_refine=6,n_bg_harm=NBG,score_variants=True)
g_ref0=res["g"]; print("g_ref0 euler",of.euler_from_matrix(g_ref0)[0],"r",res["variant_r"].max(), time.time()-t0)
rng=np.random.default_rng(0); ii,jj=np.mgrid[0:H,0:W]; quad=(ii>=H//2)*2+(jj>=W//2)
cal_pix=[]
for qd in range(4):
    cand=np.flatnonzero((clean&(quad==qd)).ravel()); cal_pix+=list(rng.choice(cand,10,replace=False))
cal_pix=np.array(cal_pix); Yf,vf=Y.reshape(-1,NW),valid.reshape(-1,NW)
th_hat,scan_th=cal.calibrate_theta(mp,Yf[cal_pix],np.repeat(g_ref0[None],len(cal_pix),0),THETA0,sense=SENSE,invert=INVERT,mask=vf[cal_pix],n_bg_harm=NBG,variants=VAR)
print("th_hat",th_hat,time.time()-t0)
SIG=[0.0,0.1,0.2,0.35,0.5,0.75,1.0]
scan_sg=cal.sigma_scan(mp,Yf[cal_pix],scan_th["G"][np.argmin(abs(scan_th["thetas"]-th_hat))],th_hat,SIG,sense=SENSE,invert=INVERT,mask=vf[cal_pix],n_bg_harm=NBG,variants=VAR)
sg_hat=max(0.0,cal.peak(scan_sg["thetas"],scan_sg["Lbest"].sum(1))); print("sg_hat",sg_hat,time.time()-t0)
model=of.ConeModel(mp,th_hat,INVERT,sigma_conv_deg=sg_hat)
Gv,Rv=of.variant_scores(model,common,g_ref0,VAR,0.0,SENSE,None,NBG)
g_ref=Gv[np.argmax(Rv)]
print("full-spectrum r per variant",np.round(Rv,4),"best V",np.argmax(Rv),"r",Rv.max())
Gb,Rb=of.variant_scores(model,common,g_ref,VAR,0.0,SENSE,None,BAND)
VB=int(np.argmax(Rb)); print("band r per variant",np.round(Rb,4),"VB",VB,"r",Rb.max())
print("euler g_ref",of.euler_from_matrix(g_ref)[0],"c-axis",rd.c_axis_sample(g_ref))
np.savez("ref.npz",g_ref=g_ref,th_hat=th_hat,sg_hat=sg_hat,VB=VB,common=common,clean=clean)
print("done",time.time()-t0)
