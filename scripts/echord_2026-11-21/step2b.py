import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, time, numpy as np, pandas as pd, tifffile
from scipy.signal import fftconvolve, find_peaks
import echord_cone as ec, orient_fit as of, real_data as rd, domain_tests as dt
MASTER=str(MASTER_SLIM)
D=str(DATA)+"/"
BAND=[(21,60)]; VAR=of.pseudo_variants(); SENSE=+1; BIN=6
t0=time.time()
T=lambda s: print(f"[{time.time()-t0:5.0f}s] {s}",flush=True)
ref=np.load("ref.npz"); g_ref=ref["g_ref"]; th=float(ref["th_hat"]); sgm=float(ref["sg_hat"]); VB=int(ref["VB"])
bc=np.load("binned_chain.npz"); alpha=float(bc["alpha"]); comp0=bc["comp0"]; common=bc["common"]; clean=bc["clean"]
Yb,omega,rawb=rd.load_stack(D+"KTN_014_s2_fin_crop_372x372_bin_62x62.tif",2.0); Hb,Wb,NW=Yb.shape
validb=rd.valid_mask(rawb)
rawf=tifffile.imread(D+"KTN_014_s2_fin_crop_372x372.tif")
Yf=np.moveaxis(rawf.astype(np.float64),0,-1); H,W,_=Yf.shape
# --- (a) nasycenie
satf=(rawf>=65535)
blk_any=satf.reshape(NW,Hb,BIN,Wb,BIN).any((2,4)); blk_all=satf.reshape(NW,Hb,BIN,Wb,BIN).all((2,4))
flag_b=(rawb>=65535)|(rawb==0)
partial=blk_any&~flag_b
print(f"nasycone wartości full: {satf.sum()} ({satf.mean():.2%}); bloków zbinowanych z >=1 nasyconym subpikselem: {blk_any.sum()}; "
      f"oznaczonych jako nieważne w zbinowanym: {flag_b.sum()}; CZĘŚCIOWO nasyconych a nieoznaczonych: {partial.sum()} ({partial.sum()/blk_any.sum():.1%})")
fr=np.flatnonzero(partial.sum((1,2))>0); print("klatki z częściowym nasyceniem:",fr.min()*2,"-",fr.max()*2,"deg; liczba klatek",len(fr))
pf=partial.sum((1,2)); print("top klatki (ω, #bloków):",[(int(i*2),int(pf[i])) for i in np.argsort(-pf)[:6]])
cl_b=np.kron(clean,np.ones((BIN,BIN),bool))
validf=rd.valid_mask(rawf)&cl_b[...,None]
print("ważne wartości full w czystych pikselach:",validf[cl_b].mean())
# --- (b) mapa wyniku PC1 w pełnej rozdzielczości
T("residua full")
Rf,_=rd.residuals_vs_common(Yf,validf,common=common)
T("residua gotowe")
score=Rf@comp0
w=(validf.sum(-1)>=100)&cl_b
a=np.deg2rad(alpha); st,su=40.0,1.0; K=int(3*st)
dy,dx=np.mgrid[-K:K+1,-K:K+1]
tt=np.cos(a)*dx+np.sin(a)*dy; uu=-np.sin(a)*dx+np.cos(a)*dy
ker=np.exp(-tt**2/(2*st**2)-uu**2/(2*su**2))
num=fftconvolve(np.where(w,score,0),ker,mode="same"); den=fftconvolve(w.astype(float),ker,mode="same")
sm=np.where(den>1e-3*den.max(),num/np.maximum(den,1e-12),np.nan)
okm=w&np.isfinite(sm)
ff=dt.fraction_unclipped(sm,okm)
np.save("frac_full.npy",ff)
for step in (6,12,24):
    lat=dt.lattice_mask(H,W,step)&okm
    b=dt.bimodality(ff[lat]); print(f"full-res fraction: step {step} n={b['n']} dip={b['dip']:.4f} p={b['p']:.3g} dBIC(1->2)={b['bic'][1]-b['bic'][0]:.0f} dBIC(2->3)={b['bic'][2]-b['bic'][1]:.0f} dolina={b['valley_ratio']:.2f}")
q=np.nanpercentile(ff[okm],[1,5,25,50,75,95,99,99.9]); print("kwantyle ułamka (full):",np.round(q,2))
print("udział pikseli ff>0.8:",(ff[okm]>0.8).mean(),"ff>1:",(ff[okm]>1.0).mean())
# --- (c) profil amplitudy w poprzek pasków
def amp_profile(Y,valid,du,half):
    cen,prof,msk,cnt=dt.cross_stripe_profiles(Y,valid,alpha,half_length=half,du=du)
    Amp=np.zeros(len(cen))
    for i in range(len(cen)):
        k=msk[i]; A_=np.column_stack([common,np.ones(NW)])[k]
        c,*_=np.linalg.lstsq(A_,prof[i,k],rcond=None); r_=prof[i,k]-A_@c
        Amp[i]=r_@comp0[k]
    return cen,prof,msk,cnt,Amp
cenF,profF,mskF,cntF,AF=amp_profile(Yf,validf,1.0,90)
validb2=validb&clean[...,None]
cenB,profB,mskB,cntB,AB=amp_profile(Yb,validb2,1.0,15)
if np.nanskew(AB)<0 if hasattr(np,"nanskew") else False: pass
sgn=np.sign(np.corrcoef(np.interp(cenB,cenF/BIN,AF),AB)[0,1]); 
np.savez("cross_amp.npz",cenF=cenF,AF=AF,cenB=cenB,AB=AB,cntF=cntF)
def peaks(c,A,sc_):
    A=A-np.median(A); 
    if np.nanpercentile(A,99)<-np.nanpercentile(A,1): A=-A
    pk,pr=find_peaks(A,prominence=0.35*np.nanpercentile(A,99.5),distance=int(4*sc_))
    return pk,A
pkF,AFn=peaks(cenF,AF,BIN); pkB,ABn=peaks(cenB,AB,1)
print("piki full:",len(pkF),"wysokości (mediana, p90)",np.median(AFn[pkF]),np.percentile(AFn[pkF],90),"| piki zbinowane:",len(pkB),np.median(ABn[pkB]),np.percentile(ABn[pkB],90))
print("stosunek wysokości pików full/binned (mediana):",np.median(AFn[pkF])/np.median(ABn[pkB]))
# FWHM
def fwhm(c,A,i):
    h=A[i]/2; l=i
    while l>0 and A[l]>h: l-=1
    r=i
    while r<len(A)-1 and A[r]>h: r+=1
    return c[r]-c[l]
fw=[fwhm(cenF,AFn,i) for i in pkF]; print("FWHM pików full [px orig]: mediana",np.median(fw),"zakres",np.min(fw),np.max(fw)," okres:",np.median(np.diff(cenF[pkF])))
# --- (d) serie orientacji
T("fit_series start")
model=of.ConeModel(ec.MasterPattern(MASTER),th,False,sigma_conv_deg=sgm)
sel=np.arange(0,len(cenF),2)
rows=[]
for s in range(0,len(sel),40):
    idx=sel[s:s+40]
    r=dt.fit_series(model,g_ref,profF[idx],mskF[idx],BAND,VAR,VB,sense=SENSE)
    rows.append(r); T(f"fit_series {s+len(idx)}/{len(sel)}")
ser=pd.concat(rows,ignore_index=True); ser.insert(0,"u_px",cenF[sel]); ser["amp"]=AFn[sel]
ser.to_csv("series_full.csv",index=False)
T("done")
