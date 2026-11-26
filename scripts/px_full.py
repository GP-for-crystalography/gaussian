import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, time, numpy as np, tifffile
from multiprocessing import Pool
import echord_cone as ec, orient_fit as of, real_data as rd
MASTER=str(MASTER_SLIM)
D=str(DATA)+"/"; BAND=[(21,60)]; VAR=of.pseudo_variants()
ref=np.load("ref.npz"); g_ref=ref["g_ref"]; th=float(ref["th_hat"]); sg=float(ref["sg_hat"]); VB=int(ref["VB"])
clean=np.load("binned_chain.npz")["clean"]
mp=ec.MasterPattern(MASTER); model=of.ConeModel(mp,th,False,sigma_conv_deg=sg) if 'sigma_conv_deg' in of.ConeModel.__init__.__code__.co_varnames else of.ConeModel(mp,th,False)
raw=tifffile.imread(D+"KTN_014_s2_fin_crop_372x372.tif"); Yf=np.moveaxis(raw.astype(float),0,-1); H,W,NW=Yf.shape
valid=rd.valid_mask(raw); cl=np.kron(clean,np.ones((6,6),bool))
Y2,v2=Yf.reshape(-1,NW),valid.reshape(-1,NW); g0=VAR[VB]@g_ref
def work(p):
    keep=v2[p]
    if keep.sum()<60: return np.full(7,np.nan)
    G,R,C=of.variant_scores(model,Y2[p],g0,VAR[[0]],0.0,1,None if keep.all() else keep,BAND,return_cov=True)
    d=rd.rotation_field(G[:1],g0[None])[0]
    return np.r_[d,np.sqrt(np.diag(C[0])),R[0]]
if __name__=="__main__":
    pix=np.flatnonzero(cl.ravel()); t0=time.time()
    out=np.full((H*W,7),np.nan)
    with Pool(2) as pool:
        for i,res in enumerate(pool.imap(work,pix,chunksize=200)):
            out[pix[i]]=res
            if (i+1)%10000==0:
                print(i+1,len(pix),f"{time.time()-t0:.0f}s",flush=True); np.save("px_full_partial.npy",out)
    np.save("px_full.npy",out.reshape(H,W,7)); print("DONE",time.time()-t0,flush=True)
