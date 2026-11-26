import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, numpy as np, pandas as pd, tifffile
import echord_cone as ec, orient_fit as of, real_data as rd
MASTER=str(MASTER_SLIM)
D=str(DATA)+"/"; BAND=[(21,60)]; VAR=of.pseudo_variants()
ref=np.load("ref.npz"); g_ref=ref["g_ref"]; th=float(ref["th_hat"]); sg=float(ref["sg_hat"]); clean=ref["clean"]
mp=ec.MasterPattern(MASTER); model=of.ConeModel(mp,th,False,sigma_conv_deg=sg)
raw=tifffile.imread(D+"KTN_014_s2_fin_crop_372x372.tif"); NW=180
satfrac=(raw>=65535).mean((1,2))
# profil wspólny z pełnej rozdzielczości: średnia po czystych pikselach tylko z ważnych subpikseli (klatka po klatce)
cl=np.kron(clean,np.ones((6,6),bool))
v=(raw<65535)&(raw>0)&cl[None]
m_valid=(raw*v).sum((1,2))/np.maximum(v.sum((1,2)),1)       # średnia po ważnych subpikselach w klatce
m_naive=raw[:,cl].mean(1)                                   # średnia z obciętymi
nv=v.sum((1,2))/cl.sum()
def fit(y,mask,label):
    for spec,nm in [(3,"pełne"),(BAND,"pasmo")]:
        Gv,Rv=of.variant_scores(model,y,g_ref,VAR,0.0,+1,mask,spec)
        print(f"{label:34s} {nm:6s} r per V: {np.round(Rv,3)} best V{int(np.argmax(Rv))} r={Rv.max():.4f} (klatek {mask.sum()})")
z=lambda x,k:(x-x[k].mean())/np.linalg.norm(x[k]-x[k].mean())
allk=np.ones(NW,bool)
# zbinowany wspólny jak w notatniku (z-score pikseli, mediana)
fit(ref["common"],allk,"zbinowany wspólny (jak dotąd)")
bad=satfrac>0.01
fit(ref["common"],~bad,"zbinowany, bez 35 klatek >1% sat.")
fit(m_valid,nv>0.5,"pełna rozd., tylko ważne subpiksele")
for thr in (0.0,0.01,0.05):
    k=(satfrac<=thr)&(nv>0.5); 
    fit(m_valid,k,f"pełna rozd., klatki sat<={thr:.0%}")
ser=pd.read_csv("series_full.csv"); mat=ser.amp<0.12*np.percentile(ser.amp,99.5)
print("seria full (profile w poprzek, ważne subpiksele): r_best pasmo, matryca mediana",ser.r_best[mat].median().round(3),"; piki",ser.r_best[ser.amp>0.8*ser.amp.max()].median().round(3))
