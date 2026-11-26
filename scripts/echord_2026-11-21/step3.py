import sys, os; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import MASTER_SLIM, DATA, RESULTS
os.chdir(RESULTS)  # wejścia/wyjścia pośrednie (ref.npz, binned_chain.npz, ...) w results/
import sys, numpy as np
import echord_cone as ec, orient_fit as of
from scipy.spatial.transform import Rotation as Rot
MASTER=str(MASTER_SLIM)
r=np.load("ref.npz"); g_ref=r["g_ref"]; th=float(r["th_hat"]); sg=float(r["sg_hat"]); VB=int(r["VB"])
mp=ec.MasterPattern(MASTER); model=of.ConeModel(mp,th,False,sigma_conv_deg=sg)
VAR=of.pseudo_variants(); NW=180
def mu_hat(G,spec):
    P=of.make_projector(NW,spec,np.ones(NW,bool))
    m=model.profiles(np.asarray(G).reshape(-1,3,3),0.0,+1)@P.T
    return m/np.linalg.norm(m,axis=1,keepdims=True)
gm=VAR[VB]@g_ref
def rotG(g,rotvec_deg): return g@Rot.from_rotvec(np.deg2rad(rotvec_deg)).as_matrix()
for lab,spec in [("pasmo 21-60",[(21,60)]),("pełne (bg 3)",3)]:
    print("=====",lab)
    base=mu_hat(gm[None],spec)[0]
    # czyste warianty
    Vg=np.einsum("vij,jk->vik",VAR,gm); M=mu_hat(Vg,spec)-base
    print("|D| czystego wariantu V_j (s=1):",{f"V{j}":round(float(np.linalg.norm(M[j])),3) for j in range(1,6)})
    # obroty 0.129 deg
    amp=0.129
    for nm,v in [("x",[1,0,0]),("y",[0,1,0]),("z",[0,0,1])]:
        d=mu_hat(rotG(gm,np.array(v)*amp)[None],spec)[0]-base
        print(f"obrót {amp}° wokół {nm}: |D| = {np.linalg.norm(d):.4f}")
    dm=np.array([0.023,-0.027,0.080]); dm_p=np.array([0.045,-0.051,0.100])
    for nm,v in [("zmierzony d (piksele) 0.087°",dm),("zmierzony δ (profile) 0.121°",dm_p),
                 ("kierunek d, amp 0.129°",dm/np.linalg.norm(dm)*0.129)]:
        d=mu_hat(rotG(gm,v)[None],spec)[0]-base
        print(f"obrót {nm}: |D| = {np.linalg.norm(d):.4f}")
    # liniowość / jakobian: |J| na deg
    for nm,v in [("x",[1,0,0]),("y",[0,1,0]),("z",[0,0,1])]:
        d=mu_hat(rotG(gm,np.array(v)*0.01)[None],spec)[0]-base
        print(f"  |dμ̂/dθ| wokół {nm}: {np.linalg.norm(d)/0.01:.3f} na stopień")
    # kontrola szumu referencyjnej niedokładności: zmiana wariantu vs wariant z obrotem 0.129 wokół osi
