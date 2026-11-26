import numpy as np, math, sys
sys.path.insert(0,'/tmp/dropexp')
import exact4
A=np.frombuffer(open('/data/models/dsv41-iq2xxs-pack-real/expert-profile.bin','rb').read(),dtype='<u4').reshape(40,384).astype(float)
P=A/A.sum(1,keepdims=True); NL,NEXP=40,384
PER=1596/40
res39=np.zeros((NL,NEXP),bool); cov39=np.zeros(NL); nv=[]
for L in range(NL):
    order=np.lexsort((np.arange(NEXP),-A[L]))
    ns=int(round(PER)); n=ns-1; nv.append(n)
    res39[L,order[:n]]=True; cov39[L]=P[L][order[:n]].sum()
print("n_vram:",set(nv)," coverage(39): mean %.4f  L0 %.4f L19 %.4f L20 %.4f L39 %.4f"%(cov39.mean(),cov39[0],cov39[19],cov39[20],cov39[39]))
rho=0.5
Pcold=np.zeros(NL); P5cold=np.zeros(NL); P6hot=np.zeros(NL)
for L in range(NL):
    idx,w=exact4.draw(P[L],rho,n=300000,seed=700+L)
    Pcold[L]=float((~res39[L][idx[:,5]]).mean())
    P5cold[L]=float((~res39[L][idx[:,4]]).mean())
    P6hot[L]=float(res39[L][idx[:,5]].mean())
cfa=1-cov39                       # item-measure cold fraction (the engine's cpu_experts denominator)
# kill rule: first the non-VRAM item among the token's six, walking from the LOWEST-weight slot up
q_layers=np.clip(Pcold/cfa,0,1)   # P(the token's cold item is at slot 6 | one cold item exists)
q=np.clip((Pcold/cfa).mean()*np.ones(NL)*0+np.mean(Pcold/cfa),0,1)
# token-level: token has >=1 cold item w.p. phi
phi=np.clip(cfa.mean(),0,1)
E_occ_independent=sum(q*Pcold[L] for L in range(NL))                 # every layer evaluated
E_occ_occ=sum(phi*0.0 for L in range(NL))
occ=np.array([1.0 if L not in () else 1.0 for L in range(NL)])
# occurrence model: slot 6 exists as a distinct CPU item only when the token has >=2 cold items in that layer
two7=2.0/7.0
cold_items_mean=6*cfa.mean()
print("mean cold items/token (item measure) = %.3f  (engine census floor 17.816)"%cold_items_mean)
print("P(slot6 cold) mean %.4f ; P(slot5 cold) mean %.4f ; cold fraction %.4f"%(Pcold.mean(),P5cold.mean(),cfa.mean()))
print("q = P(6th is the cold item | one cold item) mean %.3f"%np.mean(Pcold/cfa))
np.save('/tmp/dropexp/Pcold39.npy',Pcold); np.save('/tmp/dropexp/cfa.npy',cfa); np.save('/tmp/dropexp/cov39.npy',cov39)
