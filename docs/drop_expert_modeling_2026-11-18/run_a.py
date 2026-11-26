import numpy as np, math, json, sys
sys.path.insert(0,'/tmp/dropexp')
import exact4
A=np.frombuffer(open('/data/models/dsv41-iq2xxs-pack-real/expert-profile.bin','rb').read(),dtype='<u4').reshape(40,384).astype(float)
NL,NEXP,K=40,384,6
P=A/A.sum(1,keepdims=True)
VT=1596; PER=VT/NL                     # 39.9 slots per layer
RHO=0.5                                 # doc-exact sim, mid correlation (reported band 0/0.5/0.9)
out={}
for L in range(40):
    p=P[L]
    order=np.lexsort((np.arange(NEXP),-A[L]))     # hottest first, index tie-break (as place_experts)
    ns=int(round(PER))
    n_vram=ns-1 if (ns>=2 and ns<NEXP) else ns    # expert_cache keeps one spare slot per layer
    res=np.zeros(NEXP,bool); res[order[:n_vram]]=True
    idx,w=exact4.draw(p,RHO,n=40000,seed=1000+L)
    w6=w[:,5]
    cold6=~res[idx[:,5]]
    out[L]=dict(nslots=ns,n_vram=n_vram,cover=p[order[:ns]].sum(),cover_vram=p[order[:n_vram]].sum(),
                P6cold=float(cold6.mean()), w6_mean=float(w6.mean()), w6_med=float(np.median(w6)),
                lost_frac_coldfloat=float((w6*cold6).mean()))
    print(L, ns, round(out[L]['cover']*100,2), round(out[L]['P6cold']*100,2), round(out[L]['w6_mean'],4))
json.dump({str(k):v for k,v in out.items()}, open('/tmp/dropexp/taskA.json','w'))
