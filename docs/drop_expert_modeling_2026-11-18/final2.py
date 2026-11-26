import numpy as np, math, json
A=np.frombuffer(open('/data/models/dsv41-iq2xxs-pack-real/expert-profile.bin','rb').read(),dtype='<u4').reshape(40,384).astype(float)
P=A/A.sum(1,keepdims=True); NL,NEXP=40,384
PER=1596/NL
S=np.sort(P,axis=1)[:,::-1]
def gini(x):
    x=np.sort(x); n=len(x); i=np.arange(1,n+1); return (2*(i*x).sum()/(n*x.sum()))-(n+1)/n
def H(p):
    p=p[p>0]; return -(p*np.log(p)).sum()/math.log(len(p))
rows=[]
for L in range(NL):
    p=P[L]; s=S[L]
    rows.append(dict(L=L,c40=float(s[:40].sum()),c80=float(s[:80].sum()),c120=float(s[:120].sum()),
                     gini=gini(p),H=H(p)))
Pcold=np.load('Pcold39.npy'); cfa=np.load('cfa.npy'); cov=np.load('cov39.npy')
pkill=np.minimum(1.0,6*cfa)
# ---------- B: timing ----------
BASE_MS=42.82; CPU_WAIT=7.32; TOK_S=23.4; TOT_ENTRY=33.8; MS=0.217
def project_chosen(pkave,drop_frac,all_cold=False):
    """drop_frac in [0,1] of the selected layers actually drop; returns (drops, ms, toks, gain%)
       lambda_chosen = the average kill probability over the chosen layers (independent discipline)"""
    return None
engram={1,14}; cand=20; ix={2,8,14,20,24,28,32,36}
unstable=[L for L in range(NL) if rows[L]['c40']<0.52]
noncrit=[L for L in range(NL) if L not in engram and L<cand and L not in ix]
crit=[L for L in range(NL) if L not in noncrit]
def timing(pk):
    d=float(sum(pk[L] for L in range(NL)))
    ms=BASE_MS-CPU_WAIT+MS*(TOT_ENTRY-min(d,TOT_ENTRY))
    return d,ms,1000.0/ms,100.0*((1000.0/ms)/TOK_S-1)
strat=[('全 40 层都丢',list(range(40))),('只丢后 20 层 L20–L39',list(range(20,40))),
       ('只丢前 20 层 L0–L19',list(range(0,20))),('只丢"非关键层"（本文定义）',noncrit)]
tabs=[]
print(f"{'strategy':34s}{'layers':>7}{'drop/λtok':>10}{'ms/tok':>8}{'tok/s':>8}{'gain':>8}")
tabs.append(('BASELINE',0,0.0,BASE_MS,TOK_S,0.0))
for nm,ls in strat:
    d=float(sum(pkill[L] for L in ls)); ms=BASE_MS-CPU_WAIT+MS*(TOT_ENTRY-d)
    ts=1000.0/ms; gain=100.0*(ts/TOK_S-1)
    tabs.append((nm,len(ls),d,ms,ts,gain))
    print(f"{nm:34s}{len(ls):7d}{d:10.2f}{ms:8.2f}{ts:8.2f}{gain:7.2f}%")
# ---------- C: error model with data-derived p levels ----------
p_hi=float(S[:,0].mean())/6.0 ; p_lo=float(S[:,5].mean())/6.0
print("\np at rank1 mean %.4f, rank6 mean %.4f"%(S[:,0].mean(),S[:,5].mean()))
D=5120
def rel(w6,rho,Neff):
    return math.sqrt(w6*w6*Neff*2*(1-rho))
res={}
print("\nper-drop relative error r = w6*sqrt(Neff*2(1-rho)), D=5120:")
for Neff in (50,200,2000):
    for rho in (0.5,0.8,0.95):
        res[(Neff,rho)]=[round(rel(w6,rho,Neff),4) for w6 in (0.09,0.10,0.11,0.12)]
        print("  N_eff=%5d rho=%.2f  w6=[.09 .10 .11 .12] -> %s"%(Neff,rho,res[(Neff,rho)]))
# 40-layer accumulation
def accum(r,G,decay=None):
    d=0.5; n=40; S2=0
    if G==0:
        return d*math.sqrt(n)*r
    ge=0
    for k in range(n):
        f=decay if decay else 1.0
        ge+=f**(2*k)
    return d*math.sqrt(n)*r*math.sqrt(ge)
print("\n40-layer accumulation (r=0.06, N_eff=200, rho=0.8):")
r=rel(0.11,0.8,200)
for G,dc in [(0,None),(0,0.9),(0,0.7),(0.5,0.9),(0.5,1.0),(1,1.0)]:
    print("   G=%s decay=%s -> %.3f (%.1f%%)"%(G,dc,accum(r,G,dc),100*accum(r,G,dc)))
np.save('pkill.npy',pkill)
json.dump(dict(tabs=tabs,rows=rows,Pcold=Pcold.tolist(),cfa=cfa.tolist(),cov=cov.tolist(),pkill=pkill.tolist(),
               engram=sorted(engram),unstable=unstable,noncrit=noncrit,crit=crit,
               per=PER,p_hi=p_hi,p_lo=p_lo), open('final.json','w'), indent=1)
