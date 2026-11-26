"""Doc-exact router simulation, rivals constructed from the profile.

route_kernel: sc = sqrt(softplus(logit)); picks = the 6 largest sc; w = sc / sum(top-6 sc).
Gate: logit_i = a_i s + sqrt(1-a_i^2) u_i (single shared factor s, per-expert noise u_i).

Picks depend only on the SPREAD of the logits, so the top-6 is constructed from the profile instead of
calibrating an absolute threshold:
  * which six experts are picked: the first six of the key  x_e = u_e / p_e  (u_e ~ U(0,1) iid)  -- this is a
    'noisy max' with a Gumbel-like perturbation of size proportional to 1/p_e, so the top-six set of a layer
    comes out close to the profile by construction (hot experts appear more often);
  * their RELATIVE scores: the expected order statistics of 6 standard normals, plus sqrt(r) * s for the
    shared factor, plus each pick's own sqrt(1-r) * N(0,1) deviation.
Every expert's pick rate is therefore ~p_e*6 and the column law (hot at the top, cold at the bottom, no
double-counting) is consistent across the layers.
"""
import numpy as np, math, sys
sys.path.insert(0,'/tmp/dropexp')
_rng=np.random.default_rng(20261118)
def _order_means(n=6,N=4_000_000):
    x=np.sort(_rng.standard_normal((N,n)),axis=1); return x.mean(axis=0)
_EORD=_order_means()

def draw(p,rho,n=200000,seed=1):
    p=np.clip(np.asarray(p,dtype=float),1e-300,None); p=p/p.sum()
    rng=np.random.default_rng(seed)
    L=len(p)
    X=rng.random((n,L))/p[None,:]
    rows=np.argsort(X,axis=1)[:,:6]
    s=rng.standard_normal((n,1)); own=rng.standard_normal((n,6))
    ref=_EORD[::-1]
    logit=ref[None,:]+math.sqrt(rho)*s+math.sqrt(1.0-rho)*own
    sc=np.sqrt(np.log1p(np.exp(np.clip(logit,-60,60))))
    return rows, sc/sc.sum(axis=1,keepdims=True)
