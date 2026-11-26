"""Exact P(expert e holds slot r of the top-K), 1-D numerical model.

Model (approximation, stated as such in the report)
  Each expert i draws a per-token latent u_i ~ Uniform(0,1); its hitting score is s_i = u_i^(1/beta_i)
  with beta_i = -ln(p_i)/ln(NEXP)   (p_i = the profile's per-layer hit share).  Then
        P(i is in the top NEXP of its own group) = NEXP/(NEXP+beta_i) = p_i     (exact)
  so marginal hit rates match the profile and hotter experts sit nearer u = 1.
  Rivals' u are iid U(0,1) (no competition structure), so conditionally on u the rivals split into
  (1-u) above and u below, and  slot r  <=>  exactly r-1 rivals are above u.

Numerics
  Integral over t = -ln(1-u) on a two-piece grid: 3000 uniform points in t in (0,1)
  (resolves the mass at u -> 0) + 5000 points in xi = sqrt(t/38) in (0,1] (same density in xi as in
  sqrt(t), resolves u -> 1).  _LAMBDA = (du/dt) dt, sum = 1 to quadrature error.
"""
import numpy as np, math
NEXP,K=384,6
def _grid(n_lo=3000,n_hi=5000):
    t_lo=38.0*(np.arange(n_lo)+0.5)/n_lo; dt=38.0/n_lo
    dt=dt/2.0            # (the two pieces each cover [0,38]; split the weight)
    xi=np.linspace(0.0,1.0,n_hi+1)[1:]
    t_hi=38.0*xi**2
    # xi grid: du = e^{-t} * 76 xi dxi ; xi = sqrt(t/38) -> 76 xi dxi = 2 sqrt(38 t) dt ; write as exp/log
    L_lo=np.exp(-t_lo)*dt
    L_hi=0.5*np.exp(-t_hi)*76.0*xi*(1.0/n_hi)  # dt = 76 xi dxi ; the piece carries half the weight
    return np.concatenate([t_lo,t_hi]), np.concatenate([L_lo,L_hi])
T,LAM=_grid()
_LOG1MU=-T
_LOGU=np.log1p(-np.exp(-T))

def betas(p):
    p=np.clip(np.asarray(p,dtype=float),1e-300,None); p=p/p.sum()
    return np.clip(-np.log(p)/math.log(NEXP),1.0,6.0)

def rank_probs(p,K=K):
    p=np.asarray(p,dtype=float); p=p/p.sum()
    n=len(p); be=betas(p); lp=np.log(p)
    out=np.zeros((n,K))
    for r in range(K):
        above=r; below=n-1-r
        if above==0:   lg=below*_LOGU
        elif below==0: lg=above*_LOG1MU
        else:          lg=np.logaddexp(above*_LOG1MU, below*_LOGU)
        lg=lg-lg.max(); w=np.exp(lg)*LAM
        w/=w.sum()
        dens=np.exp(lp[:,None]+be[:,None]*_LOG1MU[None,:])
        out[:,r]=dens@w
    return out

def mc(p,n=600000,seed=1,K=K):
    p=np.asarray(p,dtype=float); p=p/p.sum()
    rng=np.random.default_rng(seed); be=betas(p)
    s=rng.random((n,len(p)))**(1.0/be[None,:])
    idx=np.argsort(-s,axis=1)[:,:K]
    pr=np.zeros((len(p),K))
    for r in range(K): np.add.at(pr,(idx[:,r],r),1.0)
    return pr/n
