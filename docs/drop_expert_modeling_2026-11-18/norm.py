"""stdlib-only normal quantile / cdf helpers (numpy only otherwise)."""
import math
P_INV=math.sqrt(2.0/math.pi)
import numpy as _np
def Phi(x):
    x=_np.asarray(x,dtype=float)
    v=0.5*_np.vectorize(math.erfc)(-x/math.sqrt(2.0))
    return float(v) if v.ndim==0 else v
def Phi_fast(x):
    t=1.0/(1.0+0.2316419*abs(x))
    d=P_INV*math.exp(-x*x/2.0)
    p=d*t*(0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
    return 1.0-p if x>0 else p
def phi_nd(x):   # numpy vector
    import numpy as np
    return np.exp(-0.5*x*x)/math.sqrt(2*math.pi)
def Phi_nd(x):
    import numpy as np
    return 0.5*np.vectorize(math.erfc)(-np.asarray(x,dtype=float)/math.sqrt(2.0))
def inv_Phi(p):
    """Inverse normal cdf: reflection + Acklam's rational approximation (rel. error < 1.2e-9)."""
    import math
    if p > 0.5:
        return -inv_Phi(1.0 - p)
    if p == 0.5:
        return 0.0
    a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01]
    c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
    dd=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00]
    pl=0.02425
    if p < pl:
        q=math.sqrt(-2.0*math.log(p))
        t=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])
        u=(((dd[0]*q+dd[1])*q+dd[2])*q+dd[3])*q+1.0
        return t/u
    q=p-0.5
    r=q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)

if __name__=="__main__":
    for p in (1e-6,1e-3,0.016,0.5,0.9,0.99999):
        print(p, inv_Phi(p), Phi(inv_Phi(p)))
    print("Phi(1.8652)=",Phi(1.8652), "1-Phi=",1-Phi(1.8652), "expected",6/384)
