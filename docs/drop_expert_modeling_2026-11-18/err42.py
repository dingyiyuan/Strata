import math, json, numpy as np
d=json.load(open('final.json'))
pkill=np.array(d['pkill'])
def rdrop(w6,rho,Neff): return math.sqrt(w6*w6*Neff*2*(1-rho))
def single(r,G):  return math.sqrt(r*r*(1-G)+r*r*G)          # = r
def accumulate(base_rec, drops, G, decays):
    """base_rec: per-drop (w6,rho) relative error on the MoE contribution, NORMALISED to a layer whose own
       recursive sensitivity to h is 1;  returns (independent-part RMS, coherent-part RMS) over the 40 layers"""
    sx=0.0; si=0.0
    for L,dl in enumerate(drops):
        wdec=decays[L]**(2*(39-L))
        sx+=(dl*base_rec)**2*(1-G)*wdec
        si+=dl*base_rec*G*wdec
    return math.sqrt(sx), si
decays=np.linspace(0.76,0.98,40)
masks={'全40层':np.ones(40),'后20层 L20-39':np.r_[np.zeros(20),np.ones(20)],
       '前20层 L0-19':np.r_[np.ones(20),np.zeros(20)],'非关键层(16层)':np.isin(np.arange(40),d['noncrit'])}
print(f"{'w6':>5} {'rho':>5} | " + " | ".join(f"{k:>14}" for k in masks))
rows=[]
for w6 in (0.10,0.11,0.12):
    for rho in (0.5,0.8,0.95):
        cell={}
        for k,m in masks.items():
            sx,si=accumulate(rdrop(w6,rho,200),pkill*m,0.3,decays)
            cell[k]=(sx,si,math.sqrt(sx*sx+si*si))
        rows.append((w6,rho,{k:[round(float(x),3) for x in v] for k,v in cell.items()}))
        print(f"{w6:5.2f} {rho:5.2f} | " + " | ".join(f"{cell[k][0]:5.2f}/{cell[k][1]:5.2f}" for k in masks))
json.dump(rows, open('err40c.json','w'), indent=1)
