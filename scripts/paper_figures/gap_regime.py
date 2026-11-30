"""Complete stop band of a floating line array vs lattice spacing a, at fixed loading M_r=n0 m_rho_r.
Exact Bloch condition 1/alpha = S(q,w) (eq. bloch_condition, density-normalised), Table 1 parameters.
Writes data/exp_pro/theory/gap_regime.json, read by fig_lattice_design.py."""
import os, json, numpy as np
from scipy.optimize import brentq
g,H,m,C,wr,Mr=9.8,10.0,0.01,0.49,10.0,0.01
def D(k,w,T):
    k=np.abs(k); out=np.full(k.shape,-np.inf); nz=k>1e-12; kk=k[nz]
    out[nz]=g+T*kk**2+C*kk**4-w**2*(m+1/(kk*np.tanh(kk*H))); return out
def run(a,T,nq=81,nw=5000):
    mr=Mr*a; kr=mr*wr**2; N=int(4000*max(1,a)); n=np.arange(-N,N+1); nn=n[n!=0]
    inva=lambda w:1/(w**2*mr)-1/kr
    S=lambda q,w:np.sum(1.0/D(q+2*np.pi*n/a,w,T))/a
    Sp0=lambda w:np.sum(1.0/D(2*np.pi*nn/a,w,T))/a
    wG=brentq(lambda w:inva(w)-Sp0(w),0.5*wr,wr*(1-1e-12),xtol=1e-13)
    PiL=kr*Sp0(wr)
    ws=np.linspace(0.6*wr,wG*(1-1e-9),nw); lo=-np.inf
    for q in np.linspace(1e-4,np.pi/a,nq):
        F=np.array([inva(w)-S(q,w) for w in ws]); s=np.sign(F)
        idx=np.where((s[:-1]*s[1:]<0)&np.isfinite(F[:-1])&np.isfinite(F[1:]))[0]
        for i in idx:
            r=brentq(lambda w:inva(w)-S(q,w),ws[i],ws[i+1],xtol=1e-13)
            if abs(inva(r)-S(q,r))<1e-6*(abs(F[i])+abs(F[i+1])+1): lo=max(lo,r)
    # Liu-style: local lower branch truncated at q=pi/a
    k=np.pi/a; K=g+T*k**2+C*k**4; A=m+1/(k*np.tanh(k*H)); Sx=K+wr**2*(A+Mr)
    wtr=np.sqrt((Sx-np.sqrt(Sx**2-4*wr**2*K*A))/(2*A))
    return dict(a=a,T=T,wX=lo,wG=wG,PiL=PiL,gap=(wG-lo)/wr,trunc=(wr-wtr)/wr)
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","data","exp_pro","theory"); res=[]
for T in (0.0,9.8):
    for a in (0.25,0.35,0.5,0.7,0.85,1.0,1.1):
        r=run(a,T); res.append(r); print(json.dumps({k:(round(v,6) if isinstance(v,float) else v) for k,v in r.items()}),flush=True)
json.dump(res,open(f"{out}/gap_regime.json","w"),indent=1)
