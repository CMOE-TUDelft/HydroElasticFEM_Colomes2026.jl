"""Exact lattice bands against the homogenised local branches, Table 1 parameters.
Writes plots/paper/discrete_vs_homogenised_bands.png."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
g,H,m,C=9.8,10.0,0.01,0.49; a=1.0; mr=0.01; wr=10.0; kr=mr*wr**2
from scipy.optimize import brentq
N=4000; n=np.arange(-N,N+1)
def D(k,w,T):
    k=np.abs(k); out=np.full(k.shape,-np.inf); z=k>1e-12; kk=k[z]
    out[z]=g+T*kk**2+C*kk**4-w**2*(m+1/(kk*np.tanh(kk*H))); return out
def F(w,q,T): return 1/(w**2*mr)-1/kr-np.sum(1.0/D(q+2*np.pi*n/a,w,T))/a
def roots(q,T,ws):
    f=np.array([F(w,q,T) for w in ws]); r=[]
    for i in range(len(ws)-1):
        if np.isfinite(f[i]*f[i+1]) and f[i]*f[i+1]<0:
            x=brentq(F,ws[i],ws[i+1],args=(q,T),xtol=1e-12)
            if abs(F(x,q,T))<1e-6*(1+abs(f[i])+abs(f[i+1])): r.append(x)
    return r
def homog(k,T):
    K=g+T*k**2+C*k**4; A=m+1/(k*np.tanh(k*H)); Sx=K+wr**2*(A+mr/a); d=np.sqrt(Sx**2-4*wr**2*K*A)
    return np.sqrt((Sx-d)/(2*A)),np.sqrt((Sx+d)/(2*A))
fig,axs=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for ax,T,lab in zip(axs,[0.0,9.8],[r"$T_\rho=0$",r"$T_\rho=9.8\,\mathrm{m^3\,s^{-2}}$"]):
    qs=np.linspace(2e-3,np.pi/a,161); ws=np.linspace(6,13,3501)
    Q=[];W=[]
    for q in qs:
        for x in roots(q,T,ws): Q.append(q*a/np.pi); W.append(x)
    kk=np.linspace(2e-3,np.pi/a,800); wm,wp=homog(kk,T)
    ax.plot(kk*a/np.pi,wm,'C0--',lw=1.2,label='homogenised (local)')
    ax.plot(kk*a/np.pi,wp,'C0--',lw=1.2)
    ax.plot(Q,W,'k.',ms=2.2,label='exact discrete lattice')
    wG=brentq(lambda w:1/(w**2*mr)-1/kr-np.sum(1.0/D(2*np.pi*n[n!=0]/a,w,T))/a,5,wr-1e-9)
    lo=max(w for q,w in zip(Q,W) if w<wG-1e-6 and w>9)
    ax.axhspan(lo,wG,color='C1',alpha=0.3,lw=0,label='complete gap (exact)')
    ax.axhline(wr,color='gray',lw=0.6,ls=':')
    ax.set_xlim(0,1); ax.set_ylim(6,13); ax.set_xlabel(r'$qa/\pi$'); ax.set_title(lab,fontsize=10)
    print(T,lo,wG)
axs[0].set_ylabel(r'$\omega$ (rad s$^{-1}$)'); axs[0].legend(fontsize=8,loc='lower right')
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","plots","paper"); os.makedirs(out,exist_ok=True)
fig.tight_layout(); fig.savefig(os.path.join(out,"discrete_vs_homogenised_bands.png"),dpi=200)
