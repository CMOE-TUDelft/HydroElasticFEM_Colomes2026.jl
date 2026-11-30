"""(a) Complete stop band of a floating line array vs spacing (exact lattice sums from data/exp_pro/theory/gap_regime.json + asymptotic law);
(b) optimal resonator damping ratio in the vertical section. Table 1 parameters. Writes plots/paper/lattice_design.{png,pdf}."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
from scipy.optimize import brentq
g,H,m,C,wr,Mr,mr1=9.8,10.0,0.01,0.49,10.0,0.01,0.01
repo=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..")
out=os.path.join(repo,"plots","paper"); os.makedirs(out,exist_ok=True)
res=json.load(open(os.path.join(repo,"data","exp_pro","theory","gap_regime.json")))
Mf=lambda k:1/(k*np.tanh(k*H)); Mfp=lambda k:-(np.tanh(k*H)+k*H/np.cosh(k*H)**2)/(k*np.tanh(k*H))**2
def kc(T): return brentq(lambda k:(g+T*k**2+C*k**4)/(m+Mf(k))-wr**2,1e-3,50)
def asym(a,T):
    k=np.pi/a; A=m+Mf(k); mu=Mr/A; w02=(g+T*k**2+C*k**4)/A
    n=np.arange(1,20001); K=2*np.pi*n/a
    D=g+T*K**2+C*K**4-wr**2*(m+1/(K*np.tanh(K*H)))
    PiL=Mr*a*wr**2*2*np.sum(1/D)/a
    return mu*wr**2/(w02-wr**2)-PiL/2
cols={0.0:("#2a78d6","-","o","$T_\\rho=0$"),9.8:("#eb6834","--","s","$T_\\rho=9.8$")}
fig,(a1,a2)=plt.subplots(1,2,figsize=(9.6,3.8),constrained_layout=True)
for T,(c,ls,mk,lab) in cols.items():
    r=[x for x in res if x["T"]==T]; a=np.array([x["a"] for x in r]); x=a*kc(T)/np.pi
    aa=np.linspace(0.15,0.9*np.pi/kc(T),120)
    a1.plot(aa*kc(T)/np.pi,[asym(v,T) for v in aa],color=c,ls=ls,lw=2,label=f"Asymptotic law, {lab}")
    a1.plot(x,[v["gap"] for v in r],mk,color=c,ms=6,label=f"Exact lattice, {lab}")
a1.axhline(np.sqrt(1+Mr/m)-1,color="0.15",ls=":",lw=1.5)
a1.text(0.105,0.25,"metaplate in vacuo (homogenised), $\\sqrt{1+n_0m_{\\rho,r}/m_\\rho}-1$",fontsize=8,color="0.25")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_ylim(3e-5,1); a1.set_xlim(0.1,1.05)
a1.set_xticks([0.1,0.2,0.5,1.0]); a1.set_xticklabels(["0.1","0.2","0.5","1"]); a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a1.set_xlabel("Spacing $a\\,k_c/\\pi$"); a1.set_ylabel("Complete stop band $\\Delta\\omega/\\omega_r$")
a1.set_title("(a) Floating line array, $n_0m_{\\rho,r}=0.01$ m",loc="left",fontsize=10); a1.legend(frameon=False,fontsize=7,loc="lower right")
wrs=np.geomspace(0.3,12,300)
for T,(c,ls,mk,lab) in cols.items():
    z=[];b=[]
    for w in wrs:
        k0=brentq(lambda k:g+T*k**2+C*k**4-w**2*(m+Mf(k)),1e-7,100); D0p=2*T*k0+4*C*k0**3-w**2*Mfp(k0)
        kg=mr1*w**2/D0p; z.append((1-np.sqrt(1-4*kg**2))/(4*kg)); b.append(mr1*k0**2/2)
    a2.plot(wrs,z,color=c,ls=ls,lw=2,label=f"$\\zeta_{{\\rm opt}}$, {lab}")
    if T==0.0: a2.plot(wrs,b,color="0.15",ls=":",lw=1.5,label="Bound $m_{\\rho,r}k_0^2/2$, $T_\\rho=0$")
a2.axvspan(0.3,1.3,color="0.92",lw=0,zorder=0); a2.text(0.62,2e-6,"ocean\nwaves",ha="center",fontsize=8,color="0.35")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(0.3,12)
a2.set_xlabel("Resonator frequency $\\omega_r$ (rad s$^{-1}$)"); a2.set_ylabel("Optimal damping ratio $\\zeta_{\\rm opt}$")
a2.set_title("(b) Single resonator, vertical section, $m_{\\rho,r}=0.01$ m$^2$",loc="left",fontsize=10); a2.legend(frameon=False,fontsize=7,loc="upper left")
for ax in (a1,a2):
    ax.grid(True,which="major",color="0.88",lw=0.6); ax.set_axisbelow(True)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
fig.savefig(f"{out}/lattice_design.png",dpi=300); fig.savefig(f"{out}/lattice_design.pdf")
for T in (0.0,9.8):
    for x in [v for v in res if v["T"]==T]: print(T,x["a"],"exact",x["gap"],"asym %.3e"%asym(x["a"],T),"trunc",x["trunc"],"ratio %.2f"%(x["gap"]/x["trunc"]))
print("kc a/pi at a=1:",kc(0.0)/np.pi,kc(9.8)/np.pi)
