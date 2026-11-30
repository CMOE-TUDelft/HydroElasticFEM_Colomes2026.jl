import numpy as np
from scipy.optimize import brentq
g,H,m,C,T=9.8,10.0,0.01,0.49,0.0
K=lambda k: g+T*k**2+C*k**4
Mf=lambda k: 1/(k*np.tanh(k*H))
dMf=lambda k: -(np.tanh(k*H)+k*H/np.cosh(k*H)**2)/(k*np.tanh(k*H))**2
def k0(w): return brentq(lambda k: K(k)-w**2*(m+Mf(k)),1e-6,50)
def D0p(w):
    k=k0(w); return 2*T*k+4*C*k**3-w**2*dMf(k)
def kc(wr): return k0(wr)  # bare branch crosses wr at k0(wr)
# universal c(tau): profile p(u) ~ w/(u^2+w^2) exp(-(tau/pi)(atan(u/w)+pi/2)), w=1
def c_of_tau(tau):
    u=np.linspace(-200*max(1,tau),50,400001)
    p=1/(u**2+1)*np.exp(-(tau/np.pi)*(np.arctan(u)+np.pi/2))
    i=np.argmax(p); half=p[i]/2
    left=u[:i][p[:i]<half][-1]; right=u[i:][p[i:]<half][0]
    return (right-left)/2, u[i]
