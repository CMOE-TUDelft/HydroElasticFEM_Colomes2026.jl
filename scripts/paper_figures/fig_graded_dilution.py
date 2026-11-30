"""Fluid dilution of the resonator mass ratio along a frequency-graded population.
Closed-form local model (Sec. 3, eq. anticrossing): sqrt(mu(k_c)), mu = n0 m_r / (m + M_f(k_c)).
Parameters: Table 1 of the manuscript (density-normalised). Writes plots/paper/graded_dilution.{png,pdf}.
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

g, H, m, C, Mr = 9.8, 10.0, 0.01, 0.49, 0.01          # Table 1 (Mr = n0 m_{rho,r})
w_ref = 10.0                                           # reference resonance (Fig. 1)
Mf = lambda k: 1.0 / (k * np.tanh(k * H))

def k_cross(wr, T, Cb=C):
    K = lambda k: g + T * k**2 + Cb * k**4
    return brentq(lambda k: K(k) / (m + Mf(k)) - wr**2, 1e-8, 200.0)

def mu_c(wr, T, Mr_=Mr):
    return Mr_ / (m + Mf(k_cross(wr, T)))

wr = np.geomspace(0.3, 12.0, 400)
hosts = [("Plate, $T_\\rho=0$", 0.0, "#2a78d6", "-"),
         ("Plate, $T_\\rho=9.8$", 9.8, "#eb6834", "--")]
mu_target = mu_c(w_ref, 0.0)                           # keep Fig. 1 hybridisation along the array

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)
for ax in (ax1, ax2):
    ax.axvspan(0.3, 1.3, color="0.92", lw=0, zorder=0)
    ax.axvspan(8.0, 11.0, color="0.92", lw=0, zorder=0)
    ax.set_xscale("log"); ax.set_xlim(0.3, 12)
    ax.set_xlabel("Resonator frequency $\\omega_r$ (rad s$^{-1}$)")
    ax.grid(True, which="major", color="0.88", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

# (a) hybridisation at fixed resonator mass
bound = wr * np.sqrt(Mr / g)                           # limp surface = upper bound
ax1.plot(wr, bound, color="0.15", ls=":", lw=2, label="Upper bound $\\omega_r\\sqrt{n_0m_{\\rho,r}/g}$")
for lab, T, c, ls in hosts:
    ax1.plot(wr, [np.sqrt(mu_c(w, T)) for w in wr], color=c, ls=ls, lw=2, label=lab)
ax1.set_yscale("log"); ax1.set_ylabel("Hybridisation $\\sqrt{\\mu(k_c)}$")
ax1.set_title("(a) Fixed resonator mass, $n_0m_{\\rho,r}=0.01$ m", loc="left", fontsize=10)
ax1.text(0.62, 0.012, "ocean\nwaves", ha="center", fontsize=8, color="0.35")
ax1.text(9.4, 0.012, "Liu et al.\n(2025)", ha="center", fontsize=8, color="0.35")
ax1.set_ylim(0.01, 0.6); ax1.legend(frameon=False, fontsize=8, loc="upper left")

# (b) resonator mass needed to keep the Fig. 1 hybridisation along the array
ax2.plot(wr, mu_target * g / wr**2, color="0.15", ls=":", lw=2, label="Lower bound $\\mu\\,g/\\omega_r^2$")
for lab, T, c, ls in hosts:
    req = [mu_target * (m + Mf(k_cross(w, T))) for w in wr]
    ax2.plot(wr, req, color=c, ls=ls, lw=2, label=lab)
ax2.set_yscale("log"); ax2.set_ylabel("Required $n_0m_{\\rho,r}$ (m)")
ax2.set_title(f"(b) Fixed hybridisation, $\\sqrt{{\\mu}}={np.sqrt(mu_target):.3f}$", loc="left", fontsize=10)
ax2.legend(frameon=False, fontsize=8, loc="upper right")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plots", "paper")
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/graded_dilution.png", dpi=300); fig.savefig(f"{out}/graded_dilution.pdf")

# numbers quoted in the text
print("mu_target", mu_target, "sqrt", np.sqrt(mu_target))
for T in (0.0, 9.8):
    r = (m + Mf(k_cross(1.0, T))) / (m + Mf(k_cross(10.0, T)))
    print(f"T={T}: mass ratio needed omega_r=1 vs 10: {r:.1f}; sqrt(mu) at 1: {np.sqrt(mu_c(1.0,T)):.4f}, at 10: {np.sqrt(mu_c(10.0,T)):.4f}")
    print(f"   at 8: {np.sqrt(mu_c(8.0,T)):.4f}, at 11: {np.sqrt(mu_c(11.0,T)):.4f}")
    print(f"   bound ratio sqrt(mu)/bound at 10: {np.sqrt(mu_c(10.0,T))/(10*np.sqrt(Mr/g)):.3f}; at 1: {np.sqrt(mu_c(1.0,T))/(1*np.sqrt(Mr/g)):.3f}")
for w in (0.5, 1.0):
    for s in (0.1,):
        lb = s**2 * g / w**2
        act = s**2 * (m + Mf(k_cross(w, 0.0)))
        print(f"omega_r={w}: sqrt(mu)={s}: lower bound n0 m_r={lb:.3f} m ({1000*lb:.0f} kg/m^2); Table host H=10: {act:.3f} m ({1000*act:.0f} kg/m^2)")
# limp surface vs plate at 10 rad/s (point D)
print("limp surface sqrt(mu) at 10:", 10*np.sqrt(Mr/g))
