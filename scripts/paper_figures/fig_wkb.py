"""Footprint of the graded arrays against the WKB law (test L2-6, n = 8).

Reads data/exp_pro/L2-6/footprint.csv and writes plots/paper/L2_6_footprint_wkb.png.
"""
import csv, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from footprint_lib import m, Mf, k0, D0p, c_of_tau

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "plots", "paper")
rows = [r for r in csv.DictReader(open(os.path.join(REPO, "data", "exp_pro", "L2-6", "footprint.csv"))) if r['n'] == '8']
sty = {('linear', 'uniform'): ('#2a78d6', 'o', 'linear, uniform'),
       ('exp', 'uniform'): ('#eb6834', 's', 'exponential, uniform'),
       ('linear', 'graded'): ('#1baf7a', '^', r'linear, uniform-$\mu$ loading'),
       ('exp', 'graded'): ('#eda100', 'D', r'exponential, uniform-$\mu$ loading')}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
tt = np.logspace(-1, np.log10(40), 80)
ax[0].plot(tt, [c_of_tau(t)[0] for t in tt], color='#333333', lw=2, label=r'WKB law $c(\Theta)$', zorder=1)
ax[1].plot([0, 1], [0, 1], color='#333333', lw=1, ls='--', zorder=1)
for key, (col, mk, lab) in sty.items():
    Ts, Cs, As, AWs = [], [], [], []
    for r in rows:
        if (r['family'], r['mass']) != key:
            continue
        w = float(r['ω'])
        ell = 500 * w / 10 if key[0] == 'linear' else 500.
        nm = 0.01 if key[1] == 'uniform' else 0.163**2 * (m + Mf(k0(w)))
        tau = np.pi * w**2 * nm * ell / D0p(w)
        Ts.append(tau); Cs.append(float(r["fwhm_2zeta"])); As.append(float(r["absorbed"])); AWs.append(1 - np.exp(-tau))
    ax[0].scatter(Ts, Cs, s=36, marker=mk, facecolor=col, edgecolor='white', linewidth=1, label=lab, zorder=3)
    ax[1].scatter(AWs, As, s=36, marker=mk, facecolor=col, edgecolor='white', linewidth=1, zorder=3)
ax[0].set_xscale('log')
ax[0].set_xlabel(r'opacity $\Theta=\pi\omega^2 n m_{\rho,r}\ell/\mathcal{D}_0^\prime(k_0)$')
ax[0].set_ylabel(r'$c=\mathrm{FWHM}/(2\zeta\ell)$')
ax[0].legend(frameon=False, fontsize=7.5, loc='upper left')
ax[0].set_title('(a) width of the absorption zone', fontsize=9, loc='left')
ax[1].set_xlabel(r'WKB absorbed fraction $1-e^{-\Theta}$')
ax[1].set_ylabel('FE absorbed fraction')
ax[1].set_title('(b) absorbed fraction', fontsize=9, loc='left')
for a in ax:
    a.grid(color='#e6e6e6', lw=0.6); a.set_axisbelow(True)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "L2_6_footprint_wkb.png"), dpi=300)
