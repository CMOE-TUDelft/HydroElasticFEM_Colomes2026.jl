"""Convergence of the three-dimensional tests (Section 6.1.4).

Reads data/exp_pro/L3-2/points.csv (point resonator, test V10, p = 2) and
data/exp_pro/L3-3/frequencies.csv, zeta_sweep.csv (capture width, test V11, p = 3) and writes
plots/paper/fig_3D_convergence.{pdf,png}.

(a) change of the driving-point compliance G_h(x_r, x_r) between successive
grading levels, relative to the finest level, against h_min/lambda_p of the finer level; colour and marker = C_rho/g.
(b) relative difference of |G_h| with the attachment on a cell edge or in a cell interior
from the attachment on a node, C_rho = 0.05 g. Dashed: reference slope 2(p-1) = 2.
(c) errors of test V11 against the frequency; dotted: renormalised resonance.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(REPO, "data", "exp_pro")
OUT = os.path.join(REPO, "plots", "paper")
OMEGA_TILDE = 9.9506

# categorical slots 1-5 of the dataviz reference palette (validated, light surface);
# slots 3-5 are below 3:1 contrast, so every series also has its own marker
STIFF = [(0.05, "#2a78d6", "o"), (0.005, "#eb6834", "s"), (0.0005, "#1baf7a", "^")]
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax, ylabel, xlabel):
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK)


def hticks(ax, ns):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1 / n for n in ns]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"1/{n}" for n in ns]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.invert_xaxis()


def slope(ax, x0, y0, order, x1):
    """Dashed reference line of slope order (error ~ h^order) from (x0, y0) to x1, labelled at its end."""
    y1 = y0 * (x1 / x0) ** order
    ax.plot([x0, x1], [y0, y1], ls=(0, (4, 3)), color=MUTED, lw=1.0, zorder=1)
    ax.text(x1 * 0.92, y1, f"{order}", fontsize=8, color=MUTED, va="center")


def main():
    pts = rows(os.path.join(EXP, "L3-2", "points.csv"))
    lv = defaultdict(dict)
    for r in pts:
        lv[float(r["C_over_g"])][r["level"]] = r
    freq = rows(os.path.join(EXP, "L3-3", "frequencies.csv"))
    opt = defaultdict(float)
    for r in rows(os.path.join(EXP, "L3-3", "zeta_sweep.csv")):
        w = float(r["ω"])
        opt[w] = max(opt[w], abs(float(r["optical_residual"])))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), constrained_layout=True)

    ax = axs[0]
    style(ax, r"change of $G_h(\mathbf{x}_r,\mathbf{x}_r)$", r"$h_{\min}/\lambda_p$ (finer level)")
    hticks(ax, [32, 64, 128])
    for c, col, m in STIFF:
        L = lv[c]
        ks = sorted(L, key=lambda k: -float(L[k]["hmin"]))
        g = {k: complex(float(L[k]["re_G"]), float(L[k]["im_G"])) for k in ks}
        x = [float(L[b]["hmin"]) / float(L[b]["lambda_p"]) for b in ks[1:]]
        y = [abs(g[b] - g[a]) / abs(g[ks[-1]]) for a, b in zip(ks, ks[1:])]
        ax.plot(x, y, color=col, lw=2, marker=m, ms=5, mfc=col, mec=col, zorder=3,
                label=rf"$C_\rho={c:g}g$")
    slope(ax, 1 / 32, 1.2e-2, 2, 1 / 128)
    ax.set_ylim(3e-4, 3e-2)
    ax.legend(fontsize=7, frameon=False, loc="lower left", handlelength=1.6)
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    ax = axs[1]
    style(ax, r"change of $|G_h|$ with the attachment", r"$h_{\min}/\lambda_p$")
    hticks(ax, [16, 32, 64, 128])
    L = lv[0.05]
    ks = sorted(L, key=lambda k: -float(L[k]["hmin"]))
    x = [float(L[k]["hmin"]) / float(L[k]["lambda_p"]) for k in ks]
    for col, colour, m, lab in (("abs_G_interior", INK, "s", "cell interior"), ("abs_G_edge", MUTED, "D", "cell edge")):
        y = [abs(float(L[k][col]) / float(L[k]["abs_G"]) - 1) for k in ks]
        ax.plot(x, y, color=colour, lw=2, marker=m, ms=5, mfc=colour, mec=colour, zorder=3, label=lab)
    slope(ax, 1 / 16, 4e-2, 2, 1 / 128)
    ax.set_ylim(3e-5, 1e-1)
    ax.legend(fontsize=7, frameon=False, loc="lower left", handlelength=1.6)
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    ax = axs[2]
    style(ax, "error (V11)", r"$\omega$ (rad/s)")
    w = [float(r["ω"]) for r in freq]
    series = [
        (r"$|\operatorname{Im}G_h/\gamma_r-1|$", [abs(float(r["err_ImG"])) for r in freq], "#2a78d6", "o"),
        (r"$|C^+_h/(\mathrm{i}\gamma_r)-1|$", [abs(float(r["err_Cplus"])) for r in freq], "#eb6834", "s"),
        (r"frame $|C^-/C^+|$", [abs(float(r["reflection"])) for r in freq], "#1baf7a", "^"),
        ("optical theorem", [opt[x] for x in w], "#eda100", "D"),
    ]
    for lab, y, col, m in series:
        ax.plot(w, y, color=col, lw=1.6, marker=m, ms=4, mfc=col, mec=col, zorder=3, label=lab)
    ax.axvline(OMEGA_TILDE, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.text(OMEGA_TILDE + 0.02, 1.5e-2, r"$\widetilde\omega$", fontsize=8, color=MUTED, va="top")
    ax.set_ylim(1e-5, 2e-2)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", ncol=2, columnspacing=0.6, handlelength=1.4)
    ax.text(0.02, 0.98, "(c)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_3D_convergence.{ext}"), dpi=300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
