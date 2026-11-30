"""Convergence of the periodic-supercell tests of configuration L (Section 6.1.2).

Reads data/exp_pro/L1-5/errors.csv (band edges, test V4) and
data/exp_pro/L1-6/errors.csv (spacing sweep, test V5) and writes
plots/paper/fig_lattice_convergence.{pdf,png}.

(a) band edges, max of the relative errors of omega_Gamma and omega_X, (b) gap
omega_Gamma - omega_X, against elements per plate wavelength, a = 1 m: colour = T_rho,
marker = order p. Dashed: reference slopes 2(p-1). Grey band: round-off level of the
pole search (scaled by omega_r/gap in (b)). (c) relative error of the gap on the finest
mesh against the spacing a at fixed loading.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(REPO, "data", "exp_pro")
OUT = os.path.join(REPO, "plots", "paper")
# lambda_p(omega_r)/a of the reference line array (L1-5 header): T_rho = 0 and 9.8
EPC_TO_EPW = {0.0: 2.29, 9.8: 3.26}
FLOOR = {"edges": 3e-10, "gap": 1e-8}

# categorical slots 1-2 of the dataviz reference palette (validated, light surface)
COLOUR = {0.0: "#2a78d6", 9.8: "#eb6834"}
MARKER = {2: "o", 3: "s"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def err_edges(r):
    return max(float(r["err_X"]), float(r["err_gamma"]))


def err_gap(r):
    return float(r["err_gap"])


def ladder(rs, f, T, p):
    sel = sorted((float(r["elements_per_cell"]), f(r)) for r in rs
                 if float(r["T_ρ"]) == T and int(r["order"]) == p)
    return [n * EPC_TO_EPW[T] for n, _ in sel], [e for _, e in sel]


def style(ax, ylabel, xlog_ticks=None):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    if xlog_ticks is not None:
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xlog_ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK)


def slope(ax, x0, y0, order, x1):
    """Dashed reference line of slope -order from (x0, y0) to x1, labelled at its end."""
    y1 = y0 * (x1 / x0) ** (-order)
    ax.plot([x0, x1], [y0, y1], ls=(0, (4, 3)), color=MUTED, lw=1.0, zorder=1)
    ax.text(x1 * 1.06, y1, f"{order}", fontsize=8, color=MUTED, va="center")


def main():
    r15 = rows(os.path.join(EXP, "L1-5", "errors.csv"))
    r16 = rows(os.path.join(EXP, "L1-6", "errors.csv"))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
    for ax, f, key, ylab, tag in ((axs[0], err_edges, "edges", r"error of $\omega_\Gamma$, $\omega_X$", "(a)"),
                                  (axs[1], err_gap, "gap", r"error of $\omega_\Gamma-\omega_X$", "(b)")):
        style(ax, ylab, [10, 20, 40, 80, 160])
        ax.axhspan(1e-14, FLOOR[key], color="#f1f1ef", zorder=0, lw=0)
        for T in (0.0, 9.8):
            for p in (2, 3):
                x, y = ladder(r15, f, T, p)
                ax.plot(x, y, color=COLOUR[T], lw=2, marker=MARKER[p], ms=5,
                        mfc=COLOUR[T] if p == 3 else "white", mec=COLOUR[T], mew=1.4, zorder=3)
        x2, y2 = ladder(r15, f, 0.0, 2)
        slope(ax, x2[0], y2[0] * 2.2, 2, x2[-1])
        x3, y3 = ladder(r15, f, 0.0, 3)
        slope(ax, x3[0], y3[0] * 2.2, 4, x3[2])
        ax.set_xlabel(r"elements per $\lambda_p(\omega_r)$", fontsize=8.5, color=INK)
        ax.set_ylim(1e-13 if key == "edges" else 1e-11, 1e-1)
        ax.text(0.02, 0.98, tag, transform=ax.transAxes, fontsize=9, va="top", color=INK)
    axs[0].text(160, FLOOR["edges"] / 3, "floor", fontsize=8, color=MUTED, va="top", ha="right")

    ax = axs[2]
    style(ax, r"error of $\omega_\Gamma-\omega_X$", [0.25, 0.5, 1.0])
    for T in (0.0, 9.8):
        for p in (2, 3):
            sel = [r for r in r16 if float(r["T_ρ"]) == T and int(r["order"]) == p]
            finest = max(float(r["elements_per_cell"]) for r in sel)
            pts = sorted((float(r["a"]), err_gap(r)) for r in sel if float(r["elements_per_cell"]) == finest)
            ax.plot([a for a, _ in pts], [e for _, e in pts], color=COLOUR[T], lw=2, marker=MARKER[p], ms=5,
                    mfc=COLOUR[T] if p == 3 else "white", mec=COLOUR[T], mew=1.4, zorder=3)
    ax.set_xlabel(r"spacing $a$ (m)", fontsize=8.5, color=INK)
    ax.set_ylim(3e-12, 1e-1)
    ax.text(0.02, 0.98, "(c)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    h = [Line2D([], [], color=COLOUR[T], lw=2, label=rf"$T_\rho={T:g}$") for T in (0.0, 9.8)]
    h += [Line2D([], [], color=INK, lw=0, marker="o", mfc="white", mec=INK, label=r"$p=2$"),
          Line2D([], [], color=INK, lw=0, marker="s", mfc=INK, mec=INK, label=r"$p=3$")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, fontsize=7.5, frameon=False)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_lattice_convergence.{ext}"), dpi=300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
