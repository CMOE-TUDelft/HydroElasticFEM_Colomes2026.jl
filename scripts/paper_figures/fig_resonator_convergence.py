"""Convergence of the resonator tests of configuration A (Section 6.1.1).

Reads data/exp_pro/L1-3/errors.csv (single resonator, tests V1) and
data/exp_pro/L1-4/errors.csv (finite arrays, test V3) and writes
plots/paper/fig_resonator_convergence.{pdf,png}.

(a) renormalised resonance, (b) half-power bandwidth: T_rho = 0, colour = attachment
and damping, marker = order p; (c) transmission of an array of N = 10 resonators,
p = 3, maximum over the damping ratios. Dashed: reference slopes 2(p-1).
Grey band: errors below 1e-6, where extraction and round-off set the error.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(REPO, "data", "exp_pro")
OUT = os.path.join(REPO, "plots", "paper")
FLOOR = 1e-6
# lambda_p(omega_r)/a of the reference line array (L1-5 header): T_rho = 0 and 9.8
EPC_TO_EPW = {0.0: 2.29, 9.8: 3.26}

# categorical slots 1-3 of the dataviz reference palette (validated, light surface)
CASES = [  # (c/c_crit, snap, label, colour)
    (0.0, "node", r"node, $c=0$", "#2a78d6"),
    (1.0, "node", r"node, $c=c_{\rm crit}$", "#eb6834"),
    (0.0, "midelement", r"element midpoint, $c=0$", "#1baf7a"),
]
MARKER = {2: "o", 3: "s"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ladder(rs, col, **eq):
    sel = [r for r in rs if all(float(r[k]) == v if isinstance(v, float) else r[k] == v for k, v in eq.items())]
    pts = sorted({(float(r["elements_per_wavelength"]), float(r[col])) for r in sel})
    return [p[0] for p in pts], [p[1] for p in pts]


def style(ax, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhspan(1e-13, FLOOR, color="#f1f1ef", zorder=0, lw=0)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 40, 80]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"elements per $\lambda_p(\omega_r)$", fontsize=8.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK)


def slope(ax, x0, y0, order, x1):
    """Dashed reference line of slope -order from (x0, y0) to x1, labelled at its end."""
    y1 = y0 * (x1 / x0) ** (-order)
    ax.plot([x0, x1], [y0, y1], ls=(0, (4, 3)), color=MUTED, lw=1.0, zorder=1)
    ax.text(x1 * 1.06, y1, f"{order}", fontsize=8, color=MUTED, va="center")


def main():
    r13 = [r for r in rows(os.path.join(EXP, "L1-3", "errors.csv")) if float(r["n_omega"]) == 0]
    r14 = [r for r in rows(os.path.join(EXP, "L1-4", "errors.csv")) if r["sweep"] == "check"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
    for ax, col, ylab, tag in ((axs[0], "err_omega", r"error of $\widetilde\omega_r$", "(a)"),
                               (axs[1], "err_width", "error of the bandwidth", "(b)")):
        style(ax, ylab)
        for c, snap, lab, colour in CASES:
            for p in (2, 3):
                x, y = ladder(r13, col, **{"T_ρ": 0.0, "c_factor": c, "snap": snap, "order": str(p)})
                ax.plot(x, y, color=colour, lw=2, marker=MARKER[p], ms=5,
                        mfc=colour if p == 3 else "white", mec=colour, mew=1.4, zorder=3)
        x2, y2 = ladder(r13, col, **{"T_ρ": 0.0, "c_factor": 0.0, "snap": "node", "order": "2"})
        slope(ax, x2[0], y2[0] * 2.2, 2, x2[-1])
        x3, y3 = ladder(r13, col, **{"T_ρ": 0.0, "c_factor": 0.0, "snap": "midelement", "order": "3"})
        slope(ax, x3[0], y3[0] * 2.2, 4, x3[-1])
        ax.set_ylim(1e-11 if col == "err_omega" else 3e-10, 3e-2)
        ax.text(0.02, 0.98, tag, transform=ax.transAxes, fontsize=9, va="top", color=INK)
    axs[0].text(10.5, 2e-7, "floor", fontsize=8, color=MUTED, va="center")

    ax = axs[2]
    style(ax, r"error of $\mathcal{T}$ (absolute)")
    for T, mk in ((0.0, "s"), (9.8, "D")):
        epc = sorted({float(r["elements_per_cell"]) for r in r14 if float(r["T_ρ"]) == T})
        err = [max(float(r["err_T"]) for r in r14 if float(r["T_ρ"]) == T and float(r["elements_per_cell"]) == n) for n in epc]
        ax.plot([n * EPC_TO_EPW[T] for n in epc], err, color=INK, lw=2, marker=mk, ms=5, mfc=INK, zorder=3,
                label=rf"$T_\rho={T:g}$")
    slope(ax, 4 * EPC_TO_EPW[0.0], 5e-5 * 2.2, 4, 16 * EPC_TO_EPW[0.0])
    ax.set_ylim(1e-8, 3e-3)
    ax.text(0.02, 0.98, "(c)", transform=ax.transAxes, fontsize=9, va="top", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    # one legend for (a)-(b): colour = case, marker = order
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col, lw=2, label=lab) for _, _, lab, col in CASES]
    h += [Line2D([], [], color=INK, lw=0, marker="o", mfc="white", mec=INK, label=r"$p=2$"),
          Line2D([], [], color=INK, lw=0, marker="s", mfc=INK, mec=INK, label=r"$p=3$")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=7.5, frameon=False)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_resonator_convergence.{ext}"), dpi=300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
