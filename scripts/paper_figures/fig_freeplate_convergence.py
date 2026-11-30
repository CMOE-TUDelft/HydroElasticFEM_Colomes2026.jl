"""Convergence of the free-plate tests of configuration B (Section 6.1.3).

Reads data/exp_pro/L2-1/convergence.csv (transfer compliance, test V7) and
data/exp_pro/L2-4/errors.csv (absorption bound, test V9) and writes
plots/paper/fig_freeplate_convergence.{pdf,png}.

(a) change of G_B between successive meshes, as an equivalent frequency shift
delta_omega/omega, against the mesh parameter n (plotted at the finer mesh); colour and
marker = frequency; dashed: reference slopes 2 and 2(p-1) = 4. (b) change of G_B when
the open water is truncated at 4 or 8 instead of 6 decay lengths. (c) deviation of the
absorbed fraction at critical coupling from the bound against the attachment position,
n = 8 (open) and 16 (filled); dashed: zeta_crit^2.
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

# categorical slots 1-5 of the dataviz reference palette (validated, light surface);
# slots 3-5 are below 3:1 contrast, so every frequency also has its own marker
FREQ = [  # (omega, colour, marker)
    (2.0, "#2a78d6", "o"),
    (5.0, "#eb6834", "s"),
    (9.8, "#1baf7a", "^"),
    (10.0, "#eda100", "D"),
    (10.2, "#e87ba4", "v"),
]
PLATE = {5.0: ("o", "#2b2b2b"), 20.0: ("D", "#6b6b6b")}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    return float("nan") if s in ("", "NaN", "nan") else float(s)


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


def slope(ax, x0, y0, order, x1):
    """Dashed reference line of slope -order from (x0, y0) to x1, labelled at its end."""
    y1 = y0 * (x1 / x0) ** (-order)
    ax.plot([x0, x1], [y0, y1], ls=(0, (4, 3)), color=MUTED, lw=1.0, zorder=1)
    ax.text(x1 * 1.06, y1, f"{order}", fontsize=8, color=MUTED, va="center")


def main():
    conv = {num(r["ω"]): r for r in rows(os.path.join(EXP, "L2-1", "convergence.csv"))}
    r24 = rows(os.path.join(EXP, "L2-4", "errors.csv"))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)

    ax = axs[0]
    style(ax, r"mesh change $\delta\omega/\omega$", r"mesh parameter $n$")
    ax.set_xscale("log")
    for w, c, m in FREQ:
        r = conv[w]
        pts = [(n, num(r[k])) for n, k in ((8, "shift_4_8"), (16, "shift_8_16"), (32, "shift_16_32"))]
        pts = [(n, y) for n, y in pts if y == y]
        ax.plot([n for n, _ in pts], [y for _, y in pts], color=c, lw=2, marker=m, ms=5, mfc=c, mec=c, zorder=3)
    slope(ax, 8, num(conv[2.0]["shift_4_8"]) * 2.2, 2, 32)
    slope(ax, 16, num(conv[5.0]["shift_8_16"]) * 0.4, 4, 32)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([8, 16, 32]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(6.5, 42)
    ax.set_ylim(3e-7, 3e-3)
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    ax = axs[1]
    style(ax, r"truncation change $\delta\omega/\omega$", r"open water $\ell_{\rm out}$ (decay lengths)")
    for w, c, m in FREQ:
        r = conv[w]
        ax.plot([4, 8], [num(r["shift_trunc_4_6"]), num(r["shift_trunc_8_6"])], color=c, lw=2, marker=m, ms=5,
                mfc=c, mec=c, zorder=3)
    ax.set_xticks([4, 6, 8])
    ax.set_xticklabels(["4", "6\n(used)", "8"])
    ax.set_xlim(3.5, 8.5)
    ax.set_ylim(3e-10, 3e-6)
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, fontsize=9, va="top", color=INK)

    ax = axs[2]
    style(ax, "deviation from the bound", r"attachment $x_1/L_p$")
    for L, (m, c) in PLATE.items():
        for n in (8, 16):
            sel = sorted((num(r["x1_rel"]), abs(num(r["absorbed_crit"]) / num(r["bound"]) - 1))
                         for r in r24 if num(r["Lp"]) == L and int(r["elements_per_wavelength"]) == n)
            ax.plot([x for x, _ in sel], [y for _, y in sel], lw=0, marker=m, ms=5.5,
                    mfc=c if n == 16 else "white", mec=c, mew=1.3, zorder=3)
        ref = sorted((num(r["x1_rel"]), num(r["zeta_crit"]) ** 2)
                     for r in r24 if num(r["Lp"]) == L and int(r["elements_per_wavelength"]) == 8)
        ax.plot([x for x, _ in ref], [y for _, y in ref], ls=(0, (4, 3)), color=c, lw=1.0, zorder=2)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(1e-9, 1e-3)
    ax.text(0.02, 0.98, "(c)", transform=ax.transAxes, fontsize=9, va="top", color=INK)
    h = [Line2D([], [], color=PLATE[L][1], lw=0, marker=PLATE[L][0], mfc=PLATE[L][1], mec=PLATE[L][1],
                label=rf"$L_p={L:g}$ m") for L in PLATE]
    h += [Line2D([], [], color=INK, lw=0, marker="o", mfc="white", mec=INK, label=r"$n=8$"),
          Line2D([], [], color=INK, lw=0, marker="o", mfc=INK, mec=INK, label=r"$n=16$"),
          Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 3)), label=r"$\zeta_{\rm crit}^2$")]
    ax.legend(handles=h, fontsize=6.5, frameon=False, loc="lower center", ncol=3, columnspacing=0.8,
              handletextpad=0.3)

    h = [Line2D([], [], color=c, lw=2, marker=m, ms=5, label=rf"$\omega={w:g}$") for w, c, m in FREQ]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=7.5, frameon=False)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_freeplate_convergence.{ext}"), dpi=300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
