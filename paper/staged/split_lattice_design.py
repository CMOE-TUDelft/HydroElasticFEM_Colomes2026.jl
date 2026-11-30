"""Split fig:lattice_design of discrete_theory.tex into two single-panel figures.

  (b) optimal damping  -> fig:zeta_opt         (figures/resonator_damping.png), placed in
                          Section 4.1 right after the optimal-damping remark
  (a) stop band        -> fig:lattice_stopband (figures/lattice_stopband.png), where the
                          old figure was

Usage:
  python3 split_lattice_design.py [path/to/discrete_theory.tex]
"""
import sys

OVERLEAF = "/Users/ocolomesgene/Library/CloudStorage/Dropbox/Aplicaciones/Overleaf/Locally_resonant_hydroelasticity"
path = sys.argv[1] if len(sys.argv) > 1 else OVERLEAF + "/discrete_theory.tex"
s = open(path).read()

OLD_FIG = r"""\begin{figure*}[pos=!htbp]
    \centering
    \includegraphics[width=\linewidth]{figures/lattice_design.png}
    \caption{(a) Complete stop band of a floating line array against the spacing at fixed loading $n_0m_{\rho,r}=0.01~\si{\meter}$. Symbols: lattice sums; lines: equation~\eqref{eq:gap_asymptotic}; dotted: gap of the same resonators on a metaplate in vacuo. (b) Optimal damping ratio of a single resonator in the vertical section, equation~\eqref{eq:zeta_opt}, $m_{\rho,r}=0.01~\si{\meter\squared}$; dotted: bound~\eqref{eq:zeta_bound}; shaded: ocean-wave band.}
    \label{fig:lattice_design}
\end{figure*}"""

FIG_A = r"""\begin{figure*}[pos=!htbp]
    \centering
    \includegraphics[width=0.6\linewidth]{figures/lattice_stopband.png}
    \caption{Complete stop band of a floating line array against the spacing at fixed loading $n_0m_{\rho,r}=0.01~\si{\meter}$. Symbols: lattice sums; lines: equation~\eqref{eq:gap_asymptotic}; dotted: gap of the same resonators on a metaplate in vacuo.}
    \label{fig:lattice_stopband}
\end{figure*}"""

FIG_B = r"""\begin{figure*}[pos=!htbp]
    \centering
    \includegraphics[width=0.6\linewidth]{figures/resonator_damping.png}
    \caption{Optimal damping ratio of a single resonator in the vertical section, equation~\eqref{eq:zeta_opt}, $m_{\rho,r}=0.01~\si{\meter\squared}$; dotted: bound~\eqref{eq:zeta_bound}; shaded: ocean-wave band.}
    \label{fig:zeta_opt}
\end{figure*}"""

ANCHOR = "\\end{remark}\n\n\\subsection{Bloch lattices}"

edits = [
    (OLD_FIG, FIG_A),
    (r"(Figure~\ref{fig:lattice_design}(b))", r"(Figure~\ref{fig:zeta_opt})"),
    (r"Figure~\ref{fig:lattice_design}(a) shows", r"Figure~\ref{fig:lattice_stopband} shows"),
    (ANCHOR, "\\end{remark}\n\n" + FIG_B + "\n\n\\subsection{Bloch lattices}"),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit(f"Expected exactly one match, found {s.count(old)}:\n{old[:80]}...\nNothing written.")
    s = s.replace(old, new)

assert "lattice_design" not in s
open(path, "w").write(s)
print("Updated", path)
