#=
V5 — Gap against the spacing a at fixed loading n₀ m_ρ,r (§6.1.2 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_L_in,  column V5              V5_inputs()
  Table tab:verif_L_res, the three V5 rows      V5_results()
  Figure fig:lattice_convergence, panel (c)     V5_panel!(fig)
Assembled by S6_1_2_tables.jl (tables) and S6_1_2_figure.jl (figure).

FE run (periodic_supercell_2D_spacing_law, also the source of Figure fig:fe_gap in §6.3):
  scripts/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_spacing_law.jl
Data read: data/exp_pro/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_spacing_law/checks.csv, errors.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/V5_periodic_supercell_2D_spacing_law.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V5_ID = "periodic_supercell_2D_spacing_law"

V5_inputs() = (head="V5 spacing law", rows=[
    "Host" => "\$T_\\rho\\in\\{0,9.8\\}\$",
    "Spacing \$a\$ (\\si{\\meter})" => "\$0.25\$, \$0.35\$, \$0.5\$, \$0.7\$, \$0.85\$, \$1.0\$, \$1.1\$",
    "Loading" => "\$n_0m_{\\rho,r}=$(P("periodic_supercell_2D_spacing_law","loading"))~\\si{\\meter}\$",
    "Bloch wavenumber" => "\$Q=0\$, \$\\pi/a\$",
    "Mesh, \$p=3\$" => "4, 8, 16 el./cell",
])

# The error of the gap against a is shown in panel (c), not in the table.
function V5_results()
    id = V5_ID
    return [
        ("V5", "Exponent of the gap for \$a\\leq0.5~\\si{\\meter}\$", "\$4\$, equation~\\eqref{eq:gap_a4}", @sprintf("\$%.2f\$", 4 + only(checks(id, r"^slope"))), "--"),
        ("V5", "Gap against the asymptotic law, \$ak_c/\\pi\\leq0.75\$", "Equation~\\eqref{eq:gap_asymptotic}", pct(cmax(id, r"^gap vs eq:gap_asymptotic")), "--"),
        ("V5", "Gap / truncated-local gap, \$a\\leq0.7~\\si{\\meter}\$", "\$1.89\$", pct(cmax(id, r"^gap / truncated-local gap vs")), "--"),
    ]
end

# ─── Figure fig:lattice_convergence, panel (c) (needs figures_common.jl) ───────

"Panel (c): relative error of the gap on the finest mesh against the spacing a, in fig[1, 3]."
function V5_panel!(fig)
    r16 = readcsv(V5_ID, "errors.csv")
    ax = conv_axis(fig[1, 3]; xlabel=tex(raw"\text{spacing }a\text{ (m)}"), ylabel=tex(raw"\text{error of }\omega_\Gamma-\omega_X"),
                   xticks=([0.25, 0.5, 1.0], ["0.25", "0.5", "1"]), ylims=(3e-12, 1e-1), ystep=2, yfirst=-10)
    for T in (0.0, 9.8), p in (2, 3)
        sel = r16[(r16.T_ρ .== T) .& (r16.order .== p), :]
        sel = sel[sel.elements_per_cell .== maximum(sel.elements_per_cell), :]
        pts = sort(collect(zip(Float64.(sel.a), sel.err_gap)))
        series!(ax, first.(pts), last.(pts); color=T == 0.0 ? C1 : C2, marker=MARKER[p], filled=p == 3)
    end
    tag!(ax, "(c)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V5_inputs(), V5_results())
end
