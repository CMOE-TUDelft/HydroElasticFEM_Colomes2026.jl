#=
V2 — Single resonator tuned to ω_r ∈ {1, 2, 5, 10} rad/s with five damping
coefficients (§6.1.1 of the paper).

Output                                        Produced here by
  Input table, column V2                      V2_inputs()
  Results table, the five V2 rows             V2_results()
  (no panel of the convergence figure)
Assembled by S6_1_1_tables.jl.

FE run (infinite_plate_2D_optimal_damping, also the source of the optimal-damping figure in §6.2):
  scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_optimal_damping.jl
Data read: data/exp_pro/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_optimal_damping/checks.csv, optimum.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/V2_infinite_plate_2D_optimal_damping.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V2_ID = "infinite_plate_2D_optimal_damping"

V2_inputs() = (head="V2 damping across \$\\omega_r\$", rows=[
    "\$T_\\rho\$ (\\si{\\meter\\cubed\\per\\second\\squared})" => "\$0\$, \$9.8\$",
    "Resonators" => "one, \$m_{\\rho,r}=0.01~\\si{\\meter\\squared}\$, \$\\omega_r\\in\\{1,2,5,10\\}\$",
    "Damping, attachment" => "\$c/c_{\\rm crit}\\in\\{\\tfrac14,\\tfrac12,1,2,4\\}\$, on a node",
    "\$\\omega\$ (\\si{\\radian\\per\\second})" => "\$\\widetilde\\omega_r\$ by secant",
    "Mesh, \$p=3\$" => "10, 20 el./\$\\lambda_p(\\omega_r)\$",
])

function V2_results()
    id = V2_ID
    ζ_ratio = dcol(id, "optimum.csv", "zeta_star") ./ dcol(id, "optimum.csv", "zeta_opt")
    return [
        ("V2", "\$\\widetilde\\omega_r\$, all \$\\omega_r\$ and \$c\$", "Equation~\\eqref{eq:single_force}", E(cmax(id, r"^ω̃, finest mesh")), "--"),
        ("V2", "Absorbed fraction \$\\mathcal{A}(\\widetilde\\omega_r)\$", "Equation~\\eqref{eq:absorbed_1d}", E(cmax(id, r"^𝒜\(ω̃\), finest mesh")), "--"),
        ("V2", "\$|\\mathcal{A}-\\tfrac12|\$ at critical coupling", "\$\\mathcal{A}=\\tfrac12\$", E(cmax(id, r"^\|𝒜\(ω̃\) − ½\| at c_crit")), "--"),
        ("V2", "Damping of maximum absorption against \$c_{\\rm crit}\$ (relative)", "\$\\gamma_d=\\gamma_r\$", E(cmax(id, r"^FE maximum of 𝒜 at c_crit")), "--"),
        ("V2", "\$\\zeta\$ of maximum absorption against \$\\zeta_{\\rm opt}\$", "Equation~\\eqref{eq:zeta_opt}", pct(maximum(abs.(ζ_ratio .- 1))), "--"),
    ]
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V2_inputs(), V2_results())
end
