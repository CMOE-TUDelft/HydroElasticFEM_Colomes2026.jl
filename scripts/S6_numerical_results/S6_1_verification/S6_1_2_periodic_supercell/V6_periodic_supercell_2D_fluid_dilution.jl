#=
V6 — Band splitting at the crossing wavenumber k_c for seven host and resonator
variants and three scale ratios ε_s (fluid dilution, §6.1.2 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_L_in,  column V6              V6_inputs()
  Table tab:verif_L_res, the four V6 rows       V6_results()
  (no panel of Figure fig:lattice_convergence)
Assembled by S6_1_2_tables.jl.

FE run (periodic_supercell_2D_fluid_dilution, also the source of Figure fig:fe_dilution in §6.3):
  scripts/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_fluid_dilution.jl
Data read: data/exp_pro/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_fluid_dilution/checks.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/V6_periodic_supercell_2D_fluid_dilution.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V6_ID = "periodic_supercell_2D_fluid_dilution"

V6_inputs() = (head="V6 dilution", rows=[
    "Host" => "\$(T_\\rho,C_\\rho,H,\\omega_r)\$: \$(0,0.49,10,10)\$, \$(9.8,0.49,10,10)\$, \$(0,0.49,10,5)\$, \$(0,0.49,10,2)\$, \$(0,0.049,10,10)\$, \$(0,0.49,2,10)\$, \$(0,0.49,100,10)\$",
    "Spacing \$a\$ (\\si{\\meter})" => "\$2\\pi\\varepsilon_s/k_c\$",
    "Loading" => "\$n_0m_{\\rho,r}=$(P("periodic_supercell_2D_fluid_dilution","loading"))~\\si{\\meter}\$",
    "Bloch wavenumber" => "\$Q=k_c\$, \$\\varepsilon_s=1/M\$, \$M\\in\\{4,8,16\\}\$",
    "Mesh, \$p=3\$" => "32, 64 el./\$\\lambda_c\$",
])

function V6_results()
    id = V6_ID
    return [
        ("V6", "Splitting at \$k_c\$, all variants and \$\\varepsilon_s\$", "Lattice sums", E(cmax(id, r"^splitting vs lattice sums")), "--"),
        ("V6", "\$\\omega_\\mp(k_c)\$", "Lattice sums", E(cmax(id, r"^ω₋\(k_c\), ω₊\(k_c\) vs lattice sums")), "--"),
        ("V6", "\$|\\text{splitting}/\\sqrt{\\mu(k_c)}-1|\$ at \$\\varepsilon_s=\\tfrac1{16}\$", "\$\\sqrt{\\mu(k_c)}\$, equation~\\eqref{eq:anticrossing}", E(cmax(id, r"^\|split/√μ\(k_c\) − 1\| at ε=1/16")), "--"),
        ("V6", "Splitting at \$H\\in\\{2,10,100\\}~\\si{\\meter}\$, \$\\varepsilon_s=\\tfrac1{16}\$", "Independent of \$H\$", E(cmax(id, r"^depth independence")), "--"),
    ]
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V6_inputs(), V6_results())
end
