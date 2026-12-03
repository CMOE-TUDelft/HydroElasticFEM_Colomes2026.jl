#=
V8 — Free plate with 20 resonators (identical, random and graded): monolithic FE
against the Woodbury update with the FE transfer compliance (§6.1.3 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_B_in,  column V8              V8_inputs()
  Table tab:verif_B_res, the two V8 rows        V8_results()
  (no panel of Figure fig:freeplate_convergence)
Assembled by S6_1_3_tables.jl.

FE run (finite_plate_2D_woodbury_update; its figure goes to the supplementary material):
  scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/finite_plate_2D_woodbury_update.jl
Data read: data/exp_pro/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/finite_plate_2D_woodbury_update/checks.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/V8_finite_plate_2D_woodbury_update.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V8_ID = "finite_plate_2D_woodbury_update"

function V8_inputs()
    f2 = "finite_plate_2D_woodbury_update"
    return (head="V8 Woodbury update", rows=[
        "\$L_p\$ (\\si{\\meter})" => "\$$(P(f2,"Lp"))\$",
        "Points" => "20 resonators at \$x=0.5,\\dots,19.5\$; point load at \$x=$(P(f2,"x_source"))\$",
        "Resonators" => "identical (\$m_{\\rho,r}=0.01\$, \$\\omega_r=10\$, \$\\zeta=0.02\$); random (\$m_{\\rho,r}\\in[0.005,0.02]\$, \$\\omega_r\\in[8,12]\$, \$\\zeta\\in[0,0.1]\$); graded (\$\\omega_r\$ from 8 to 12, \$\\zeta=0.02\$)",
        "\$\\omega\$ (\\si{\\radian\\per\\second})" => "\$2\$, \$5\$, \$8\$, \$8.5\$, \$9\$, \$9.5\$, \$9.8\$, \$10\$, \$10.2\$, \$10.5\$, \$11\$, \$12\$",
        "Truncation" => "\$6\$ decay lengths",
        "Mesh, \$p=3\$" => "\$n=8\$",
    ])
end

function V8_results()
    id = V8_ID
    return [
        ("V8", "Plate response \$\\boldsymbol\\eta_a\$, monolithic against Woodbury", "Proposition~\\ref{prop:woodbury}", E(cmax(id, r"^η mono vs Foldy")), "--"),
        ("V8", "Resonator amplitudes \$\\qvec\$", "As above", E(cmax(id, r"^q mono vs Foldy")), "--"),
    ]
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V8_inputs(), V8_results())
end
