#=
S6_1_3_tables.jl — Tables of §6.1.3 (free plate in open water, configuration B)
of Paper C:

  Table tab:verif_B_in   → verif_B_inputs.tex   (Overleaf tables/verif_B_inputs.tex)
      common rows: here; column V7, V8, V9: V*_inputs() of the test scripts
  Table tab:verif_B_res  → verif_B_results.tex  (Overleaf tables/verif_B_results.tex)
      rows V7: V7_finite_plate_2D_transfer_compliance.jl, V8: V8_finite_plate_2D_woodbury_update.jl,
      V9: V9_finite_plate_2D_asymmetric_absorption.jl

Only the `tabular` environments are written; captions, labels and font size are in
the manuscript, which \input's the files.

Usage (Base Julia only):
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/S6_1_3_tables.jl [--out DIR]
    default DIR: the mirror of this folder under plots/
=#

include(joinpath(@__DIR__, "..", "tables_common.jl"))
include(joinpath(@__DIR__, "V7_finite_plate_2D_transfer_compliance.jl"))
include(joinpath(@__DIR__, "V8_finite_plate_2D_woodbury_update.jl"))
include(joinpath(@__DIR__, "V9_finite_plate_2D_asymmetric_absorption.jl"))

const SCRIPT = "scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/S6_1_3_tables.jl"

"Rows common to V7–V9: the configuration B setup (src/…/finite_plate_2D_transfer_compliance.jl defaults)."
function common_B()
    f1 = "finite_plate_2D_transfer_compliance"
    return [
        ("Fluid, plate", "\$H=$(P(f1,"H"))~\\si{\\meter}\$; \$m_\\rho=$(P(f1,"m_ρ"))~\\si{\\meter}\$, \$C_\\rho=$(P(f1,"C_ρ"))~\\si{\\meter\\tothe{5}\\per\\second\\squared}\$, \$T_\\rho=$(P(f1,"T_ρ"))\$, free edges"),
        ("Open water", "\$\\ell_{\\rm out}=\\max\\{\\lambda_{\\rm out},6/\\kappa_1\\}\$ on each side, radiation condition on \$\\Gouth\$; free-surface stabilisation \$\\beta_h=$(P(f1,"βₕ"))\$"),
        ("Loads", "unit forces through massless springs, \$k/\\rho=$(P(f1,"k_spring"))\$; plate edges and attachment points on mesh nodes"),
        ("Mesh measure", "\$h=\\min\\{\\lambda_{\\rm out},\\lambda_p,4\\ell_f\\}/n\$, \$\\ell_f\$ the decay length of the flexural roots"),
    ]
end

function main(args)
    out = outdir(args, @__DIR__)
    tin = inputs_tex([V7_inputs(), V8_inputs(), V9_inputs()], common_B(); w=(2.6, 4.0), script=SCRIPT)
    tres = results_tex(Any[V7_results()..., V8_results()..., V9_results()...]; order=false, script=SCRIPT)
    write_table(out, "verif_B_inputs.tex", tin)
    write_table(out, "verif_B_results.tex", tres)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
