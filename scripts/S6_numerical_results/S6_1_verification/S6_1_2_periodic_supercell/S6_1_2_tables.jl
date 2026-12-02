#=
S6_1_2_tables.jl — Tables of §6.1.2 (closed periodic supercell, configuration L)
of Paper C:

  Table tab:verif_L_in   → verif_L_inputs.tex   (Overleaf tables/verif_L_inputs.tex)
      common rows: here; column V4, V5, V6: V*_inputs() of the test scripts
  Table tab:verif_L_res  → verif_L_results.tex  (Overleaf tables/verif_L_results.tex)
      rows V4: V4_periodic_supercell_2D_band_edges.jl, V5: V5_periodic_supercell_2D_spacing_law.jl, V6: V6_periodic_supercell_2D_fluid_dilution.jl

Only the `tabular` environments are written; captions, labels and font size are in
the manuscript, which \input's the files.

Usage (Base Julia only):
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_tables.jl [--out DIR]
    default DIR: the mirror of this folder under plots/
=#

include(joinpath(@__DIR__, "..", "tables_common.jl"))
include(joinpath(@__DIR__, "V4_periodic_supercell_2D_band_edges.jl"))
include(joinpath(@__DIR__, "V5_periodic_supercell_2D_spacing_law.jl"))
include(joinpath(@__DIR__, "V6_periodic_supercell_2D_fluid_dilution.jl"))

const SCRIPT = "scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_tables.jl"

"Rows common to V4–V6: the configuration L setup (src/…/periodic_supercell_2D_band_edges.jl defaults)."
function common_L()
    f5 = "periodic_supercell_2D_band_edges"
    return [
        ("Fluid, plate", "\$H=$(P(f5,"H"))~\\si{\\meter}\$ unless stated; \$m_\\rho=$(P(f5,"m_ρ"))~\\si{\\meter}\$, \$C_\\rho=$(P(f5,"C_ρ"))~\\si{\\meter\\tothe{5}\\per\\second\\squared}\$ unless stated"),
        ("Resonators", "one per cell, lossless, \$\\omega_r=$(P(f5,"ω_r"))~\\si{\\radian\\per\\second}\$ unless stated"),
        ("Forcing", "patch force \$F\\mathrm{e}^{\\mathrm{i}Qx_n}\$ of $(P(f5,"source_elements")) elements at each attachment, \$F=$(P(f5,"F"))\$"),
        ("Pole search", "secant on \$\\operatorname{Re}(1/g)\$, relative tolerance \$10^{-13}\$ (V4), \$10^{-14}\$ (V5, V6)"),
    ]
end

function main(args)
    out = outdir(args, @__DIR__)
    tin = inputs_tex([V4_inputs(), V5_inputs(), V6_inputs()], common_L(); w=(2.6, 4.0), script=SCRIPT)
    tres = results_tex(Any[V4_results()..., V5_results()..., V6_results()...]; order=false, script=SCRIPT)
    write_table(out, "verif_L_inputs.tex", tin)
    write_table(out, "verif_L_results.tex", tres)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
