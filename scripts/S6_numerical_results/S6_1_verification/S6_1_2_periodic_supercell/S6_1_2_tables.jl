#=
S6_1_2_tables.jl — Tables of §6.1.2 (closed periodic supercell, configuration L)
of the paper:

  Input summary → verif_L_inputs.csv
      common rows: here; column V4, V5, V6: V*_inputs() of the test scripts
  Results summary → verif_L_results.csv
      rows V4: V4_periodic_supercell_2D_band_edges.jl, V5: V5_periodic_supercell_2D_spacing_law.jl, V6: V6_periodic_supercell_2D_fluid_dilution.jl

Usage:
  julia --project scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_tables.jl [--out DIR]
    default DIR: the mirror of this folder under data/exp_pro/
=#

include(joinpath(@__DIR__, "..", "tables_common.jl"))
include(joinpath(@__DIR__, "V4_periodic_supercell_2D_band_edges.jl"))
include(joinpath(@__DIR__, "V5_periodic_supercell_2D_spacing_law.jl"))
include(joinpath(@__DIR__, "V6_periodic_supercell_2D_fluid_dilution.jl"))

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
    tin = inputs_summary([V4_inputs(), V5_inputs(), V6_inputs()], common_L())
    tres = results_summary(Any[V4_results()..., V5_results()..., V6_results()...])
    write_table(out, "verif_L_inputs.csv", tin)
    write_table(out, "verif_L_results.csv", tres)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
