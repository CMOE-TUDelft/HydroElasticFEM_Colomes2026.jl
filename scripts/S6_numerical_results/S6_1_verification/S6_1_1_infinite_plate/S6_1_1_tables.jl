#=
S6_1_1_tables.jl — Tables of §6.1.1 (infinite plate with a finite set of
resonators, configuration A) of Paper C:

  Table tab:verif_A_in   → verif_A_inputs.tex   (Overleaf tables/verif_A_inputs.tex)
      common rows: here; column V1, V2, V3: V*_inputs() of the test scripts
  Table tab:verif_A_res  → verif_A_results.tex  (Overleaf tables/verif_A_results.tex)
      rows V1: V1_infinite_plate_2D_single_resonator.jl, V2: V2_infinite_plate_2D_optimal_damping.jl,
      V3: V3_infinite_plate_2D_finite_array.jl

Only the `tabular` environments are written; captions, labels and font size are in
the manuscript, which \input's the files.

Usage (Base Julia only):
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_tables.jl [--out DIR]
    default DIR: the mirror of this folder under plots/
=#

include(joinpath(@__DIR__, "..", "tables_common.jl"))
include(joinpath(@__DIR__, "V1_infinite_plate_2D_single_resonator.jl"))
include(joinpath(@__DIR__, "V2_infinite_plate_2D_optimal_damping.jl"))
include(joinpath(@__DIR__, "V3_infinite_plate_2D_finite_array.jl"))

const SCRIPT = "scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_tables.jl"

"Rows common to V1–V3: the configuration A setup (src/…/infinite_plate_2D_single_resonator.jl defaults)."
function common_A()
    f3 = "infinite_plate_2D_single_resonator"
    return [
        ("Fluid", "\$\\rho=$(P(f3,"ρ"))~\\si{\\kilogram\\per\\meter\\cubed}\$, \$g=$(P(f3,"g"))~\\si{\\meter\\per\\second\\squared}\$, \$H=$(P(f3,"H"))~\\si{\\meter}\$"),
        ("Plate", "\$m_\\rho=$(P(f3,"m_ρ"))~\\si{\\meter}\$, \$C_\\rho=$(P(f3,"C_ρ"))~\\si{\\meter\\tothe{5}\\per\\second\\squared}\$ (Table~\\ref{tab:parameters})"),
        ("Forcing", "pressure patch of $(P(f3,"source_elements")) elements, \$F=$(P(f3,"F"))\$ (per unit \$\\rho\$ and width)"),
        ("Extraction", "wave fit on probes of $(P(f3,"n_samples")) samples with $(P(f3,"n_modes")) non-propagating modes (Appendix~\\ref{app:extraction})"),
    ]
end

function main(args)
    out = outdir(args, @__DIR__)
    tin = inputs_tex([V1_inputs(), V2_inputs(), V3_inputs()], common_A(); w=(2.6, 4.0), script=SCRIPT)
    rows = Any["Single resonator", V1_results()..., V2_results()..., "Finite arrays", V3_results()...]
    tres = results_tex(rows; order=false, w=(1.0, 7.4, 3.4, 2.8), script=SCRIPT)
    write_table(out, "verif_A_inputs.tex", tin)
    write_table(out, "verif_A_results.tex", tres)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
