#=
S6_1_4_tables.jl — Tables of §6.1.4 (three-dimensional plates) of Paper C:

  Table tab:verif_3D_in   → verif_3D_inputs.tex   (Overleaf tables/verif_3D_inputs.tex)
      common rows: here; column V10, V11: V*_inputs() of the test scripts
  Table tab:verif_3D_res  → verif_3D_results.tex  (Overleaf tables/verif_3D_results.tex)
      rows V10: V10_finite_plate_3D_point_resonator.jl, V11: V11_infinite_plate_3D_single_resonator.jl

Only the `tabular` environments are written; captions, labels and font size are in
the manuscript, which \input's the files.

Usage (Base Julia only):
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/S6_1_4_tables.jl [--out DIR]
    default DIR: the mirror of this folder under plots/
=#

include(joinpath(@__DIR__, "..", "tables_common.jl"))
include(joinpath(@__DIR__, "V10_finite_plate_3D_point_resonator.jl"))
include(joinpath(@__DIR__, "V11_infinite_plate_3D_single_resonator.jl"))

const SCRIPT = "scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/S6_1_4_tables.jl"

"Row common to V10–V11: the fluid layer (src/…/infinite_plate_3D_single_resonator.jl defaults)."
function common_3D()
    f3 = "infinite_plate_3D_single_resonator"
    return [
        ("Fluid", "\$H=$(P(f3,"H"))~\\si{\\meter}\$; \$n_z=$(P(f3,"nz"))\$ layers graded to the surface, top cell \$k_0h_{\\rm top}=$(P(f3,"top_k"))\$"),
    ]
end

function main(args)
    out = outdir(args, @__DIR__)
    tin = inputs_tex([V10_inputs(), V11_inputs()], common_3D(); w=(2.6, 6.2), script=SCRIPT)
    tres = results_tex(Any[V10_results()..., V11_results()...]; order=false, script=SCRIPT)
    write_table(out, "verif_3D_inputs.tex", tin)
    write_table(out, "verif_3D_results.tex", tres)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
