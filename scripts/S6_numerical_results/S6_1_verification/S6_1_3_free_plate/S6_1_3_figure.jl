#=
S6_1_3_figure.jl — Convergence figure of §6.1.3 (configuration B) of Paper C:

  Figure fig:freeplate_convergence → fig_freeplate_convergence.{pdf,png} (mirror of this folder under plots/)
                                     (Overleaf figures/fig_freeplate_convergence.pdf)
      (a) change of G_B between successive meshes and (b) change of G_B with the
          truncation of the open water, colour and marker = frequency
          → V7_finite_plate_2D_transfer_compliance.jl
      (c) deviation of the absorbed fraction at critical coupling from the bound
          against the attachment position → V9_finite_plate_2D_asymmetric_absorption.jl

Processed data only, no FE runs.

Run:
  julia --project -O1 scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/S6_1_3_figure.jl
=#

include(joinpath(@__DIR__, "..", "figures_common.jl"))
include(joinpath(@__DIR__, "V7_finite_plate_2D_transfer_compliance.jl"))
include(joinpath(@__DIR__, "V9_finite_plate_2D_asymmetric_absorption.jl"))

function main()
    fig = newfigure(2.55 * 72)
    V7_panels!(fig)
    V9_panel!(fig)
    bottom_legend!(fig, V7_legend()...)
    save_figure(fig, "fig_freeplate_convergence", plots_dir(@__DIR__))
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
