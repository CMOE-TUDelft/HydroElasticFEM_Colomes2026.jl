#=
S6_1_4_figure.jl — Convergence figure of §6.1.4 (three-dimensional plates) of Paper C:

  Figure fig:3D_convergence → fig_3D_convergence.{pdf,png} (mirror of this folder under plots/)
                              (Overleaf figures/fig_3D_convergence.pdf)
      (a) change of the driving-point compliance between grading levels and
          (b) change of |G_h| with the attachment position, p = 2
          → V10_finite_plate_3D_point_resonator.jl
      (c) errors of the capture-width test against the frequency, p = 3
          → V11_infinite_plate_3D_single_resonator.jl

Processed data only, no FE runs.

Run:
  julia --project -O1 scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/S6_1_4_figure.jl
=#

include(joinpath(@__DIR__, "..", "figures_common.jl"))
include(joinpath(@__DIR__, "V10_finite_plate_3D_point_resonator.jl"))
include(joinpath(@__DIR__, "V11_infinite_plate_3D_single_resonator.jl"))

function main()
    fig = newfigure(2.6 * 72)
    V10_panels!(fig)
    V11_panel!(fig)
    save_figure(fig, "fig_3D_convergence", plots_dir(@__DIR__))
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
