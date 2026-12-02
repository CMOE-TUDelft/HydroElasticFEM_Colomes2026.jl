#=
S6_1_1_figure.jl — Convergence figure of §6.1.1 (configuration A) of Paper C:

  Figure fig:convergence → fig_resonator_convergence.{pdf,png} (mirror of this folder under plots/)
                           (Overleaf figures/fig_resonator_convergence.pdf)
      (a) renormalised resonance ω̃_r and (b) half-power bandwidth of a single
          resonator, T_ρ = 0; colour = attachment and damping, marker = order p
          → V1_infinite_plate_2D_single_resonator.jl
      (c) transmission of an array of N = 10 resonators, p = 3, maximum over the
          damping ratios → V3_infinite_plate_2D_finite_array.jl

Processed data only, no FE runs.

Run:
  julia --project -O1 scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_figure.jl
=#

include(joinpath(@__DIR__, "..", "figures_common.jl"))
include(joinpath(@__DIR__, "V1_infinite_plate_2D_single_resonator.jl"))
include(joinpath(@__DIR__, "V3_infinite_plate_2D_finite_array.jl"))

function main()
    fig = newfigure(2.55 * 72)
    V1_panels!(fig)
    V3_panel!(fig)
    bottom_legend!(fig, V1_legend()...)
    save_figure(fig, "fig_resonator_convergence", plots_dir(@__DIR__))
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
