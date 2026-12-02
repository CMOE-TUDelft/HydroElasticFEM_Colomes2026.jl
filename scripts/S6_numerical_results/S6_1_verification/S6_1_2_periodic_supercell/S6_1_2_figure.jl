#=
S6_1_2_figure.jl — Convergence figure of §6.1.2 (configuration L) of Paper C:

  Figure fig:lattice_convergence → fig_lattice_convergence.{pdf,png} (mirror of this folder under plots/)
                                   (Overleaf figures/fig_lattice_convergence.pdf)
      (a) band edges, max of the relative errors of ω_Γ and ω_X, and (b) gap
          ω_Γ − ω_X, against elements per plate wavelength, a = 1 m; colour = T_ρ,
          marker = p → V4_periodic_supercell_2D_band_edges.jl
      (c) relative error of the gap on the finest mesh against the spacing a at
          fixed loading → V5_periodic_supercell_2D_spacing_law.jl

Processed data only, no FE runs.

Run:
  julia --project -O1 scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_figure.jl
=#

include(joinpath(@__DIR__, "..", "figures_common.jl"))
include(joinpath(@__DIR__, "V4_periodic_supercell_2D_band_edges.jl"))
include(joinpath(@__DIR__, "V5_periodic_supercell_2D_spacing_law.jl"))

function main()
    fig = newfigure(2.55 * 72)
    V4_panels!(fig)
    V5_panel!(fig)
    bottom_legend!(fig, V4_legend()...)
    save_figure(fig, "fig_lattice_convergence", plots_dir(@__DIR__))
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
