#=
S4.1 — A single resonator on an infinite plate: optimal damping in the vertical
section. Analytical figure of §4.1 (no FE).

Parameters: Table 1 of the paper (density-normalised): g = 9.8, H = 10 m,
m_ρ = 0.01 m, C_ρ = 0.49 m⁵ s⁻², T_ρ ∈ {0, 9.8} m³ s⁻²; resonator mass per unit
width m_ρ,r = 0.01 m².

Figures:
  - fig:zeta_opt — resonator_damping.{png,pdf}: optimal damping ratio ζ_opt of a
    single resonator in the vertical section, ζ_opt = (1 − √(1 − 4κ²))/(4κ),
    κ = m_ρ,r ω_r²/𝒟₀′(k₀) = 1/Q_rad (eq. zeta_opt), against ω_r, with the bound
    m_ρ,r k₀²/2 (eq. zeta_bound). Shaded: ocean waves (0.3–1.3 rad/s).

Formulas from `HydroElasticFEM_Colomes2026.References` (Q_rad, k0,
resonator_from_frequency).

Source: split from scripts/S4_discrete_theory/S4_2_bloch_lattices/S4_2_lattice_figures.jl
(ex panel (b) of lattice_design), port of scripts/paper_figures/fig_lattice_design.py.

Outputs:
  plots/S4_discrete_theory/S4_1_single_resonator/resonator_damping.{png,pdf}
  (stdout: the ζ_opt and Q_rad values quoted in the remark on optimal damping)

Run:
  julia --project -O1 scripts/S4_discrete_theory/S4_1_single_resonator/S4_1_single_resonator_figures.jl
=#

using CairoMakie
using Printf
using HydroElasticFEM_Colomes2026.References

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const OUT = joinpath(REPO, "plots", relpath(@__DIR__, joinpath(REPO, "scripts")))   # plots/ and data/ mirror scripts/

# ─── Parameters (Table 1) ───────────────────────────────────────────────────

host(T_ρ) = HostSpec(g=9.8, H=10.0, m_ρ=0.01, T_ρ=T_ρ, C_ρ=0.49)
const TS = (0.0, 9.8)
const MR1 = 0.01                                 # m_ρ,r (m²), resonator mass per unit width

const STYLE = Dict(0.0 => (colorant"#2a78d6", :solid, L"$T_\rho=0$"),
                   9.8 => (colorant"#eb6834", (:dash, :dense), L"$T_\rho=9.8$"))

"Optimal damping ratio from critical coupling, eq. zeta_opt: 2ζ/(1+4ζ²) = κ = 1/Q_rad."
function zeta_opt(h::HostSpec, ω_r; mr=MR1)
    κ = 1 / Q_rad(h, resonator_from_frequency(mr, ω_r), ω_r)
    return (1 - sqrt(1 - 4κ^2)) / (4κ)
end

# ─── fig:zeta_opt ───────────────────────────────────────────────────────────

function damping_figure()
    println("fig:zeta_opt")
    # Drawn at 0.6\textwidth of the paper (cas-sc: 0.6 × 468 pt ≈ 281 pt; 1 unit = 1 pt),
    # so fonts (9 pt), line widths and markers read at their nominal size when
    # included at width=0.6\linewidth.
    lw = 1.2
    wrs = exp.(range(log(0.3), log(12.0); length=300))
    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size=(281, 190), fontsize=9, figure_padding=(2, 6, 2, 4))
        ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, limits=(0.3, 12, nothing, nothing),
                  xticks=([1, 10], [L"10^0", L"10^1"]),
                  yticks=(10.0 .^ (-6:-2), [L"10^{%$e}" for e in -6:-2]),
                  xlabel=L"\omega_r\ (\mathrm{rad\ s^{-1}})", ylabel=L"\zeta_{\mathrm{opt}}",
                  xlabelsize=9, ylabelsize=9, xticklabelsize=8, yticklabelsize=8,
                  xlabelpadding=1, ylabelpadding=2, spinewidth=0.6,
                  xtickwidth=0.6, ytickwidth=0.6, xticksize=3, yticksize=3,
                  xminortickwidth=0.4, yminortickwidth=0.4, xminorticksize=1.8, yminorticksize=1.8,
                  topspinevisible=false, rightspinevisible=false,
                  xgridwidth=0.4, ygridwidth=0.4, xgridcolor=(:black, 0.10), ygridcolor=(:black, 0.10),
                  xminorticksvisible=true, xminorticks=IntervalsBetween(9),
                  yminorticksvisible=true, yminorticks=IntervalsBetween(9))
        vspan!(ax, 0.3, 1.3; color=(:black, 0.07))
        for T in TS
            c, ls, lab = STYLE[T]
            lines!(ax, wrs, [zeta_opt(host(T), w) for w in wrs]; color=c, linestyle=ls, linewidth=lw,
                   label=L"plate, %$lab")
        end
        lines!(ax, wrs, [MR1 * k0(host(0.0), w)^2 / 2 for w in wrs]; color=:black,
               linestyle=:dot, linewidth=lw, label=L"bound $m_{\rho,r}k_0^2/2$")
        text!(ax, 0.62, 2e-6; text="ocean\nwaves", align=(:center, :center), fontsize=7, color=:gray35)
        axislegend(ax; position=:lt, framevisible=false, labelsize=7.5, patchsize=(14, 6),
                   patchlabelgap=3, rowgap=0, padding=(2, 2, 1, 1), backgroundcolor=:transparent)
        fig
    end
    save(joinpath(OUT, "resonator_damping.png"), fig; px_per_unit=600 / 72)   # 600 dpi at print size
    save(joinpath(OUT, "resonator_damping.pdf"), fig; pt_per_unit=1)

    # numbers quoted in the remark on optimal damping
    for T in TS, w in (1.0, 10.0)
        h = host(T)
        @printf("  T_ρ=%.1f ω_r=%4.1f: ζ_opt = %.4e, Q_rad = %.4e, bound m_ρ,r k₀²/2 = %.4e\n",
                T, w, zeta_opt(h, w), Q_rad(h, resonator_from_frequency(MR1, w), w), MR1 * k0(h, w)^2 / 2)
    end
end

function main()
    mkpath(OUT)
    damping_figure()
    println("Wrote figures to ", OUT)
end

main()
