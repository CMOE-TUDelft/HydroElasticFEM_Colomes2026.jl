#=
S3.2 — Homogeneous local theory: dispersion branches and fluid dilution.
Analytical figures of §3.2 (no FE); all formulas come from
`HydroElasticFEM_Colomes2026.References` (src/references.jl).

Parameters: Table 1 of the paper (density-normalised): g = 9.8, H = 10 m,
m_ρ = 0.01 m, C_ρ = 0.49 m⁵ s⁻², T_ρ ∈ {0, 9.8} m³ s⁻², resonator ω_r = 10 rad/s,
n₀m_ρ,r = 0.01 m (n₀ = 1, m_ρ,r = 0.01).

Figures:
  - fig:homogeneous_branches — LRH_t0.png, LRH_tpositive.png: bare branch ω₀(k)
    and the two local branches ω∓(k) (eq. omega_k_x_closed_form) against ka/π
    (a = 1 m), ω_r line and the anticrossing gap ω₋(k_c), ω₊(k_c) at ±k_c, for
    T_ρ = 0 and T_ρ = 9.8.
  - fig:dilution — graded_dilution.{png,pdf}: (a) hybridisation √μ(k_c),
    μ = n₀m_ρ,r/(m_ρ + M_f,ρ(k_c)), against ω_r at fixed n₀m_ρ,r = 0.01 m, with the
    limp-surface upper bound ω_r√(n₀m_ρ,r/g); (b) resonator mass n₀m_ρ,r needed to
    keep the Fig. 1 hybridisation (√μ at ω_r = 10, T_ρ = 0) along a frequency-graded
    population, with the lower bound μg/ω_r². Shaded: ocean waves (0.3–1.3 rad/s)
    and the Liu et al. (2025) range (8–11 rad/s).

Sources: ports of scripts/paper_figures/fig_dispersion.jl (Plots.jl) and
scripts/paper_figures/fig_graded_dilution.py (matplotlib).

Outputs:
  plots/S3_2/LRH_t0.png, plots/S3_2/LRH_tpositive.png, plots/S3_2/graded_dilution.{png,pdf}
  (stdout: k_c markers and the dilution numbers quoted in the text)

Run:
  julia --project -O1 scripts/S3_local_theory/S3_2_homogeneous/S3_2_homogeneous_figures.jl
=#

using CairoMakie
using Printf
using HydroElasticFEM_Colomes2026.References

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const OUT = joinpath(REPO, "plots", "S3_2")

# ─── Parameters (Table 1) ───────────────────────────────────────────────────

host(T_ρ) = HostSpec(g=9.8, H=10.0, m_ρ=0.01, T_ρ=T_ρ, C_ρ=0.49)
const RESONATOR = resonator_from_frequency(0.01, 10.0)
const N0 = 1.0
const MR = N0 * RESONATOR.m_ρ                  # n₀m_ρ,r = 0.01 m
const TS = (0.0, 9.8)

"Hybridisation parameter μ(k_c) = n₀m_ρ,r/(m_ρ + M_f,ρ(k_c)) of a resonator tuned to ω_r."
function mu_c(h::HostSpec, ω_r; Mr=MR)
    kc = k0(h, ω_r)                            # 𝒟₀(k_c, ω_r) = 0, i.e. ω₀(k_c) = ω_r
    return Mr / (h.m_ρ + added_mass(kc, h.H))
end
"Effective inertia m_ρ + M_f,ρ(k_c) at the crossing with ω_r."
inertia_c(h::HostSpec, ω_r) = h.m_ρ + added_mass(k0(h, ω_r), h.H)

# ─── fig:homogeneous_branches ───────────────────────────────────────────────

function dispersion_panel(title, tag, h)
    ka_π = collect(range(-π, π; length=701)) ./ π
    k = max.(abs.(ka_π) .* π, eps(Float64))
    br = local_branches.(Ref(h), Ref(RESONATOR), N0, k)
    kc = crossing_wavenumber(h, RESONATOR)
    bc = local_branches(h, RESONATOR, N0, kc)
    @printf("  %s: k_c = %.10f m⁻¹ (k_c/π = %.8f), ω₋(k_c) = %.10f, ω₊(k_c) = %.10f\n",
            tag, kc, kc / π, bc.lower, bc.upper)

    fig = with_theme(theme_latexfonts()) do
        fig = Figure(size=(720, 480), fontsize=14)
        ax = Axis(fig[1, 1]; xlabel=L"ka/\pi", ylabel=L"\omega\ (\mathrm{rad\ s^{-1}})",
                  title=title, titlesize=18, limits=(-1, 1, 0, 15),
                  xticks=-1:0.5:1, yticks=0:5:15)
        lines!(ax, ka_π, bare_frequency.(Ref(h), k); color=:black, linewidth=2, label="Bare reference")
        lines!(ax, ka_π, getproperty.(br, :lower); color=:royalblue, linewidth=2, label="LRH plate lower")
        lines!(ax, ka_π, getproperty.(br, :upper); color=:firebrick, linewidth=2, label="LRH plate upper")
        hlines!(ax, [natural_frequency(RESONATOR)]; color=:gray, linestyle=:dash, label=L"\omega_r")
        xc = kc / π
        for s in (-1, 1)
            lines!(ax, [s * xc, s * xc], [bc.lower, bc.upper]; color=:black, linestyle=:dot, linewidth=1)
        end
        scatter!(ax, [-xc, -xc, xc, xc], [bc.lower, bc.upper, bc.lower, bc.upper]; color=:black,
                 marker=:diamond, markersize=11, label=L"\text{anticrossing gap at }k_c")
        axislegend(ax; position=:ct, labelsize=13, rowgap=-4, padding=(8, 8, 4, 4))
        fig
    end
    return fig
end

function dispersion_figures()
    println("fig:homogeneous_branches")
    for (T, name, title) in ((0.0, "LRH_t0.png", L"\text{LRH plate},\ T_\rho=0"),
                             (9.8, "LRH_tpositive.png", L"\text{LRH plate},\ T_\rho>0"))
        fig = dispersion_panel(title, "T_ρ = $T", host(T))
        save(joinpath(OUT, name), fig; px_per_unit=3.75)
    end
end

# ─── fig:dilution ───────────────────────────────────────────────────────────

const HOST_STYLE = ((0.0, colorant"#2a78d6", :solid, L"Plate, $T_\rho=0$"),
                    (9.8, colorant"#eb6834", :dash, L"Plate, $T_\rho=9.8$"))

function style_axis!(ax)
    vspan!(ax, [0.3, 8.0], [1.3, 11.0]; color=(:black, 0.08))
    ax.xgridcolor = (:black, 0.12)
    ax.ygridcolor = (:black, 0.12)
    return ax
end

function dilution_figure()
    ω_ref = 10.0                                # reference resonance (Fig. 1)
    μ_target = mu_c(host(0.0), ω_ref)            # keep the Fig. 1 hybridisation along the array
    ωr = exp.(range(log(0.3), log(12.0); length=400))
    g = host(0.0).g

    fig = with_theme(theme_latexfonts()) do
    fig = Figure(size=(960, 380), fontsize=12)
    common = (xscale=log10, yscale=log10, xlabel=L"Resonator frequency $\omega_r$ (rad s$^{-1}$)",
              titlealign=:left, titlefont=:regular, titlesize=13,
              topspinevisible=false, rightspinevisible=false,
              xticks=([1, 10], [L"10^0", L"10^1"]), xminorticksvisible=true,
              xminorticks=IntervalsBetween(9))
    # (a) hybridisation at fixed resonator mass
    ax1 = Axis(fig[1, 1]; common..., ylabel=L"Hybridisation $\sqrt{\mu(k_c)}$",
               title=L"(a) Fixed resonator mass, $n_0m_{\rho,r}=0.01$ m",
               limits=(0.3, 12, 0.01, 0.6), yticks=([0.01, 0.1], [L"10^{-2}", L"10^{-1}"]), yminorticksvisible=true, yminorticks=IntervalsBetween(9))
    style_axis!(ax1)
    lines!(ax1, ωr, ωr .* sqrt(MR / g); color=(:black, 0.85), linestyle=:dot, linewidth=2.5,
           label=L"Upper bound $\omega_r\sqrt{n_0m_{\rho,r}/g}$")
    for (T, c, ls, lab) in HOST_STYLE
        lines!(ax1, ωr, [sqrt(mu_c(host(T), w)) for w in ωr]; color=c, linestyle=ls, linewidth=2.5, label=lab)
    end
    text!(ax1, 0.62, 0.0115; text="ocean\nwaves", align=(:center, :bottom), fontsize=10, color=:gray35)
    text!(ax1, 9.4, 0.0115; text="Liu et al.\n(2025)", align=(:center, :bottom), fontsize=10, color=:gray35)
    axislegend(ax1; position=:lt, framevisible=false, labelsize=11)

    μstr = @sprintf("%.3f", sqrt(μ_target))
    # (b) resonator mass needed to keep the Fig. 1 hybridisation along the array
    ax2 = Axis(fig[1, 2]; common..., ylabel=L"Required $n_0m_{\rho,r}$ (m)",
               title=L"(b) Fixed hybridisation, $\sqrt{\mu}=%$(μstr)$",
               xgridvisible=true, yminorticksvisible=true, yminorticks=IntervalsBetween(9))
    xlims!(ax2, 0.3, 12)
    style_axis!(ax2)
    lines!(ax2, ωr, μ_target * g ./ ωr .^ 2; color=(:black, 0.85), linestyle=:dot, linewidth=2.5,
           label=L"Lower bound $\mu\,g/\omega_r^2$")
    for (T, c, ls, lab) in HOST_STYLE
        lines!(ax2, ωr, [μ_target * inertia_c(host(T), w) for w in ωr]; color=c, linestyle=ls,
               linewidth=2.5, label=lab)
    end
    axislegend(ax2; position=:rt, framevisible=false, labelsize=11)
    fig
    end

    save(joinpath(OUT, "graded_dilution.png"), fig; px_per_unit=3)
    save(joinpath(OUT, "graded_dilution.pdf"), fig)

    # numbers quoted in the text
    println("fig:dilution")
    @printf("  μ_target = %.12f, √μ_target = %.12f\n", μ_target, sqrt(μ_target))
    for T in TS
        h = host(T)
        @printf("  T_ρ=%.1f: mass ratio needed ω_r=1 vs 10: %.4f; √μ at 1: %.8f, at 10: %.8f, at 8: %.8f, at 11: %.8f\n",
                T, inertia_c(h, 1.0) / inertia_c(h, 10.0), sqrt(mu_c(h, 1.0)), sqrt(mu_c(h, 10.0)),
                sqrt(mu_c(h, 8.0)), sqrt(mu_c(h, 11.0)))
        @printf("     √μ / bound at 10: %.6f; at 1: %.6f\n",
                sqrt(mu_c(h, 10.0)) / (10sqrt(MR / g)), sqrt(mu_c(h, 1.0)) / sqrt(MR / g))
    end
    for w in (0.5, 1.0)
        s = 0.1
        lb = s^2 * g / w^2
        act = s^2 * inertia_c(host(0.0), w)
        @printf("  ω_r=%.1f, √μ=%.1f: lower bound n₀m_ρ,r = %.6f m (%.0f kg/m²); Table host H=10: %.6f m (%.0f kg/m²)\n",
                w, s, lb, 1000lb, act, 1000act)
    end
    @printf("  limp surface √μ at ω_r = 10: %.12f\n", 10sqrt(MR / g))
end

function main()
    mkpath(OUT)
    dispersion_figures()
    dilution_figure()
    println("Wrote figures to ", OUT)
end

main()
