#=
S4.2 — Bloch lattices: exact line-array bands, complete stop band against the
spacing. Analytical figures of §4.2 (no FE).

Parameters: Table 1 of the paper (density-normalised): g = 9.8, H = 10 m,
m_ρ = 0.01 m, C_ρ = 0.49 m⁵ s⁻², T_ρ ∈ {0, 9.8} m³ s⁻², ω_r = 10 rad/s.

Figures:
  - fig:lat_bands — discrete_vs_homogenised_bands.png: exact Bloch bands of a
    floating line array, 1/α(ω) = 𝒮(q, ω) (eq. lat_bloch; a = 1 m,
    m_ρ,r = 0.01 m²), against the homogenised local branches ω∓(q)
    (eq. omega_k_x_closed_form, n₀ = 1/a), with the exact complete gap
    [ω_X, ω_Γ] shaded, for T_ρ = 0 and T_ρ = 9.8.
  - fig:lattice_stopband — lattice_stopband.{png,pdf}: complete stop band
    (ω_Γ − ω_X)/ω_r of a line array at fixed loading n₀m_ρ,r = 0.01 m against the
    spacing a k_c/π: exact lattice sums (markers, table below) and the asymptotic law
    (eq. gap_asymptotic), with the homogenised in-vacuo metaplate gap
    √(1 + n₀m_ρ,r/m_ρ) − 1.
  (The optimal-damping figure fig:zeta_opt, ex panel (b) of lattice_design, is now
  produced by scripts/S4_discrete_theory/S4_1_single_resonator/S4_1_single_resonator_figures.jl.)

Exact stop-band table (fig:lattice_stopband): for a ∈ {0.25, 0.35, 0.5, 0.7,
0.85, 1.0, 1.1} m and T_ρ ∈ {0, 9.8}, m_ρ,r = 0.01 a: ω_Γ (eq. lat_gamma),
ω_X = largest Bloch root below ω_Γ over q ∈ [1e-4, π/a] (81 q, 5000 ω points
in [0.6ω_r, ω_Γ)), Π_L (eq. lat_PiL), gap = (ω_Γ − ω_X)/ω_r and the truncated
local gap trunc = (ω_r − ω₋(π/a))/ω_r. Lattice sums use |n| ≤ 4000 max(1, a).

Formulas from `HydroElasticFEM_Colomes2026.References` (omega_gamma_1d,
lattice_compliance_number_1d, local_branches, gap_asymptotic_1d,
crossing_wavenumber); the band scans use a local, precomputed form of
lattice_sum_1d (same truncation and tail) for speed.

Sources: ports of scripts/paper_figures/fig_discrete_bands.py,
scripts/paper_figures/fig_lattice_design.py and scripts/paper_figures/gap_regime.py.

Outputs:
  data/exp_pro/S4_discrete_theory/S4_2_bloch_lattices/gap_regime.csv   exact stop-band table (reused unless --force)
  plots/S4_discrete_theory/S4_2_bloch_lattices/discrete_vs_homogenised_bands.png, plots/S4_discrete_theory/S4_2_bloch_lattices/lattice_stopband.{png,pdf}

Run:
  julia --project -O1 scripts/S4_discrete_theory/S4_2_bloch_lattices/S4_2_lattice_figures.jl [--force]
=#

using CairoMakie
using CSV
using DataFrames
using Printf
using Roots: find_zero, Bisection
using HydroElasticFEM_Colomes2026.References

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const OUT = joinpath(REPO, "plots", relpath(@__DIR__, joinpath(REPO, "scripts")))   # plots/ and data/ mirror scripts/
const DATA = joinpath(REPO, "data", "exp_pro", relpath(@__DIR__, joinpath(REPO, "scripts")))   # data/ mirrors scripts/
const GAP_CSV = joinpath(DATA, "gap_regime.csv")

# ─── Parameters (Table 1) ───────────────────────────────────────────────────

host(T_ρ) = HostSpec(g=9.8, H=10.0, m_ρ=0.01, T_ρ=T_ρ, C_ρ=0.49)
const ΩR = 10.0
const MR = 0.01                                  # n₀m_ρ,r (m), fixed loading of the gap study
const TS = (0.0, 9.8)
const SPACINGS = (0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.1)

# ─── Lattice sum 𝒮(q, ω), precomputed in n ──────────────────────────────────

"""
𝒮(q, ω) = (1/a) Σ_{|n|≤N} 1/𝒟₀(q + 2πn/a, ω) + bending/tension tail, as
`References.lattice_sum_1d`, with the ω-independent parts K = g + T_ρk² + C_ρk⁴
and M = m_ρ + M_f,ρ(k) of 𝒟₀ = K − ω²M precomputed (terms with k = 0 vanish).
"""
struct LatticeSum
    K::Vector{Float64}
    M::Vector{Float64}
    tail::Float64
    a::Float64
end

function LatticeSum(h::HostSpec, q, a; N::Int=4000, exclude_zero::Bool=false)
    K, M = Float64[], Float64[]
    for n in (-N):N
        (exclude_zero && n == 0) && continue
        k = abs(q + 2π * n / a)
        k > 1e-12 || continue
        push!(K, h.g + h.T_ρ * k^2 + h.C_ρ * k^4)
        push!(M, h.m_ρ + added_mass(k, h.H))
    end
    tail = h.C_ρ > 0 ? 2 / (h.C_ρ * (2π / a)^4) / (3N^3) :
           h.T_ρ > 0 ? 2 / (h.T_ρ * (2π / a)^2) / N : 0.0
    return LatticeSum(K, M, tail, a)
end

function (S::LatticeSum)(ω)
    ω2 = ω^2
    s = 0.0
    @inbounds @simd for i in eachindex(S.K)
        s += 1 / (S.K[i] - ω2 * S.M[i])
    end
    return (s + S.tail) / S.a
end

"Bloch roots of 1/α(ω) = 𝒮(q, ω) in the grid `ωs`, as `References.bloch_roots_1d` (pole crossings rejected)."
function bloch_roots(r::ResonatorSpec, S::LatticeSum, ωs)
    f(ω) = real(inv_alpha(r, ω)) - S(ω)
    fs = f.(ωs)
    roots = Float64[]
    for i in 1:(length(ωs) - 1)
        (isfinite(fs[i] * fs[i + 1]) && fs[i] * fs[i + 1] < 0) || continue
        ω = find_zero(f, (ωs[i], ωs[i + 1]), Bisection(); xatol=0.0, xrtol=4eps())
        abs(f(ω)) < 1e-6 * (1 + abs(fs[i]) + abs(fs[i + 1])) && push!(roots, ω)
    end
    return roots
end

# ─── Exact stop band against the spacing (ex gap_regime.py) ──────────────────

function gap_case(a, T)
    h = host(T)
    r = resonator_from_frequency(MR * a, ΩR)     # n₀m_ρ,r = MR, n₀ = 1/a
    N = floor(Int, 4000 * max(1, a))
    ωG = omega_gamma_1d(h, r, a; N=N)
    PiL = lattice_compliance_number_1d(h, r, a; N=N)
    ωs = range(0.6ΩR, ωG * (1 - 1e-9); length=5000)
    ωX = -Inf
    for q in range(1e-4, π / a; length=81)
        roots = bloch_roots(r, LatticeSum(h, q, a; N=N), ωs)
        isempty(roots) || (ωX = max(ωX, maximum(roots)))
    end
    ωtr = local_branches(h, r, 1 / a, π / a).lower     # local lower branch truncated at q = π/a
    return (a=a, T=T, wX=ωX, wG=ωG, PiL=PiL, gap=(ωG - ωX) / ΩR, trunc=(ΩR - ωtr) / ΩR)
end

function gap_regime(; force::Bool=false)
    if isfile(GAP_CSV) && !force
        println("Reusing ", relpath(GAP_CSV, REPO), " (--force to recompute)")
        return CSV.read(GAP_CSV, DataFrame)
    end
    rows = NamedTuple[]
    for T in TS, a in SPACINGS
        t = @elapsed row = gap_case(a, T)
        push!(rows, row)
        @printf("  gap_regime a=%.2f T=%.1f: ω_X=%.10f ω_Γ=%.10f gap=%.6e trunc=%.6e (%.1f s)\n",
                a, T, row.wX, row.wG, row.gap, row.trunc, t)
    end
    df = DataFrame(rows)
    mkpath(DATA)
    CSV.write(GAP_CSV, df)
    println("Wrote ", relpath(GAP_CSV, REPO))
    return df
end

"Compare with the legacy data/exp_pro/theory/gap_regime.json if it is still present."
function compare_legacy(df)
    old = joinpath(REPO, "data", "exp_pro", "theory", "gap_regime.json")
    isfile(old) || return
    txt = read(old, String)
    worst = 0.0
    for blk in eachmatch(r"\{([^}]*)\}", txt)
        d = Dict(m[1] => parse(Float64, m[2]) for m in eachmatch(r"\"(\w+)\":\s*([-+0-9.eE]+)", blk[1]))
        row = df[(df.a .== d["a"]) .& (df.T .== d["T"]), :]
        nrow(row) == 1 || continue
        for c in ("wX", "wG", "PiL", "gap", "trunc")
            worst = max(worst, abs(row[1, c] - d[c]) / abs(d[c]))
        end
    end
    @printf("  legacy gap_regime.json: max relative difference over wX, wG, PiL, gap, trunc = %.2e\n", worst)
end

# ─── fig:lat_bands ──────────────────────────────────────────────────────────

function bands_figure()
    a, mr = 1.0, 0.01
    r = resonator_from_frequency(mr, ΩR)
    qs = range(2e-3, π / a; length=161)
    ωs = range(6, 13; length=3501)
    kk = range(2e-3, π / a; length=800)
    println("fig:lat_bands")
    # Drawn at the full \textwidth of the paper (cas-sc: 468 pt; 1 unit = 1 pt),
    # so fonts (9 pt), line widths and markers read at their nominal size.
    cband, cgap = colorant"#1f5fa8", colorant"#ff7f0e"
    lw = 1.2
    fig = with_theme(theme_latexfonts()) do
    fig = Figure(size=(468, 185), fontsize=9, figure_padding=(2, 6, 2, 2))
    axs = [Axis(fig[1, j]; xlabel=L"qa/\pi", limits=(0, 1, 6, 13), title=t,
                xticks=(0:0.2:1, [L"%$x" for x in ("0", "0.2", "0.4", "0.6", "0.8", "1")]),
                yticks=6:13, titlesize=9, titlegap=3, titlefont=:regular,
                xlabelsize=9, ylabelsize=9, xticklabelsize=8, yticklabelsize=8,
                xlabelpadding=1, ylabelpadding=2, spinewidth=0.6, xtickwidth=0.6, ytickwidth=0.6,
                xticksize=3, yticksize=3, xgridvisible=false, ygridvisible=false)
           for (j, t) in enumerate((L"T_\rho=0", L"T_\rho=9.8\ \mathrm{m^3\,s^{-2}}"))]
    axs[1].ylabel = L"\omega\ (\mathrm{rad\ s^{-1}})"
    linkyaxes!(axs...)
    hideydecorations!(axs[2]; ticks=false)
    colgap!(fig.layout, 10)
    for (ax, T) in zip(axs, TS)
        h = host(T)
        Q, W = Float64[], Float64[]
        for q in qs, ω in bloch_roots(r, LatticeSum(h, q, a), ωs)
            push!(Q, q * a / π)
            push!(W, ω)
        end
        br = local_branches.(Ref(h), Ref(r), 1 / a, kk)
        ωG = omega_gamma_1d(h, r, a)
        lo = maximum(w for w in W if 9 < w < ωG - 1e-6)
        @printf("  T_ρ=%.1f: complete gap ω_X = %.12f, ω_Γ = %.12f\n", T, lo, ωG)
        hspan!(ax, lo, ωG; color=(cgap, 0.3))
        hlines!(ax, [ΩR]; color=:gray45, linewidth=0.8, linestyle=:dot)
        for b in (:lower, :upper)
            lines!(ax, kk .* a ./ π, getproperty.(br, b); color=cband, linestyle=(:dash, :dense), linewidth=lw)
        end
        scatter!(ax, Q, W; color=:black, markersize=2.2, strokewidth=0)
    end
    leg = [LineElement(color=cband, linestyle=(:dash, :dense), linewidth=lw),
           MarkerElement(color=:black, marker=:circle, markersize=3.5),
           PolyElement(color=(cgap, 0.3)),
           LineElement(color=:gray45, linestyle=:dot, linewidth=0.8)]
    axislegend(axs[1], leg, ["homogenised (local)", "exact lattice", "complete gap (exact)", L"\omega_r"];
               position=:lt, framevisible=true, framewidth=0.4, framecolor=(:black, 0.3),
               backgroundcolor=(:white, 0.9), labelsize=7.5, patchsize=(14, 6), patchlabelgap=3,
               rowgap=0, padding=(4, 4, 2, 2), margin=(4, 0, 0, 4))
    fig
    end
    save(joinpath(OUT, "discrete_vs_homogenised_bands.png"), fig; px_per_unit=600 / 72)   # 600 dpi at print size
    save(joinpath(OUT, "discrete_vs_homogenised_bands.pdf"), fig; pt_per_unit=1)
end

# ─── fig:lattice_stopband ───────────────────────────────────────────────────

const STYLE = Dict(0.0 => (colorant"#2a78d6", :solid, :circle, L"$T_\rho=0$"),
                   9.8 => (colorant"#eb6834", (:dash, :dense), :rect, L"$T_\rho=9.8$"))

function stopband_figure(df)
    println("fig:lattice_stopband")
    # Single-panel figure drawn at 0.6\textwidth of the paper
    # (cas-sc: 0.6 × 468 pt ≈ 281 pt; 1 unit = 1 pt), so fonts (9 pt), line widths
    # and markers read at their nominal size when included at width=0.6\linewidth.
    lw = 1.2
    W, Hf = 281, 190
    with_theme(theme_latexfonts()) do
        common = (xscale=log10, yscale=log10,
                  xlabelsize=9, ylabelsize=9, xticklabelsize=8, yticklabelsize=8,
                  xlabelpadding=1, ylabelpadding=2, spinewidth=0.6,
                  xtickwidth=0.6, ytickwidth=0.6, xticksize=3, yticksize=3,
                  xminortickwidth=0.4, yminortickwidth=0.4, xminorticksize=1.8, yminorticksize=1.8,
                  topspinevisible=false, rightspinevisible=false,
                  xgridwidth=0.4, ygridwidth=0.4, xgridcolor=(:black, 0.10), ygridcolor=(:black, 0.10),
                  xminorticksvisible=true, xminorticks=IntervalsBetween(9),
                  yminorticksvisible=true, yminorticks=IntervalsBetween(9))
        legstyle = (framevisible=false, labelsize=7.5, patchsize=(14, 6), patchlabelgap=3,
                    rowgap=0, padding=(2, 2, 1, 1), backgroundcolor=:transparent)
        # complete stop band against the spacing (fig:lattice_stopband)
        fig = Figure(size=(W, Hf), fontsize=9, figure_padding=(2, 6, 2, 4))
        a1 = Axis(fig[1, 1]; common..., limits=(0.1, 1.05, 3e-5, 1),
                  xticks=([0.1, 0.2, 0.5, 1.0], [L"0.1", L"0.2", L"0.5", L"1"]),
                  yticks=(10.0 .^ (-4:0), [L"10^{%$e}" for e in -4:0]),
                  xlabel=L"a\,k_c/\pi", ylabel=L"\Delta\omega/\omega_r")
        for T in TS
            c, ls, mk, lab = STYLE[T]
            h = host(T)
            kc = crossing_wavenumber(h, resonator_from_frequency(MR, ΩR))
            aa = range(0.15, 0.9π / kc; length=120)
            asym = [gap_asymptotic_1d(h, resonator_from_frequency(MR * a, ΩR), a) for a in aa]
            lines!(a1, aa .* kc ./ π, asym; color=c, linestyle=ls, linewidth=lw)
            sub = df[df.T .== T, :]
            scatter!(a1, sub.a .* kc ./ π, sub.gap; color=c, marker=mk, markersize=5,
                     strokewidth=0.5, strokecolor=:black)
            for row in eachrow(sub)
                @printf("  T_ρ=%.1f a=%.2f: a k_c/π=%.6f exact %.6e asym %.6e trunc %.6e ratio %.3f\n", T, row.a,
                        row.a * kc / π, row.gap,
                        gap_asymptotic_1d(h, resonator_from_frequency(MR * row.a, ΩR), row.a), row.trunc,
                        row.gap / row.trunc)
            end
            @printf("  T_ρ=%.1f: k_c/π = %.12f\n", T, kc / π)
        end
        hlines!(a1, [sqrt(1 + MR / host(0.0).m_ρ) - 1]; color=:black, linestyle=:dot, linewidth=lw)
        text!(a1, 0.105, 0.33; text=L"in vacuo: $\sqrt{1+n_0m_{\rho,r}/m_\rho}-1$",
              align=(:left, :top), fontsize=7.5, color=:gray25)
        # one entry per host: line = asymptotic law, symbol = exact lattice sums
        legA = [[LineElement(color=STYLE[T][1], linestyle=STYLE[T][2], linewidth=lw),
                 MarkerElement(color=STYLE[T][1], marker=STYLE[T][3], markersize=5,
                               strokewidth=0.5, strokecolor=:black)] for T in TS]
        axislegend(a1, legA, [STYLE[T][4] for T in TS]; legstyle..., position=:rb, patchsize=(18, 6))
        save(joinpath(OUT, "lattice_stopband.png"), fig; px_per_unit=600 / 72)   # 600 dpi at print size
        save(joinpath(OUT, "lattice_stopband.pdf"), fig; pt_per_unit=1)
    end
end

function main(args=ARGS)
    force = "--force" in args
    mkpath(OUT)
    df = gap_regime(; force=force)
    compare_legacy(df)
    bands_figure()
    stopband_figure(df)
    println("Wrote figures to ", OUT)
end

main()
