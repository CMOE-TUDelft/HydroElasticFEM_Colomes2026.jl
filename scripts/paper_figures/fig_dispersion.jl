#=
fig_dispersion.jl — homogeneous dispersion figures of the local theory.

Plots the bare branch and the two local branches of `References` against ka/π for
the Table 1 parameters (T_ρ = 0 and T_ρ = 9.8), with the anticrossing gap marked
at ±k_c. Writes plots/paper/LRH_t0.png and plots/paper/LRH_tpositive.png.

Usage:
  julia --project=envs/paper_figures -e 'using Pkg; Pkg.instantiate()'
  julia --project=envs/paper_figures scripts/paper_figures/fig_dispersion.jl
=#

ENV["GKSwstype"] = "100"   # headless GR

using Plots
using LaTeXStrings

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(REPO, "src", "references.jl"))
using .References

const OUT = joinpath(REPO, "plots", "paper")

# k_c (ω_p(k_c) = ω_r) in m⁻¹, ω₋(k_c), ω₊(k_c), checked against `References` in `main`
const KC = (T0=(k=2.7415, lower=9.2166, upper=10.8500),
    Tpositive=(k=1.9263, lower=9.3362, upper=10.7110))

const XLAB = L"ka/\pi"
const YLAB = L"\omega\ (\mathrm{rad\ s^{-1}})"

host(T_ρ) = HostSpec(g=9.8, H=10.0, m_ρ=0.01, T_ρ=T_ρ, C_ρ=0.49)
const RESONATOR = resonator_from_frequency(0.01, 10.0)
const N0 = 1.0

function dispersion_table(h, ka_π)
    k = max.(abs.(ka_π) .* π, eps(Float64))
    branches = local_branches.(Ref(h), Ref(RESONATOR), N0, k)
    return (ka_π=ka_π, bare=bare_frequency.(Ref(h), k),
        lower=getproperty.(branches, :lower), upper=getproperty.(branches, :upper))
end

function check_kc(h, kc, tag)
    br = local_branches(h, RESONATOR, N0, kc.k)
    dk = abs(crossing_wavenumber(h, RESONATOR) - kc.k)
    (dk < 1e-3 && abs(br.lower - kc.lower) < 2e-3 && abs(br.upper - kc.upper) < 2e-3) ||
        error("k_c marker mismatch $tag: $br vs $kc")
    println("check: k_c markers $tag agree with References (|Δk_c| = $dk)")
end

function panel(title, table, kc)
    p = Plots.plot(table.ka_π, table.bare; label=L"\mathrm{Bare\ reference}",
        color=:black, linewidth=2, xlabel=XLAB, ylabel=YLAB, title=title,
        legend=:top, grid=true, xlims=(-1, 1), ylims=(0.0, 15.0), size=(900, 600), dpi=300,
        fontfamily="Computer Modern", left_margin=6Plots.mm, bottom_margin=3Plots.mm)
    Plots.plot!(p, table.ka_π, table.lower; label=L"\mathrm{LRH\ plate\ lower}",
        color=:royalblue, linewidth=2)
    Plots.plot!(p, table.ka_π, table.upper; label=L"\mathrm{LRH\ plate\ upper}",
        color=:firebrick, linewidth=2)
    Plots.plot!(p, [-1, 1], fill(natural_frequency(RESONATOR), 2); label=L"\omega_r",
        color=:gray, linestyle=:dash)
    xc = kc.k / π
    for (s, lab) in ((-1, false), (1, L"\mathrm{anticrossing\ gap\ at}\ k_c"))
        Plots.plot!(p, [s * xc, s * xc], [kc.lower, kc.upper]; color=:black,
            linestyle=:dot, linewidth=1, label=false)
        Plots.scatter!(p, [s * xc, s * xc], [kc.lower, kc.upper]; color=:black,
            markershape=:diamond, markersize=5, markerstrokewidth=0, label=lab)
    end
    return p
end

function main()
    Plots.gr()
    mkpath(OUT)
    ka_π = collect(range(-pi, pi; length=701)) ./ π
    h0, hp = host(0.0), host(9.8)
    check_kc(h0, KC.T0, "T_ρ=0")
    check_kc(hp, KC.Tpositive, "T_ρ=9.8")
    savefig(panel(L"\mathrm{LRH\ plate},\ T_\rho=0", dispersion_table(h0, ka_π), KC.T0),
        joinpath(OUT, "LRH_t0.png"))
    savefig(panel(L"\mathrm{LRH\ plate},\ T_\rho>0", dispersion_table(hp, ka_π), KC.Tpositive),
        joinpath(OUT, "LRH_tpositive.png"))
    println("Wrote figures to ", OUT)
end

main()
