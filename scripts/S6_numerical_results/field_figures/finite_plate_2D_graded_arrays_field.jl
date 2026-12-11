#=
finite_plate_2D_graded_arrays_field — Field figure of §6.6 (graded arrays).

finite_plate_2D_graded_arrays frequency set: long free plate with viscous sponges, plate point source,
linear grading ω_r(x) = 10(1 − x/500) down to 1 rad/s, a = 1 m (450
resonators), ζ = 0.02, uniform loading n₀m_ρ,r = 0.01 m; p = 3, 8 elements per
wavelength (as the finite_plate_2D_graded_arrays records). Per frequency (17 values, 1.5:0.5:9.5 rad/s):
one factorisation of the bare plate, G_B,h at the attachment points, Woodbury
solve for the forces (`FinitePlate2DGradedArrays.solve_array`), and the full field
u = A⁻¹(b_s + P f) (as `FinitePlate2DGradedArrays.run_case`). Stored: absorbed power per resonator
(normalised by the incident plate-wave flux), resonator forces, plate deflection
on a fine grid over the array. Check: the total absorbed fraction at ω = 2, 3,
5, 7 equals the finite_plate_2D_graded_arrays record of the same array to 1e-8.

Figure (full width):
  (a) ridgeline of the absorbed power density p(x) = Pᵢ/a against x, one profile
      per ω drawn at its frequency; solid: ω_r(x); dashed: WKB peak
      x* − ζℓΘ/2π; dotted: WKB half-maximum band, half-width ζℓc(Θ);
  (b) |η(x)|/|η_I| (log) at ω = 2, 3, 5, 7 with x*(ω) marked;
  (c) Re(η/η_I) at ω = 5 around x*.

Outputs: data/sims/S6_numerical_results/field_figures/finite_plate_2D_graded_arrays_field/fields.jld2, plots/S6_numerical_results/field_figures/finite_plate_2D_graded_arrays_field/field.{pdf,png}
Run: julia --project -O1 scripts/S6_numerical_results/field_figures/finite_plate_2D_graded_arrays_field.jl [--force]
     (about 2–3 min and up to ~8 GB per frequency; run alone)
=#

using DrWatson
using JLD2
using Printf
using LinearAlgebra: lu
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026: FinitePlate2DTransferCompliance, FinitePlate2DGradedArrays
using HydroElasticFEM_Colomes2026.FinitePlate2DGradedArrays: FinitePlate2DGradedArraysParams
using HydroElasticFEM_Colomes2026.References: ResonatorSpec, energy_flux, k0
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "finite_plate_2D_graded_arrays_field"
const OMEGAS = collect(1.5:0.5:9.5)
const ARRAY_ID = "linear_a=1.0_zeta=0.02_uniform"
const DX = 0.2                                   # plate sampling (m)

findrecord(dir, prefix) = joinpath(dir, only(filter(f -> startswith(f, prefix), readdir(dir))))

function one_frequency(ω)
    p = FinitePlate2DGradedArraysParams(set=:frequency, ω=ω, elements_per_wavelength=8, order=3)
    lay = FinitePlate2DGradedArrays.layout(p)
    xs = FinitePlate2DGradedArrays.points(p)
    arr = only(filter(a -> a.id == ARRAY_ID, FinitePlate2DGradedArrays.arrays(p, xs)))
    ss = lay.s_a .+ xs[arr.idx]
    q = merge(NamedTuple{fieldnames(FinitePlate2DGradedArraysParams)}(Tuple(getfield(p, f) for f in fieldnames(FinitePlate2DGradedArraysParams))),
              (Lp=lay.Lp,))
    sys = FinitePlate2DTransferCompliance.build(q; ω=ω, xs=Float64[], resonators=ResonatorSpec[], zones=x0 -> FinitePlate2DGradedArrays.sponges(p, lay, x0))
    F = lu(sys.A)
    Pm = FinitePlate2DGradedArrays.evaluation_matrix(sys, ss)
    G = FinitePlate2DGradedArrays.green_matrix(F, Pm; block=p.block)
    b_s = Vector(FinitePlate2DGradedArrays.evaluation_matrix(sys, [lay.x_s])[:, 1])
    u_bare = F \ b_s
    η_inc = transpose(Pm) * u_bare
    w1 = FinitePlate2DGradedArrays.plate_waves(p, sys, u_bare, lay.W1)
    flux = energy_flux(FinitePlate2DGradedArrays.host(p), ω, w1.Aplus) / p.ρ
    local_arr = (; arr..., idx=collect(eachindex(ss)))
    f, power = FinitePlate2DGradedArrays.solve_array(ω, G, η_inc, local_arr)
    u = F \ (b_s + Pm * f)
    xg = collect(range(-20.0, xs[arr.idx[end]] + 20.0; step=DX))          # array coordinate
    Pg = FinitePlate2DGradedArrays.evaluation_matrix(sys, lay.s_a .+ xg)
    η = transpose(Pg) * u
    ηI = w1.Aplus * cis(w1.k * (lay.s_a - lay.W1[1]))                       # incident wave at the array origin
    return Dict{String,Any}("omega" => ω, "x_res" => xs[arr.idx], "absorbed" => power ./ flux, "f" => f,
                            "m_r" => [r.m_ρ for r in arr.res], "xg" => xg, "eta" => η, "eta_I" => ηI,
                            "k" => w1.k, "ndofs" => size(sys.A, 1))
end

function compute()
    out = Dict{String,Any}("omegas" => OMEGAS)
    dir = test_datadir(REPO, "sims", "finite_plate_2D_graded_arrays")
    for ω in OMEGAS
        t = @elapsed d = one_frequency(ω)
        @info @sprintf("ω = %.2f: %.0f s, ndofs = %d, 𝒜 = %.4f", ω, t, d["ndofs"], sum(d["absorbed"]))
        if ω in (2.0, 3.0, 5.0, 7.0)
            rec = wload(findrecord(dir, "T_ρ=0.0_elements_per_wavelength=8_gap_decays=6.0_order=3_set=frequency_ω=$(ω)_"))
            Arec = sum(rec["arrays"][ARRAY_ID]["absorbed"])
            abs(sum(d["absorbed"]) - Arec) < 1e-8 || error("ω = $ω: 𝒜 = $(sum(d["absorbed"])) vs record $Arec")
        end
        out[@sprintf("w%.2f", ω)] = d
    end
    return out
end

# ─── Plot ───────────────────────────────────────────────────────────────────

key(ω) = @sprintf("w%.2f", ω)

function plot(d)
    p = FinitePlate2DGradedArraysParams(set=:frequency)
    ζ = 0.02
    ωs = d["omegas"]
    ωr(x) = p.ω_r0 * (1 - x / p.L_g)
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 330), figure_padding=(2, 6, 2, 2))
        # (a) ridgeline
        ax = Axis(fig[1:2, 1]; xlabel=L"x\ \mathrm{(m)}", ylabel=L"\omega\ \mathrm{(rad/s)}", width=250)
        dens_max = maximum(maximum(d[key(ω)]["absorbed"]) for ω in ωs)   # a = 1: P_i/a = P_i
        hscale = 0.9 * step(ωs[1]:0.5:ωs[end]) / dens_max * 2.2
        for ω in reverse(ωs)
            r = d[key(ω)]
            y = ω .+ hscale .* r["absorbed"]
            band!(ax, r["x_res"], fill(ω, length(y)), y; color=(C2, 0.35))
            lines!(ax, r["x_res"], y; color=C2, linewidth=0.8)
        end
        xx = range(0, 450; length=200)
        lines!(ax, xx, ωr.(xx); color=INK, linewidth=1.0)
        wf = range(1.5, 9.5; length=60)
        xpk, lo, hi = Float64[], Float64[], Float64[]
        for ω in wf
            pr = FinitePlate2DGradedArrays.predictions(p, ω, :linear, ζ, :uniform)
            Θ = FinitePlate2DGradedArrays.opacity(p, ω, :linear, :uniform)
            ℓ = p.L_g * ω / p.ω_r0
            c, _ = FinitePlate2DGradedArrays.wkb_width(Θ)
            xp = pr.x_star - ζ * ℓ * Θ / (2π)
            push!(xpk, xp); push!(lo, xp - ζ * ℓ * c); push!(hi, xp + ζ * ℓ * c)
        end
        lines!(ax, xpk, wf; color=INK, linestyle=DASH, linewidth=0.9)
        lines!(ax, lo, wf; color=MUTED, linestyle=:dot, linewidth=0.8)
        lines!(ax, hi, wf; color=MUTED, linestyle=:dot, linewidth=0.8)
        xlims!(ax, -10, 460); ylims!(ax, 1.2, 10.4)
        text!(ax, 30, 9.6; text=L"\omega_r(x)", fontsize=8, align=(:left, :center))
        text!(ax, 0.97, 0.97; text="(a)", space=:relative, fontsize=9, font=:bold, align=(:right, :top))
        # (b) envelopes
        axb = Axis(fig[1, 2]; ylabel=L"|\eta|/|\eta_I|", yscale=log10)
        for (c, ω) in zip((C1, C2, C3, C4), (2.0, 3.0, 5.0, 7.0))
            r = d[key(ω)]
            lines!(axb, r["xg"], max.(abs.(r["eta"] ./ r["eta_I"]), 1e-4); color=c, linewidth=1.0,
                   label=L"\omega = %$(Int(ω))\ \mathrm{rad/s}")
            vlines!(axb, [FinitePlate2DGradedArrays.predictions(p, ω, :linear, ζ, :uniform).x_star]; color=c, linestyle=DASH, linewidth=0.7)
        end
        ylims!(axb, 1e-3, 3)
        axislegend(axb; position=(0.98, 0.45), framevisible=false, labelsize=7, rowgap=0, patchsize=(10, 6))
        tag!(axb, "(b)")
        # (c) snapshot at ω = 5
        axc = Axis(fig[2, 2]; xlabel=L"x\ \mathrm{(m)}", ylabel=L"\mathrm{Re}(\eta/\eta_I)")
        r = d[key(5.0)]
        xst = FinitePlate2DGradedArrays.predictions(p, 5.0, :linear, ζ, :uniform).x_star
        sel = (r["xg"] .> xst - 32) .& (r["xg"] .< xst + 8)
        ηn = r["eta"][sel] ./ r["eta_I"]
        band!(axc, r["xg"][sel], -abs.(ηn), abs.(ηn); color=(C3, 0.18))
        lines!(axc, r["xg"][sel], real.(ηn); color=C3, linewidth=0.8)
        vlines!(axc, [xst]; color=INK, linestyle=DASH, linewidth=0.7)
        text!(axc, xst, 1.4; text=L" x^*", fontsize=8, align=(:left, :center))
        xlims!(axb, -10, 460)
        xlims!(axc, xst - 32, xst + 8)
        ylims!(axc, -1.6, 1.6)
        tag!(axc, "(c)")
        colgap!(fig.layout, 10)
        rowgap!(fig.layout, 4)
        fig
    end
    save_fig(fig, ID, "field")
end

function main(args=ARGS)
    data, _ = produce_or_load(Dict("figure" => ID), joinpath(REPO, "data", "sims", SECTION_DIR, ID);
                              filename=cfg -> "fields", tag=true, gitpath=REPO,
                              force="--force" in args) do cfg
        compute()
    end
    plot(data)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
