#=
finite_plate_2D_asymmetric_absorption_field — Field figure of §6.5 (finite plate in open water, asymmetric absorption).

finite_plate_2D_asymmetric_absorption set-up: free plate L_p = 5 m, T_ρ = 0, H = 10, p = 3, 8 elements per
wavelength (the profile mesh), regular wave incident from the left. Cases:
  (a) bare plate at ω̃ of (b);
  (b) critically damped resonator (m_ρ,r = 0.01, ω_r = 10) at x₁ = 0.55 m, bound 0.94;
  (c) the same resonator at the mirror position x₁ = 4.45 m, bound 0.06.
ω̃(x₁) and γ_r(x₁) come from data/exp_pro/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption/profile.csv; ζ_crit solves
γ_d(ζ) = γ_r as in `FinitePlate2DAsymmetricAbsorption.run_case`. Monolithic solves (`FinitePlate2DTransferCompliance.build`, incident
wave), fields from `FEFunction`. R, T from the open-water fits
(`FinitePlate2DAsymmetricAbsorption.open_water_waves`), 𝒜 from the dashpot power. Check: 𝒜 of (b), (c)
equals the bound to 1e-3 (the bound is reached at critical coupling to 2e-4).

Figure (full width): three x–z strips (3 m of open water, plate, 3 m), fluid
Re φ/φ_I (φ_I = −igA/ω, the incident surface potential, so that φ/φ_I is in phase with η/A; A at the left plate edge),
surface z = s·Re(κ/A) (thin) and s·Re(η/A) (thick), resonator glyph; energy
bars; (d) bound along the plate (profile) with γ_r on a twin axis.

Outputs: data/sims/S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field/fields.jld2, plots/S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field/field.{pdf,png}
Run: julia --project -O1 scripts/S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field.jl [--force]
=#

using DrWatson
using JLD2
using CSV
using DataFrames
using Printf
using LinearAlgebra: lu
using Roots: find_zero, Brent
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026: FinitePlate2DTransferCompliance, FinitePlate2DAsymmetricAbsorption
using HydroElasticFEM_Colomes2026.FinitePlate2DAsymmetricAbsorption: FinitePlate2DAsymmetricAbsorptionParams
using HydroElasticFEM_Colomes2026.References: ResonatorSpec, resonator_from_frequency, alpha
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "finite_plate_2D_asymmetric_absorption_field"
const LP = 5.0
const XS = (b=0.55, c=4.45)
const OPEN = 3.0                       # open water shown on each side (m)
const DEPTH = 1.5                      # depth shown (m)

profile() = filter(r -> r.Lp == LP, CSV.read(joinpath(test_datadir(REPO, "exp_pro", "finite_plate_2D_asymmetric_absorption"), "profile.csv"), DataFrame))

"One monolithic solve with an incident wave: fields on the display grid, R, T, 𝒜."
function solve_case(p, ω, xs_res, res, xg, zg)
    sys = FinitePlate2DTransferCompliance.build(p; ω=ω, ω_mesh=p.ω_r, xs=xs_res, resonators=res, incident=p.amplitude)
    x = lu(sys.A) \ sys.b
    uh = FEFunction(sys.X, x)
    w = FinitePlate2DAsymmetricAbsorption.open_water_waves(p, sys, x, ω)
    A = w.left_in
    R2, T2 = abs2(w.left_out / A), abs2(w.right_out / A)
    xa = xg .+ sys.x0                                  # plate coordinates → absolute
    onplate = (xg .>= 0) .& (xg .<= LP)
    surf = ComplexF64[onplate[i] ? only(sample_x(uh[sys.fmap[:η]], [xa[i]])) :
                      only(sample_x(uh[sys.fmap[:κ]], [xa[i]])) for i in eachindex(xa)]
    d = Dict{String,Any}("A" => A, "R2" => R2, "T2" => T2, "surf" => surf, "onplate" => onplate,
                         "phi" => sample_xz(uh[sys.fmap[:ϕ]], xa, zg), "omega" => ω, "residual" => w.residual)
    if !isempty(res)
        q = FinitePlate2DTransferCompliance.displacements(sys, x)[1]
        η1 = only(FinitePlate2DTransferCompliance.deflection(sys, x, xs_res))
        cg = FinitePlate2DTransferCompliance.c_group(ω, p.H, p.g)
        d["absorbed"] = ω^2 / 2 * res[1].c_ρ * abs2(q - η1) / (p.g * cg / 2 * abs2(A))
        d["q"], d["eta1"], d["x1"] = q, η1, xs_res[1]
    else
        d["absorbed"] = 1 - R2 - T2
    end
    return d
end

function compute()
    pr = profile()
    p = FinitePlate2DAsymmetricAbsorptionParams(Lp=LP, x1=XS.b, elements_per_wavelength=8)
    he = FinitePlate2DTransferCompliance.mesh_size(p, p.ω_r).he
    xg = collect(grid(-OPEN, LP + OPEN, he; per=6))
    zg = collect(grid(-DEPTH, 0.0, he / 2; per=4))
    out = Dict{String,Any}("xs" => xg, "zs" => zg, "Lp" => LP, "g" => p.g,
                           "profile_x" => pr.x1, "profile_bound" => pr.bound, "profile_gamma" => pr.gamma_r)
    for (k, x1) in pairs(XS)
        row = pr[argmin(abs.(pr.x1 .- x1)), :]
        abs(row.x1 - x1) < 1e-9 || error("x₁ = $x1 not in the profile")
        ω̃, γr = row.omega_tilde, row.gamma_r
        γd(ζ) = (r = resonator_from_frequency(p.m_ρr, p.ω_r; ζ=ζ); imag(alpha(r, ω̃)) / abs2(alpha(r, ω̃)))
        ζc = find_zero(ζ -> γd(ζ) - γr, (1e-6, 0.5), Brent())
        rc = resonator_from_frequency(p.m_ρr, p.ω_r; ζ=ζc)
        pk = FinitePlate2DAsymmetricAbsorptionParams(p; x1=x1)
        d = solve_case(pk, ω̃, [x1], [rc], xg, zg)
        @info "case $k" x1 ω̃ ζc d["absorbed"] row.bound d["R2"] d["T2"]
        abs(d["absorbed"] - row.bound) < 1e-3 || error("case $k: 𝒜 = $(d["absorbed"]) vs bound $(row.bound)")
        d["bound"], d["zeta_crit"] = row.bound, ζc
        out[string(k)] = d
    end
    out["a"] = solve_case(p, out["b"]["omega"], Float64[], ResonatorSpec[], xg, zg)
    @info "bare" out["a"]["R2"] out["a"]["T2"]
    return out
end

# ─── Plot ───────────────────────────────────────────────────────────────────

const SHOW, ZSHOW = 2.0, 0.6     # displayed open water (m) and depth (m, ≈ λ)
const S_SURF = 0.12            # surface exaggeration: z = S_SURF·Re(η/A) (m)

function strip!(ax, d, xs, zs, g, lim)
    A = d["A"]
    ω = d["omega"]
    φI = -im * g * A / ω                                # incident surface potential (Airy: in quadrature with η)
    fluid_panel!(ax, xs, zs, real.(d["phi"] ./ φI); lim=lim)
    s = d["surf"] ./ A
    op = d["onplate"]
    left, right = xs .< 0, xs .> LP
    for sg in (1, -1)                                   # upstream envelope: flat = travelling, modulated = standing
        lines!(ax, xs[left], sg .* S_SURF .* abs.(s[left]); color=MUTED, linewidth=0.6, linestyle=:dot)
    end
    lines!(ax, xs[left], S_SURF .* real.(s[left]); color=INK, linewidth=0.7)
    lines!(ax, xs[right], S_SURF .* real.(s[right]); color=INK, linewidth=0.7)
    lines!(ax, xs[op], S_SURF .* real.(s[op]); color=INK, linewidth=2.2)
    if haskey(d, "q")
        resonator_glyph!(ax, d["x1"], d["q"] / A, d["eta1"] / A; A=S_SURF, Aq=0.0, size=0.09, markersize=5)
        qs = @sprintf("%.1f", abs(d["q"] / A))
        text!(ax, d["x1"] + 0.1, 0.17; text=L"|q|/A = %$(qs)", fontsize=7, align=(:left, :center))
    end
end

function plot(d)
    xs, zs, g = d["xs"], d["zs"], d["g"]
    lim = maximum(symlim(real.(d[k]["phi"] ./ (-im * g * d[k]["A"] / d[k]["omega"]))) for k in ("a", "b", "c"))
    titles = Dict("a" => L"\mathrm{(a)\ bare\ plate}",
                  "b" => L"\mathrm{(b)\ resonator\ at}\ x_1 = 0.55\ \mathrm{m},\ \zeta = \zeta_\mathrm{crit}",
                  "c" => L"\mathrm{(c)\ resonator\ at}\ x_1 = 4.45\ \mathrm{m\ (mirror)},\ \zeta = \zeta_\mathrm{crit}")
    XL, ZL = (-SHOW, LP + SHOW), (-ZSHOW, 0.3)
    W = 400.0
    Hs = W * (ZL[2] - ZL[1]) / (XL[2] - XL[1])
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 360), figure_padding=(2, 6, 2, 2))
        for (i, k) in enumerate(("a", "b", "c"))
            ax = Axis(fig[i, 1]; width=W, height=Hs, ylabel=L"z\ \mathrm{(m)}", xticklabelsvisible=false,
                      yticks=[-0.5, 0], title=titles[k], titlesize=8.5, titlealign=:left, titlefont=:regular,
                      titlegap=1)
            strip!(ax, d[k], xs, zs, g, lim)
            xlims!(ax, XL...)
            ylims!(ax, ZL...)
            axb = Axis(fig[i, 2]; width=62, height=14, valign=:center)
            energy_bar!(axb, d[k]["R2"], d[k]["T2"], d[k]["absorbed"])
        end
        # (d) bound along the plate
        axd = Axis(fig[4, 1]; xlabel=L"x\ \mathrm{(m)}", ylabel=L"\mathcal{A}_\mathrm{max}", width=W, height=55, yticks=[0, 0.5, 1])
        axg = Axis(fig[4, 1]; ylabel=L"\gamma_r", yaxisposition=:right, width=W, height=55, ylabelcolor=MUTED,
                   yticklabelcolor=MUTED, rightspinevisible=true, rightspinecolor=MUTED, ytickcolor=MUTED)
        hidexdecorations!(axg); hidespines!(axg, :l, :b, :t)
        o = sortperm(d["profile_x"])
        lines!(axg, d["profile_x"][o], d["profile_gamma"][o]; color=MUTED, linewidth=0.8, linestyle=DASH)
        hlines!(axd, [0.5]; color=GRID, linewidth=0.6, linestyle=:dot)
        lines!(axd, d["profile_x"][o], d["profile_bound"][o]; color=C2, linewidth=1.4)
        for k in ("b", "c")
            scatter!(axd, [d[k]["x1"]], [d[k]["absorbed"]]; color=C2, markersize=6, strokecolor=:white, strokewidth=0.8)
            text!(axd, d[k]["x1"], d[k]["absorbed"]; text=" ($k)", fontsize=7.5, align=(:left, :center))
        end
        vspan!(axd, XL[1], 0; color=SHADE); vspan!(axd, LP, XL[2]; color=SHADE)
        for ax in (axd, axg)
            xlims!(ax, XL...)
        end
        ylims!(axd, 0, 1)
        text!(axd, XL[1] + 0.1, 0.08; text="(d)", fontsize=9, font=:bold, align=(:left, :bottom))
        Colorbar(fig[5, 1]; colormap=CMAP_DIV, limits=(-lim, lim), vertical=false, height=5, width=Relative(0.35),
                 label=L"\mathrm{Re}\,\phi/\phi_I", flipaxis=false)
        Legend(fig[4:5, 2], energy_legend_elements()...; orientation=:vertical, framevisible=false,
               labelsize=7.5, patchsize=(7, 7), rowgap=0, padding=0, valign=:center)
        rowgap!(fig.layout, 3)
        colgap!(fig.layout, 6)
        resize_to_layout!(fig)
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
