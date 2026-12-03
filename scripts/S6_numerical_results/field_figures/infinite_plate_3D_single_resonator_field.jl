#=
infinite_plate_3D_single_resonator_field — Field figure of §6.7 (point resonator on a large 3D plate, test V11).

One bare-plate solve of the infinite_plate_3D_single_resonator reference case (quarter domain, p = 3, 4.5
cells per λ_p, frame from 5λ_p, ω = ω̃ = 9.9506 rad/s) under a unit point load
at the origin, `InfinitePlate3DSingleResonator.solve_one`. Stored: G_h(x, y) on a Cartesian grid of the
quarter [0, 4.5λ_p]² (undamped region) and φ_G on the symmetry plane y = 0,
z ∈ [H − λ_p, H] (plate at z = H). Check: G_h(0) equals the infinite_plate_3D_single_resonator record.

Synthesis (no further solves; Sherman–Morrison as in infinite_plate_3D_single_resonator): unit plane wave
η_inc = e^{ik₀x} along x, resonator force F₁ = 1/(1/α − G_h(0)), scattered field
F₁G_h(|x|, |y|) (mirror symmetry of the point load), for ζ = 0 and ζ_crit.
Displacement potential ψ = φ/(−iω) (∂_zψ = η at the plate): incident
ψ_inc = e^{ik₀x} cosh(k₀z)/(k₀ sinh k₀H), scattered F₁ φ_G/(−iω).

Figure (full width):
  (a) perspective surface of Re η_tot at ζ_crit (vertical exaggeration);
  (b) |η_sc| at ζ = 0 (top view); (c) |η_tot| at ζ_crit: forward shadow;
  (d) Re ψ_tot on the plane y = 0 at ζ_crit.

Outputs: data/sims/S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field/fields.jld2, plots/S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field/field.{pdf,png}
Run (alone: ~3 min, ~9 GB): julia --project -O1 scripts/S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field.jl [--force]
=#

using DrWatson
using JLD2
using Printf
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026.References
include(joinpath(@__DIR__, "..", "..", "..", "src", "S6_numerical_results", "S6_7_3D_plates", "infinite_plate_3D_single_resonator.jl"))
using .InfinitePlate3DSingleResonator
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "infinite_plate_3D_single_resonator_field"
const P1 = HostSpec(g=9.8, ρ=1000.0, H=10.0, m_ρ=0.01, C_ρ=0.49)
const R0 = resonator_from_frequency(0.01, 10.0)
const ΩT = round(renormalised_frequency(P1, R0; dim=3), digits=4)          # 9.9506 (as infinite_plate_3D_single_resonator)
const ZC = critical_damping(P1, R0, ΩT; dim=3) / (2sqrt(R0.k_ρ * R0.m_ρ))   # ζ_crit
const EXTENT = 4.5                                                          # λ_p, inside the undamped region

function compute()
    p = InfinitePlate3DSingleResonatorParams(ω=ΩT)
    l = layout(p)
    rec = Dict{String,Any}()
    ηh, η0, _, uh, fmap = InfinitePlate3DSingleResonator.solve_one(p, l, p.ω; rec=rec, tag="bare")
    G0 = η0 / p.f
    path = test_datadir(REPO, "sims", "infinite_plate_3D_single_resonator")
    f = only(filter(n -> startswith(n, "epw=4.5_frame=3.0_full=false_monolithic=false_order=3_r_sponge=5.0_ω=9.95_"),
                    readdir(path)))
    G0rec = wload(joinpath(path, f))["G0"]
    @info "G0" G0 G0rec
    abs(G0 / G0rec - 1) < 1e-8 || error("G_h(0) = $G0 differs from the infinite_plate_3D_single_resonator record $G0rec")
    xs = collect(range(0.0, EXTENT * l.λ; length=97))
    G = reshape(InfinitePlate3DSingleResonator.eval_on_plate(ηh, vec([GPoint(x, y, p.H) for x in xs, y in xs])), length(xs), length(xs)) ./ p.f
    zs = collect(range(p.H - l.λ, p.H - 1e-9; length=41))
    φh = uh[fmap[:ϕ]]
    φG = reshape(ComplexF64.(sample_points(φh, vec([GPoint(x, 1e-9, z) for x in xs, z in zs]))),
                 length(xs), length(zs)) ./ p.f
    return Dict{String,Any}("xs" => xs, "zs" => zs, "G" => G, "phiG" => φG, "G0" => G0, "omega" => p.ω,
                            "lambda" => l.λ, "H" => p.H, "zeta_crit" => ZC)
end

# ─── Plot ───────────────────────────────────────────────────────────────────

"Full-plane field from the quarter grid (index 1 at the origin), mirrored in x and y."
mirror2(A) = (B = vcat(reverse(A[2:end, :]; dims=1), A); hcat(reverse(B[:, 2:end]; dims=2), B))
mirror1(A) = vcat(reverse(A[2:end, :]; dims=1), A)

function fields(d, ζ)
    ω = d["omega"]
    k = k0(P1, ω)
    F1 = 1 / (inv_alpha(resonator_from_frequency(0.01, 10.0; ζ=ζ), ω) - d["G0"])
    x = vcat(-reverse(d["xs"][2:end]), d["xs"])
    ηsc = F1 .* mirror2(d["G"])
    ηtot = cis.(k .* x) .+ ηsc                       # incident along x, broadcast over y
    ψsc = F1 .* mirror1(d["phiG"]) ./ (-im * ω)
    ψinc = [cis(k * xi) * cosh(k * z) / (k * sinh(k * d["H"])) for xi in x, z in d["zs"]]
    return (; x, k, F1, ηsc, ηtot, ψsc, ψtot=ψinc .+ ψsc)
end

function plot(d)
    λ = d["lambda"]
    f0, fc = fields(d, 0.0), fields(d, d["zeta_crit"])
    ξ = f0.x ./ λ
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 340), figure_padding=(2, 6, 2, 2))
        # (a) perspective surface
        ax = Axis3(fig[1:2, 1]; aspect=(1, 1, 0.3), viewmode=:stretch, perspectiveness=0.3, azimuth=-0.62π, elevation=0.17π, xlabel=L"x/\lambda_p",
                   ylabel=L"y/\lambda_p", zlabel="", zticksvisible=false, zticklabelsvisible=false,
                   xlabeloffset=18, ylabeloffset=18, xticks=-4:2:4, yticks=-4:2:4, protrusions=(0, 0, 0, 0),
                   title=L"\mathrm{(a)}\ \ \mathrm{Re}\,\eta_\mathrm{sc},\ \zeta = 0",
                   titlesize=8.5, titlealign=:left)
        la = symlim(real.(f0.ηsc); q=0.99)
        Z = clamp.(real.(f0.ηsc), -1.5la, 1.5la)              # the near-field peak is clipped
        Z[[hypot(x, y) > EXTENT for x in ξ, y in ξ]] .= NaN   # disc r ≤ 4.5 λ_p (sponge from 5 λ_p)
        surface!(ax, ξ, ξ, Z; color=Z, colormap=CMAP_DIV, colorrange=(-la, la), shading=NoShading, rasterize=3)
        scatter!(ax, [0.0], [0.0], [1.8la]; marker=:dtriangle, markersize=6, color=INK)
        hidespines!(ax)
        zlims!(ax, -4la, 4la)                                # flattened relief
        hidedecorations!(ax)
        text!(ax, 0.02, 0.06; text=L"\mathrm{disc}\ r \le 4.5\,\lambda_p", space=:relative, fontsize=7, color=MUTED)
        # (b), (c) top views
        lims = (b=(0, round(symlim(abs.(f0.ηsc); q=0.98); digits=1)), c=(0, 1.6))
        for (j, (key, F, t)) in enumerate(((:b, abs.(f0.ηsc), L"\mathrm{(b)}\ \ |\eta_\mathrm{sc}|,\ \zeta = 0"),
                                          (:c, abs.(fc.ηtot), L"\mathrm{(c)}\ \ |\eta_\mathrm{tot}|,\ \zeta = \zeta_\mathrm{crit}")))
            axj = Axis(fig[1, 1 + j]; aspect=DataAspect(), title=t, titlesize=8.5, titlealign=:left,
                       xlabel=L"x/\lambda_p", ylabel=j == 1 ? L"y/\lambda_p" : "", xticks=-4:2:4, yticks=-4:2:4,
                       yticklabelsvisible=j == 1)
            hm = heatmap!(axj, ξ, ξ, F; colormap=CMAP_SEQ, colorrange=lims[key], highclip=:white, rasterize=3)
            scatter!(axj, [0.0], [0.0]; marker=:circle, markersize=3.5, color=:white)
            if key == :c
                arrows2d!(axj, [-4.2], [3.6], [1.4], [0.0]; color=:white, shaftwidth=0.8, tipwidth=5, tiplength=5)
            end
            Colorbar(fig[2, 1 + j], hm; vertical=false, height=5, width=Relative(0.8), flipaxis=false,
                     ticklabelsize=7)
        end
        # (d) vertical slice
        axd = Axis(fig[3, 1:3]; aspect=DataAspect(), xlabel=L"x/\lambda_p", ylabel=L"(z - H)/\lambda_p",
                   title=L"\mathrm{(d)}\ \ \mathrm{Re}\,\psi_\mathrm{sc}\ \mathrm{on}\ y = 0,\ \psi = \phi/(-\mathrm{i}\omega),\ \zeta = 0",
                   titlesize=8.5, titlealign=:left, yticks=[-1, 0])
        ψ = real.(f0.ψsc .* f0.k)                          # k ψ: O(1) for a unit wave
        hmd = fluid_panel!(axd, ξ, (d["zs"] .- d["H"]) ./ λ, ψ; lim=round(symlim(ψ; q=0.98); digits=1))
        scatter!(axd, [0.0], [0.0]; marker=:dtriangle, markersize=6, color=INK)
        Colorbar(fig[3, 4], hmd; width=5, label=L"k_0\,\mathrm{Re}\,\psi_\mathrm{sc}", ticklabelsize=7)
        rowgap!(fig.layout, 4)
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
