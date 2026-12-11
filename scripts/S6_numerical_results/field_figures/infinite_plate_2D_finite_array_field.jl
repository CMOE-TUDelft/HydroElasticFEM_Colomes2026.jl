#=
infinite_plate_2D_finite_array_field — Field figure of §6.4 (finite arrays, decay in the stop band).

infinite_plate_2D_finite_array set-up: N = 20 identical lossless resonators, a = 1 m, T_ρ = 0, p = 3,
4 elements per cell (the response-curve mesh of the paper), at the 61 "fine"
frequencies of the infinite_plate_2D_finite_array curve sweep (9.55–10.05 rad/s, across [ω_X, ω_Γ]).
Per frequency: one solve with the array and one of the bare plate (incident
field); η(x) on the surface and q_n are stored; φ(x, z) over the full depth at
two frequencies in the stop band. Check: |T| re-extracted with
`InfinitePlate2DFiniteArray.scattering` at two frequencies equals the infinite_plate_2D_finite_array record.

Figure (full width):
  (a) log10|η(x, ω)|/|η_I| around the array; dashed: ω_X, ω_Γ; white: array ends;
  (b) |q_n|/|η_I| against n at three frequencies in the stop band; dashed:
      e^{−Im Q₀ x} (zone-boundary Bloch mode), dotted: e^{−Im Q₁ x}, the slowest
      mode continuing the fluid evanescent root (Im Q₁ ≈ κ₁), `bloch_decay_1d`;
  (c, d) log10|φ|/|φ_I| over the full depth near ω_X and high in the stop band.

Outputs: data/sims/S6_numerical_results/field_figures/infinite_plate_2D_finite_array_field/fields.jld2, plots/S6_numerical_results/field_figures/infinite_plate_2D_finite_array_field/field.{pdf,png}
Run: julia --project -O1 scripts/S6_numerical_results/field_figures/infinite_plate_2D_finite_array_field.jl [--force]
=#

using DrWatson
using JLD2
using Printf
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026: InfinitePlate2DBareHost, InfinitePlate2DFiniteArray
using HydroElasticFEM_Colomes2026.InfinitePlate2DFiniteArray: InfinitePlate2DFiniteArrayParams
using HydroElasticFEM_Colomes2026.References: bloch_decay_1d, omega_X_1d, omega_gamma_1d, kappa1
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "infinite_plate_2D_finite_array_field"
const P = InfinitePlate2DFiniteArrayParams(N=20, ζ=0.0, T_ρ=0.0, elements_per_cell=4, order=3, sweep=:curve)
const PHI_OMEGAS = (9.70, 9.95)            # full-depth fluid panels (nearest computed ω)

findrecord(dir, prefix) = joinpath(dir, only(filter(f -> startswith(f, prefix), readdir(dir))))

function compute()
    lay = InfinitePlate2DFiniteArray.layout(P)
    r = InfinitePlate2DFiniteArray.resonator(P)
    sp = InfinitePlate2DFiniteArray.solver_params(P)
    ωs = collect(range(P.fine...; length=P.n_fine))
    xs = collect(grid(lay.xs[1] - 2lay.λ, lay.xs[end] + 2lay.λ, lay.he; per=4))
    xφ = collect(grid(lay.xs[1] - 1.5lay.λ, lay.xs[end] + 2.5lay.λ, lay.he; per=2))
    zφ = collect(grid(-P.H, 0.0, P.H / 20; per=6))
    iφ = [argmin(abs.(ωs .- w)) for w in PHI_OMEGAS]
    η = zeros(ComplexF64, length(xs), length(ωs))
    q = zeros(ComplexF64, P.N, length(ωs))
    ηI = zeros(ComplexF64, length(ωs))
    out = Dict{String,Any}("omega" => ωs, "xs" => xs, "x_res" => lay.xs, "lambda" => lay.λ, "a" => P.a,
                           "x_phi" => xφ, "z_phi" => zφ, "H" => P.H)
    for (i, ω) in enumerate(ωs)
        tot = InfinitePlate2DBareHost.solve(sp; ω=ω, lay=lay, resonators=fill(r, P.N), x_res=lay.xs)
        inc = InfinitePlate2DBareHost.solve(sp; ω=ω, lay=lay)
        η[:, i] = sample_x(tot.ηh, xs)
        q[:, i] = tot.q
        ηI[i] = only(sample_x(inc.ηh, [lay.xs[1]]))
        if i in iφ
            k = string(findfirst(==(i), iφ))
            out["phi_$k"] = sample_xz(tot.ϕh, xφ, zφ)
            out["phi_I_$k"] = only(sample_xz(inc.ϕh, [lay.xs[1]], [0.0]))
            out["omega_phi_$k"] = ω
        end
        @info @sprintf("ω = %.4f  (%d/%d)", ω, i, length(ωs))
    end
    # consistency with the infinite_plate_2D_finite_array record (curve sweep, same mesh)
    rec = wload(findrecord(test_datadir(REPO, "sims", "infinite_plate_2D_finite_array"),
                           "N=20_T_ρ=0.0_elements_per_cell=4_order=3_sweep=curve_ζ=0.0_"))
    δ = rec["dispersion_error"]
    for ω in (ωs[10], ωs[40])
        j = argmin(abs.(rec["omega"] .- ω))
        abs(rec["omega"][j] - ω) < 1e-12 || error("ω = $ω is not in the infinite_plate_2D_finite_array record")
        s = InfinitePlate2DFiniteArray.scattering(P, lay, r, ω, δ)
        err = abs(abs(s.T) - abs(rec["T_h"][j]))
        @info "check |T|" ω abs(s.T) err
        err < 1e-8 * max(1, abs(s.T)) + 1e-12 || error("|T| differs from the infinite_plate_2D_finite_array record by $err at ω = $ω")
    end
    out["eta"], out["q"], out["eta_I"] = η, q, ηI
    return out
end

# ─── Plot ───────────────────────────────────────────────────────────────────

function plot(d)
    h = InfinitePlate2DBareHost.host(P)
    r = InfinitePlate2DFiniteArray.resonator(P)
    ωX, ωΓ = omega_X_1d(h, r, P.a; ωmin=8.0), omega_gamma_1d(h, r, P.a)
    ωs, xs, xr, a = d["omega"], d["xs"], d["x_res"], d["a"]
    x1 = xr[1]
    L = log10.(abs.(d["eta"] ./ transpose(d["eta_I"])))
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 330), figure_padding=(2, 6, 2, 2))
        # (a) x–ω map
        ax = Axis(fig[1, 1]; xlabel=L"(x - x_1)/a", ylabel=L"\omega\ \mathrm{(rad/s)}", height=150)
        hm = heatmap!(ax, (xs .- x1) ./ a, ωs, L; colormap=CMAP_SEQ, colorrange=(-4, log10(2)), rasterize=3,
                      lowclip=:black)
        hlines!(ax, [ωX, ωΓ]; color=:white, linestyle=DASH, linewidth=0.8)
        vlines!(ax, [0.0, (xr[end] - x1) / a]; color=:white, linewidth=0.6)
        text!(ax, (xr[end] - x1) / a + 1, ωX; text=L"\omega_X", color=:white, fontsize=8, align=(:left, :bottom))
        text!(ax, (xr[end] - x1) / a + 1, ωΓ; text=L"\omega_\Gamma", color=:white, fontsize=8, align=(:left, :bottom))
        Colorbar(fig[1, 2], hm; label=L"\log_{10}|\eta|/|\eta_I|", width=5, ticks=-4:0)
        ax.title = "(a)"; ax.titlealign = :left; ax.titlesize = 8.5; ax.titlefont = :regular
        # (b) decay along the array
        axb = Axis(fig[1, 3]; xlabel=L"n", ylabel=L"|q_n|/|\eta_I|", yscale=log10, width=170, height=150)
        sel = [argmin(abs.(ωs .- w)) for w in (ωX + 0.05, (ωX + ωΓ) / 2, ωΓ - 0.04)]
        for (c, i) in zip((C1, C2, C3), sel)
            qn = abs.(d["q"][:, i] ./ d["eta_I"][i])
            scatterlines!(axb, 1:P.N, qn; color=c, markersize=4, linewidth=1,
                          label=@sprintf("ω = %.3f", ωs[i]))
            att = bloch_decay_1d(h, r, a, ωs[i]) ./ a
            zb = filter(<(0), att)
            ev = filter(>(0), att)
            n0 = 3
            isempty(zb) || lines!(axb, [n0, P.N], qn[n0] .* exp.(-abs(zb[1]) .* ([n0, P.N] .- n0) .* a);
                                  color=c, linestyle=DASH, linewidth=0.8)
            isempty(ev) || lines!(axb, [n0, P.N], qn[n0] .* exp.(-ev[1] .* ([n0, P.N] .- n0) .* a);
                                  color=c, linestyle=:dot, linewidth=0.8)
        end
        axislegend(axb; position=:lb, framevisible=false, labelsize=7, rowgap=0, patchsize=(10, 6))
        axb.title = "(b)"; axb.titlealign = :left; axb.titlesize = 8.5; axb.titlefont = :regular
        # (c, d) full-depth fluid magnitude
        g = fig[2, 1:3] = GridLayout()
        local hm2
        for k in 1:2
            φ = log10.(abs.(d["phi_$k"] ./ d["phi_I_$k"]))
            axc = Axis(g[1, k]; aspect=DataAspect(), xlabel=L"(x - x_1)/a", ylabel=k == 1 ? L"z\ \mathrm{(m)}" : "",
                       yticklabelsvisible=k == 1, title=@sprintf("(%s)  ω = %.3f rad/s", k == 1 ? "c" : "d",
                                                                  d["omega_phi_$k"]),
                       titlesize=8.5, titlealign=:left, titlefont=:regular)
            hm2 = heatmap!(axc, (d["x_phi"] .- x1) ./ a, d["z_phi"], φ; colormap=CMAP_SEQ, colorrange=(-4, 0.3),
                           rasterize=3, lowclip=:black)
            vlines!(axc, [0.0, (xr[end] - x1) / a]; color=:white, linewidth=0.6)
            scatter!(axc, (xr .- x1) ./ a, zeros(length(xr)); marker=:dtriangle, markersize=3.5, color=:white)
        end
        Colorbar(g[1, 3], hm2; label=L"\log_{10}|\phi|/|\phi_I|", width=5, ticks=-4:0)
        colgap!(g, 6)
        rowgap!(fig.layout, 6)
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
