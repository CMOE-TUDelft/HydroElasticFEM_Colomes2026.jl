#=
infinite_plate_2D_single_resonator_field — Field figure of §6.2 (single resonator on the infinite plate).

Three operating points of the infinite_plate_2D_single_resonator resonator (T_ρ = 0, m_ρ,r = 0.01, ω_r = 10,
p = 3, 10 elements per λ_p, resonator on a node):
  (a) c = 0 at the FE resonance ω̃_r          total reflection, T = 0
  (b) c = c_crit at its FE resonance          critical coupling, 𝒜 = ½
  (c) c = 0 at ω̃_r(1 + 5/Q_rad)               nearly transparent
For each: one FE solve with the resonator and one of the bare plate (same mesh,
source and frequency), giving the incident field (bare) and the scattered field
(total − bare). ω̃_r, c_crit, Q_rad and δ are read from the infinite_plate_2D_single_resonator records, and R,
T, 𝒜 re-extracted with `InfinitePlate2DSingleResonator.scattering` must match the records (check).

Figure (full width): per row, (top) |η|/|η_I| and Re(η/η_I) along the plate,
(bottom) scattered potential Re(φ_s/φ_I0) in the fluid, true aspect, where
η_I = η_inc(x_r) and φ_I0 = φ_inc(x_r, 0) (the snapshot is the phase at which
the incident crest is at the resonator); right: energy bar.

Outputs:
  data/sims/S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field/fields.jld2   sampled fields (complex), not FE vectors
  plots/S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field/field.{pdf,png}

Run:
  julia --project -O1 scripts/S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field.jl [--force]
=#

using DrWatson
using JLD2
using Printf
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026.InfinitePlate2DSingleResonator: InfinitePlate2DSingleResonatorParams, VARIABLE, fixed_hash
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "infinite_plate_2D_single_resonator_field"
const L13_REC = test_datadir(REPO, "sims", "infinite_plate_2D_single_resonator")
record_name(p::InfinitePlate2DSingleResonatorParams) = savename(p; accesses=VARIABLE, sigdigits=4) * "_fixed=" * fixed_hash(p) * ".jld2"

# ─── Compute ────────────────────────────────────────────────────────────────

function compute()
    p0 = InfinitePlate2DSingleResonatorParams(T_ρ=0.0, c_factor=0.0, elements_per_wavelength=10, order=3, snap=:node)
    p1 = InfinitePlate2DSingleResonatorParams(p0; c_factor=1.0)
    d0 = wload(joinpath(L13_REC, record_name(p0)))
    d1 = wload(joinpath(L13_REC, record_name(p1)))
    lay = InfinitePlate2DSingleResonator.layout(p0)
    δ = d0["dispersion_error"]
    Q = d0["Q_rad"]
    cases = [(key="a", p=p0, ω=d0["omega_peak_h"], rec=d0),
             (key="b", p=p1, ω=d1["omega_peak_h"], rec=d1),
             (key="c", p=p0, ω=d0["omega_peak_h"] * (1 + 5 / Q), rec=nothing)]

    xs = grid(lay.x_r - 3lay.λ, lay.x_r + 3lay.λ, lay.he; per=5)
    zs = grid(-lay.λ, 0.0, lay.he / 2; per=4)
    out = Dict{String,Any}("xs" => collect(xs), "zs" => collect(zs), "x_r" => lay.x_r, "lambda" => lay.λ,
                           "Q_rad" => Q, "omega_r" => p0.ω_r)
    for c in cases
        r = InfinitePlate2DSingleResonator.resonator(c.p).r
        s = InfinitePlate2DSingleResonator.scattering(c.p, lay, r, c.ω, δ)                      # R, T, 𝒜 (as the records)
        if c.rec !== nothing                                          # consistency with infinite_plate_2D_single_resonator
            err = max(abs(s.R - c.rec["R_peak_h"]), abs(s.A - c.rec["A_peak_h"]))
            err < 1e-8 || error("case $(c.key): R/𝒜 differ from the infinite_plate_2D_single_resonator record by $err")
        end
        tot = HydroElasticFEM_Colomes2026.InfinitePlate2DBareHost.solve(c.p; ω=c.ω, lay=lay, resonators=[r], x_res=[lay.x_r])
        inc = HydroElasticFEM_Colomes2026.InfinitePlate2DBareHost.solve(c.p; ω=c.ω, lay=lay)
        @info "case $(c.key)" c.ω s.R s.T s.A
        out[c.key] = Dict("omega" => c.ω, "R" => s.R, "T" => s.T, "A" => s.A, "q" => only(tot.q),
                          "eta" => sample_x(tot.ηh, xs), "eta_inc" => sample_x(inc.ηh, xs),
                          "eta_I" => only(sample_x(inc.ηh, [lay.x_r])),
                          "phi_I0" => only(sample_xz(inc.ϕh, [lay.x_r], [0.0])),
                          "phi" => sample_xz(tot.ϕh, xs, zs), "phi_inc" => sample_xz(inc.ϕh, xs, zs))
    end
    return out
end

# ─── Plot ───────────────────────────────────────────────────────────────────

const ROWS = [("a", L"\mathrm{(a)}\ \ c_r = 0,\ \omega = \tilde\omega_r"),
              ("b", L"\mathrm{(b)}\ \ c_r = c_\mathrm{crit},\ \omega = \tilde\omega_r"),
              ("c", L"\mathrm{(c)}\ \ c_r = 0,\ \omega = \tilde\omega_r(1 + 5/Q_\mathrm{rad})")]

function plot(d)
    xs, zs, xr, λ = d["xs"], d["zs"], d["x_r"], d["lambda"]
    ξ = (xs .- xr) ./ λ                                   # distance from the resonator / λ_p
    ζ = zs ./ λ
    φs = Dict(k => real.((d[k]["phi"] .- d[k]["phi_inc"]) ./ d[k]["phi_I0"]) for (k, _) in ROWS)
    lim = maximum(symlim(φs[k]) for (k, _) in ROWS)
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 420), figure_padding=(2, 4, 2, 2))
        W = 405                                            # width of the field column (pt)
        Hf = W * (ζ[end] - ζ[1]) / (ξ[end] - ξ[1])         # true aspect of the fluid panels
        for (i, (k, title)) in enumerate(ROWS)
            c = d[k]
            ηn = c["eta"] ./ c["eta_I"]
            ax1 = Axis(fig[2i - 1, 1]; width=W, height=30, ylabel=L"\eta/\eta_I", yticks=[0, 2],
                       xticklabelsvisible=false, bottomspinevisible=false, xticksvisible=false,
                       title=title, titlesize=8.5, titlealign=:left, titlegap=2)
            hlines!(ax1, [0.0]; color=GRID, linewidth=0.6)
            band!(ax1, ξ, -abs.(ηn), abs.(ηn); color=(C1, 0.15))
            lines!(ax1, ξ, real.(ηn); color=MUTED, linewidth=0.7)
            lines!(ax1, ξ, abs.(ηn); color=C1, linewidth=1.3)
            qv = @sprintf("%.1f", abs(c["q"] / c["eta_I"]))
            text!(ax1, 0.08, 2.3; text=L"|q|/|\eta_I| = %$(qv)", fontsize=7, color=INK, align=(:left, :top))
            ylims!(ax1, -2.4, 2.4)
            ax2 = Axis(fig[2i, 1]; width=W, height=Hf, ylabel=L"z/\lambda_p",
                       xlabel=i == 3 ? L"(x - x_r)/\lambda_p" : "", xticklabelsvisible=i == 3,
                       yticks=[-1, 0])
            fluid_panel!(ax2, ξ, ζ, φs[k]; lim=lim)
            vlines!(ax2, [0.0]; color=(INK, 0.6), linewidth=0.5, linestyle=:dot)
            scatter!(ax2, [0.0], [0.0]; marker=:dtriangle, markersize=6, color=INK)
            linkxaxes!(ax1, ax2)
            xlims!(ax1, extrema(ξ)...)
            rowgap!(fig.layout, 2i - 1, 1)
            axb = Axis(fig[2i - 1:2i, 2]; width=62, height=14, valign=:center)
            energy_bar!(axb, abs2(c["R"]), abs2(c["T"]), c["A"])
        end
        Colorbar(fig[7, 1]; colormap=CMAP_DIV, limits=(-lim, lim), vertical=false, height=5, width=Relative(0.4),
                 label=L"\mathrm{Re}(\phi - \phi_\mathrm{inc})/\phi_I", flipaxis=false)
        Legend(fig[7, 2], energy_legend_elements()...; orientation=:vertical, rowgap=0, framevisible=false,
               labelsize=7.5, patchsize=(7, 7), colgap=4, padding=0)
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
