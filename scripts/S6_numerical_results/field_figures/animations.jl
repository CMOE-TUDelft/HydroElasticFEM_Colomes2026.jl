#=
animations.jl — Supplementary animations of the field figures infinite_plate_2D_single_resonator_field, finite_plate_2D_asymmetric_absorption_field and infinite_plate_3D_single_resonator_field.

One wave period of the time-harmonic fields, Re(F e^{-iωt}), from the complex
grids stored by the figure scripts (data/sims/S6_numerical_results/field_figures/<name>_field/fields.jld2); no new solves.
Run the figure scripts first. Each animation shows three periods (48 frames per
period, 24 frames/s, i.e. 6 s) and loops seamlessly.

  A6-2  single resonator (Fig. infinite_plate_2D_single_resonator_field): (a) total reflection, (b) critical coupling,
        (c) transparency; plate η/η_I and total fluid potential φ/φ_I.
  A6-5  free plate in open water (Fig. finite_plate_2D_asymmetric_absorption_field): bare, x₁ = 0.55 m, x₁ = 4.45 m;
        fluid φ/φ_I, surface, resonator mass.
  A6-7  3D point resonator (Fig. infinite_plate_3D_single_resonator_field): top view of Re η_tot at ζ = 0 and at
        ζ_crit (shadow).

Outputs: plots/S6_numerical_results/field_figures/<test>_field/anim.mp4
Run: julia --project -O1 scripts/S6_numerical_results/field_figures/animations.jl [2 5 7]
=#

module M2
include(joinpath(@__DIR__, "infinite_plate_2D_single_resonator_field.jl"))
end
module M5
include(joinpath(@__DIR__, "finite_plate_2D_asymmetric_absorption_field.jl"))
end
module M7
include(joinpath(@__DIR__, "infinite_plate_3D_single_resonator_field.jl"))
end

using CairoMakie
using JLD2
using DrWatson: wload
using Printf
const S = M2                                    # shared style (field_style.jl, identical in all three)

const NPER, NFR, FPS = 3, 48, 24
const PX = 3.0                                  # px per pt (≈ 216 dpi)
phases() = range(0, 2π * NPER; length=NPER * NFR + 1)[1:end-1]

load(id) = wload(joinpath(S.REPO, "data", "sims", S.SECTION_DIR, id, "fields.jld2"))

snap(F, θ) = real.(F .* cis(-θ))

function finish(fig, θ, id)
    out = joinpath(S.REPO, "plots", S.SECTION_DIR, id)
    θ[] = 0.0
    save(joinpath(out, "anim_frame0.png"), fig; px_per_unit=PX)
    record(fig, joinpath(out, "anim.mp4"), phases(); framerate=FPS, px_per_unit=PX) do t
        θ[] = t
    end
    @info "saved" joinpath(out, "anim.mp4")
end

"Time label ωt/2π (mod 1)."
tlabel(θ) = lift(t -> @sprintf("ωt/2π = %.2f", mod(t / 2π, 1.0)), θ)

# ─── A6-2 ───────────────────────────────────────────────────────────────────
function anim2()
    d = load("infinite_plate_2D_single_resonator_field")
    xs, zs, xr, λ = d["xs"], d["zs"], d["x_r"], d["lambda"]
    ξ, ζ = (xs .- xr) ./ λ, zs ./ λ
    θ = Observable(0.0)
    lim = maximum(S.symlim(abs.(d[k]["phi"] ./ d[k]["phi_I0"])) for (k, _) in M2.ROWS)
    fig = with_theme(S.field_theme()) do
        fig = Figure(size=(S.WIDTH, 400), figure_padding=(2, 6, 2, 2))
        W = 430
        Hf = W * (ζ[end] - ζ[1]) / (ξ[end] - ξ[1])
        for (i, (k, title)) in enumerate(M2.ROWS)
            c = d[k]
            ηn = c["eta"] ./ c["eta_I"]
            φn = c["phi"] ./ c["phi_I0"]
            ax1 = Axis(fig[2i - 1, 1]; width=W, height=30, ylabel=L"\eta/\eta_I", yticks=[-2, 0, 2],
                       xticklabelsvisible=false, bottomspinevisible=false, xticksvisible=false,
                       title=title, titlesize=8.5, titlealign=:left, titlegap=2)
            band!(ax1, ξ, -abs.(ηn), abs.(ηn); color=(S.C1, 0.15))
            lines!(ax1, ξ, lift(t -> snap(ηn, t), θ); color=S.INK, linewidth=1.4)
            ylims!(ax1, -2.4, 2.4)
            ax2 = Axis(fig[2i, 1]; width=W, height=Hf, ylabel=L"z/\lambda_p", yticks=[-1, 0],
                       xlabel=i == 3 ? L"(x - x_r)/\lambda_p" : "", xticklabelsvisible=i == 3)
            heatmap!(ax2, ξ, ζ, lift(t -> snap(φn, t), θ); colormap=S.CMAP_DIV, colorrange=(-lim, lim))
            scatter!(ax2, [0.0], [0.0]; marker=:dtriangle, markersize=6, color=S.INK)
            linkxaxes!(ax1, ax2)
            xlims!(ax1, extrema(ξ)...)
            rowgap!(fig.layout, 2i - 1, 5)
        end
        Colorbar(fig[7, 1]; colormap=S.CMAP_DIV, limits=(-lim, lim), vertical=false, height=5,
                 width=Relative(0.4), label=L"\mathrm{Re}(\phi\,e^{-\mathrm{i}\omega t})/\phi_I", flipaxis=false)
        Label(fig[0, 1], tlabel(θ); halign=:right, fontsize=8, tellwidth=false)
        resize_to_layout!(fig)
        fig
    end
    finish(fig, θ, "infinite_plate_2D_single_resonator_field")
end

# ─── A6-5 ───────────────────────────────────────────────────────────────────
function anim5()
    d = load("finite_plate_2D_asymmetric_absorption_field")
    xs, zs, g, LP = d["xs"], d["zs"], d["g"], d["Lp"]
    φI(c) = -im * g * c["A"] / c["omega"]
    lim = maximum(S.symlim(abs.(d[k]["phi"] ./ φI(d[k]))) for k in ("a", "b", "c"))
    XL, ZL = (-M5.SHOW, LP + M5.SHOW), (-M5.ZSHOW, 0.35)
    W = 440.0
    Hs = W * (ZL[2] - ZL[1]) / (XL[2] - XL[1])
    A_S, A_Q = M5.S_SURF, 0.025                  # surface and mass exaggeration (m per unit A)
    titles = Dict("a" => L"\mathrm{(a)\ bare\ plate}",
                  "b" => L"\mathrm{(b)}\ x_1 = 0.55\ \mathrm{m},\ \zeta = \zeta_\mathrm{crit}",
                  "c" => L"\mathrm{(c)}\ x_1 = 4.45\ \mathrm{m},\ \zeta = \zeta_\mathrm{crit}")
    θ = Observable(0.0)
    fig = with_theme(S.field_theme()) do
        fig = Figure(size=(S.WIDTH, 300), figure_padding=(2, 6, 2, 2))
        for (i, k) in enumerate(("a", "b", "c"))
            c = d[k]
            A = c["A"]
            s = c["surf"] ./ A
            op = c["onplate"]
            left, right = xs .< 0, xs .> LP
            ax = Axis(fig[i, 1]; width=W, height=Hs, ylabel=L"z\ \mathrm{(m)}", yticks=[-0.5, 0],
                      xlabel=i == 3 ? L"x\ \mathrm{(m)}" : "", xticklabelsvisible=i == 3,
                      title=titles[k], titlesize=8.5, titlealign=:left, titlegap=1)
            heatmap!(ax, xs, zs, lift(t -> snap(c["phi"] ./ φI(c), t), θ); colormap=S.CMAP_DIV,
                     colorrange=(-lim, lim))
            for sg in (1, -1)
                lines!(ax, xs[left], sg .* A_S .* abs.(s[left]); color=S.MUTED, linewidth=0.6, linestyle=:dot)
            end
            for (m, lw) in ((left, 0.8), (right, 0.8), (op, 2.2))
                lines!(ax, xs[m], lift(t -> A_S .* snap(s[m], t), θ); color=S.INK, linewidth=lw)
            end
            if haskey(c, "q")
                x1, q, η1 = c["x1"], c["q"] / A, c["eta1"] / A
                h = 0.15
                base = lift(t -> A_S * real(η1 * cis(-t)), θ)
                top = lift(t -> h + A_Q * real(q * cis(-t)), θ)
                spring = lift((b, tp) -> begin
                                  z = collect(range(b, tp; length=11))
                                  Point2f.([j == 1 || j == 11 ? x1 : x1 + 0.03 * (isodd(j) ? 1 : -1) for j in 1:11], z)
                              end, base, top)
                lines!(ax, spring; color=S.INK, linewidth=0.6)
                lines!(ax, [x1 - 0.06, x1 + 0.06], [h, h]; color=S.MUTED, linewidth=0.5)
                scatter!(ax, lift(tp -> [Point2f(x1, tp)], top); marker=:rect, markersize=6,
                         color=S.C4, strokecolor=S.INK, strokewidth=0.5)
                qs = @sprintf("%.1f", abs(q))
                text!(ax, x1 + 0.1, 0.27; text=L"|q|/A = %$(qs)", fontsize=7, align=(:left, :center))
            end
            xlims!(ax, XL...)
            ylims!(ax, ZL...)
            axb = Axis(fig[i, 2]; width=62, height=14, valign=:center)
            S.energy_bar!(axb, c["R2"], c["T2"], c["absorbed"])
        end
        Colorbar(fig[4, 1]; colormap=S.CMAP_DIV, limits=(-lim, lim), vertical=false, height=5,
                 width=Relative(0.35), label=L"\mathrm{Re}(\phi\,e^{-\mathrm{i}\omega t})/\phi_I", flipaxis=false)
        Legend(fig[4, 2], S.energy_legend_elements()...; orientation=:vertical, framevisible=false,
               labelsize=7.5, patchsize=(7, 7), rowgap=0, padding=0)
        Label(fig[0, 1:2], tlabel(θ); halign=:right, fontsize=8, tellwidth=false)
        rowgap!(fig.layout, 3)
        colgap!(fig.layout, 6)
        resize_to_layout!(fig)
        fig
    end
    finish(fig, θ, "finite_plate_2D_asymmetric_absorption_field")
end

# ─── A6-7 ───────────────────────────────────────────────────────────────────
function anim7()
    d = load("infinite_plate_3D_single_resonator_field")
    λ = d["lambda"]
    f0, fc = M7.fields(d, 0.0), M7.fields(d, d["zeta_crit"])
    ξ = f0.x ./ λ
    θ = Observable(0.0)
    fig = with_theme(S.field_theme()) do
        fig = Figure(size=(S.WIDTH, 260), figure_padding=(2, 6, 2, 2))
        for (j, (f, t)) in enumerate(((f0, L"\mathrm{(a)}\ \ \mathrm{Re}(\eta_\mathrm{tot}\,e^{-\mathrm{i}\omega t}),\ \zeta = 0"),
                                     (fc, L"\mathrm{(b)}\ \ \mathrm{Re}(\eta_\mathrm{tot}\,e^{-\mathrm{i}\omega t}),\ \zeta = \zeta_\mathrm{crit}")))
            ax = Axis(fig[1, j]; aspect=DataAspect(), width=200, height=200, title=t, titlesize=8.5,
                      titlealign=:left, xlabel=L"x/\lambda_p", ylabel=j == 1 ? L"y/\lambda_p" : "",
                      yticklabelsvisible=j == 1, xticks=-4:2:4, yticks=-4:2:4)
            heatmap!(ax, ξ, ξ, lift(th -> snap(f.ηtot, th), θ); colormap=S.CMAP_DIV, colorrange=(-1.6, 1.6))
            scatter!(ax, [0.0], [0.0]; marker=:circle, markersize=3.5, color=S.INK)
            arrows2d!(ax, [-4.2], [3.6], [1.4], [0.0]; color=S.INK, shaftwidth=0.8, tipwidth=5, tiplength=5)
        end
        Colorbar(fig[1, 3]; colormap=S.CMAP_DIV, limits=(-1.6, 1.6), width=5, height=150,
                 label=L"\mathrm{Re}(\eta\,e^{-\mathrm{i}\omega t})/A")
        Label(fig[0, 1:3], tlabel(θ); halign=:right, fontsize=8, tellwidth=false)
        colgap!(fig.layout, 8)
        resize_to_layout!(fig)
        fig
    end
    finish(fig, θ, "infinite_plate_3D_single_resonator_field")
end

function main(args=ARGS)
    which = isempty(args) ? ["2", "5", "7"] : args
    "2" in which && anim2()
    "5" in which && anim5()
    "7" in which && anim7()
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
