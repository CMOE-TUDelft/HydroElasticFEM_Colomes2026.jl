#=
verification_figures.jl — Convergence figures of the verification section (§6.1 of
Paper C), one three-panel figure per configuration:

  fig:convergence            (§6.1.1, configuration A)  fig_resonator_convergence
      (a) renormalised resonance ω̃_r, (b) half-power bandwidth of a single resonator
      (test V1, T_ρ = 0): colour = attachment and damping, marker = order p;
      (c) transmission of an array of N = 10 resonators (test V3), p = 3, maximum
      over the damping ratios.
  fig:lattice_convergence    (§6.1.2, configuration L)  fig_lattice_convergence
      (a) band edges, max of the relative errors of ω_Γ and ω_X, (b) gap ω_Γ − ω_X
      (test V4), against elements per plate wavelength, a = 1 m: colour = T_ρ,
      marker = p; (c) relative error of the gap on the finest mesh against the
      spacing a at fixed loading (test V5).
  fig:freeplate_convergence  (§6.1.3, configuration B)  fig_freeplate_convergence
      (a) change of G_B between successive meshes as an equivalent frequency shift
      δω/ω against the mesh parameter n (finer mesh), colour and marker = frequency;
      (b) change of G_B when the open water is truncated at 4 or 8 instead of 6 decay
      lengths (test V7); (c) deviation of the absorbed fraction at critical coupling
      from the bound against the attachment position, n = 8 (open) and 16 (filled);
      dashed: ζ_crit² (test V9).
  fig:3D_convergence         (§6.1.4, 3D)               fig_3D_convergence
      (a) change of the driving-point compliance G_h(x_r, x_r) between successive
      grading levels, relative to the finest level, against h_min/λ_p of the finer
      level, colour and marker = C_ρ/g; (b) relative difference of |G_h| with the
      attachment on a cell edge or in a cell interior from the attachment on a node,
      C_ρ = 0.05 g (test V10, p = 2); (c) errors of test V11 (p = 3) against the
      frequency; dotted: renormalised resonance.

Dashed grey lines: reference slopes 2(p − 1). Grey bands: error floors (extraction
and round-off). Colours: categorical slots of the validated dataviz palette.

Sources (processed data only, no FE runs):
  data/exp_pro/L1-3/errors.csv, data/exp_pro/L1-4/errors.csv
  data/exp_pro/L1-5/errors.csv, data/exp_pro/L1-6/errors.csv
  data/exp_pro/L2-1/convergence.csv, data/exp_pro/L2-4/errors.csv
  data/exp_pro/L3-2/points.csv, data/exp_pro/L3-3/frequencies.csv, data/exp_pro/L3-3/zeta_sweep.csv

Outputs (width = \linewidth in a two-column figure*):
  plots/S6_1/fig_resonator_convergence.{pdf,png}
  plots/S6_1/fig_lattice_convergence.{pdf,png}
  plots/S6_1/fig_freeplate_convergence.{pdf,png}
  plots/S6_1/fig_3D_convergence.{pdf,png}

Run:
  julia --project -O1 scripts/S6_numerical_results/S6_1_verification/verification_figures.jl
=#

using CairoMakie
using CSV
using DataFrames

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const EXP = joinpath(REPO, "data", "exp_pro")
const OUT = joinpath(REPO, "plots", "S6_1")

# Figure size in pt (7.0 in wide); saved with 1 unit = 1 pt, PNG at 300 dpi.
const WIDTH = 7.0 * 72

# categorical slots 1-5 of the dataviz reference palette (validated, light surface);
# slots 3-5 are below 3:1 contrast, so series using them also carry their own marker
const C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
const INK, MUTED, GRID, FLOORBAND = "#2b2b2b", "#6b6b6b", "#e6e6e3", "#f1f1ef"
const DASH = Linestyle([0.0, 4.0, 7.0])
const MARKER = Dict(2 => :circle, 3 => :rect)

# λ_p(ω_r)/a of the reference line array (L1-5 header): T_ρ = 0 and 9.8
const EPC_TO_EPW = Dict(0.0 => 2.29, 9.8 => 3.26)

# ─── Helpers ──────────────────────────────────────────────────────────────────

readcsv(id, file) = CSV.read(joinpath(EXP, id, file), DataFrame)

"Decade ticks 10^k between `lo` and `hi`, every `step` decades (as matplotlib chose them);
minor ticks on the remaining decades, or at 2-9 × 10^k when every decade is labelled."
function logticks(lo, hi; step=1, first_=nothing)
    ks = ceil(Int, log10(lo)):floor(Int, log10(hi))
    k0 = something(first_, first(ks))
    major = [k for k in ks if mod(k - k0, step) == 0]
    minor = step == 1 ? [m * 10.0^k for k in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in 2:9] :
                        [10.0^k for k in ks if !(k in major)]
    return (10.0 .^ major, [L"10^{%$k}" for k in major]), filter(v -> lo <= v <= hi, minor)
end

"Log-log (or lin-log) axis in the common style; y range `ylims`, labelled every `ystep` decades."
function conv_axis(pos; xlabel, ylabel, ylims, ystep=1, yfirst=nothing, xlog=true, xticks=Makie.automatic, kw...)
    yt, ym = logticks(ylims...; step=ystep, first_=yfirst)
    ax = Axis(pos; xscale=xlog ? log10 : identity, yscale=log10, xlabel, ylabel, xticks, yticks=yt, yminorticks=ym,
                xgridcolor=GRID, ygridcolor=GRID, xgridwidth=0.6, ygridwidth=0.6,
                topspinevisible=false, rightspinevisible=false,
                leftspinecolor=MUTED, bottomspinecolor=MUTED, xtickcolor=MUTED, ytickcolor=MUTED,
                xticklabelcolor=INK, yticklabelcolor=INK, xticklabelsize=8, yticklabelsize=8,
                xlabelsize=8.5, ylabelsize=8.5, xlabelcolor=INK, ylabelcolor=INK,
                yminorticksvisible=true, yminortickcolor=MUTED, yminorticksize=2.5, xticksize=3.5, yticksize=3.5,
                xminorticksvisible=false, kw...)
    ylims!(ax, ylims...)
    return ax
end

"Grey band of errors below `hi`, drawn behind everything."
function floorband!(ax, lo, hi)
    b = hspan!(ax, lo, hi; color=FLOORBAND)
    translate!(b, 0, 0, -100)
    return b
end

"Dashed reference line of slope −order (error ∝ x^(−order)) from (x0, y0) to x1, labelled at its end."
function slope!(ax, x0, y0, order, x1; sign=-1, labelshift=1.06)
    y1 = y0 * (x1 / x0)^(sign * order)
    lines!(ax, [x0, x1], [y0, y1]; color=MUTED, linewidth=1.0, linestyle=DASH)
    text!(ax, x1 * labelshift, y1; text=string(order), fontsize=8, color=MUTED, align=(:left, :center))
end

tag!(ax, s) = text!(ax, 0.02, 0.98; text=s, space=:relative, fontsize=9, color=INK, align=(:left, :top))

"Line with markers; `filled=false` draws white-filled markers."
function series!(ax, x, y; color, marker, filled=true, linewidth=2, markersize=6.5, strokewidth=1.4, kw...)
    linewidth > 0 && lines!(ax, x, y; color, linewidth, kw...)
    scatter!(ax, x, y; marker, markersize, color=filled ? color : :white, strokecolor=color, strokewidth, kw...)
end

marker_elem(marker, color; filled=true, markersize=6.5) =
    MarkerElement(; marker, markersize, color=filled ? color : :white, strokecolor=color, strokewidth=1.4)

function save_figure(fig, name)
    mkpath(OUT)
    save(joinpath(OUT, name * ".pdf"), fig; pt_per_unit=1)
    save(joinpath(OUT, name * ".png"), fig; px_per_unit=300 / 72)
    println("wrote ", joinpath(OUT, name), ".{pdf,png}")
end

# Computer Modern throughout, so that text and the LaTeX labels match (and the manuscript).
newfigure(h) = Figure(size=(WIDTH, h), fontsize=8, figure_padding=(4, 6, 2, 4),
                      fonts=(regular=Makie.texfont(), bold=Makie.texfont(:bold), italic=Makie.texfont(:italic)))

# ─── §6.1.1 Configuration A: resonator ───────────────────────────────────────

const CASES_A = [  # (c/c_crit, snap, label, colour)
    (0.0, "node", L"\text{node, }c=0", C1),
    (1.0, "node", L"\text{node, }c=c_{\mathrm{crit}}", C2),
    (0.0, "midelement", L"\text{element midpoint, }c=0", C3),
]

function ladder_A(df, col; T, c, snap, p)
    sel = df[(df.T_ρ .== T) .& (df.c_factor .== c) .& (df.snap .== snap) .& (df.order .== p), :]
    pts = sort(unique(collect(zip(Float64.(sel.elements_per_wavelength), Float64.(sel[!, col])))))
    return first.(pts), last.(pts)
end

function fig_resonator_convergence()
    r13 = filter(r -> r.n_omega == 0, readcsv("L1-3", "errors.csv"))
    r14 = filter(r -> r.sweep == "check", readcsv("L1-4", "errors.csv"))
    floor_ = 1e-6
    epw_ticks = ([10, 20, 40, 80], ["10", "20", "40", "80"])
    xlab = L"\text{elements per }\lambda_p(\omega_r)"

    fig = newfigure(2.55 * 72)
    for (j, col, ylab, t, ylo, ystep) in ((1, :err_omega, L"\text{error of }\tilde{\omega}_r", "(a)", 1e-11, 2),
                                          (2, :err_width, "error of the bandwidth", "(b)", 3e-10, 1))
        ax = conv_axis(fig[1, j]; xlabel=xlab, ylabel=ylab, xticks=epw_ticks, ylims=(ylo, 3e-2), ystep)
        floorband!(ax, 1e-13, floor_)
        for (c, snap, _, colour) in CASES_A, p in (2, 3)
            x, y = ladder_A(r13, col; T=0.0, c, snap, p)
            series!(ax, x, y; color=colour, marker=MARKER[p], filled=p == 3)
        end
        x2, y2 = ladder_A(r13, col; T=0.0, c=0.0, snap="node", p=2)
        slope!(ax, x2[1], y2[1] * 2.2, 2, x2[end])
        x3, y3 = ladder_A(r13, col; T=0.0, c=0.0, snap="midelement", p=3)
        slope!(ax, x3[1], y3[1] * 2.2, 4, x3[end])
        tag!(ax, t)
        j == 1 && text!(ax, 10.5, 2e-7; text="floor", fontsize=8, color=MUTED, align=(:left, :center))
    end

    ax = conv_axis(fig[1, 3]; xlabel=xlab, ylabel=L"\text{error of }\mathcal{T}\text{ (absolute)}", xticks=epw_ticks,
                   ylims=(1e-8, 3e-3))
    floorband!(ax, 1e-13, floor_)
    for (T, mk) in ((0.0, :rect), (9.8, :diamond))
        sel = r14[r14.T_ρ .== T, :]
        epc = sort(unique(Float64.(sel.elements_per_cell)))
        err = [maximum(sel.err_T[sel.elements_per_cell .== n]) for n in epc]
        series!(ax, epc .* EPC_TO_EPW[T], err; color=INK, marker=mk, label=T == 0 ? L"T_\rho=0" : L"T_\rho=9.8")
    end
    slope!(ax, 4 * EPC_TO_EPW[0.0], 5e-5 * 2.2, 4, 16 * EPC_TO_EPW[0.0])
    tag!(ax, "(c)")
    axislegend(ax; position=:lb, framevisible=false, labelsize=7.5, rowgap=0, patchsize=(18, 8), merge=true)

    elems = Any[[LineElement(color=colour, linewidth=2)] for (_, _, _, colour) in CASES_A]
    labels = Any[lab for (_, _, lab, _) in CASES_A]
    push!(elems, marker_elem(:circle, INK; filled=false), marker_elem(:rect, INK))
    push!(labels, L"p=2", L"p=3")
    Legend(fig[2, 1:3], elems, labels; orientation=:horizontal, framevisible=false, labelsize=7.5,
           colgap=14, patchsize=(22, 8), padding=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
    save_figure(fig, "fig_resonator_convergence")
    return fig
end

# ─── §6.1.2 Configuration L: periodic supercell ──────────────────────────────

const COLOUR_L = Dict(0.0 => C1, 9.8 => C2)

err_edges(df) = max.(df.err_X, df.err_gamma)
err_gap(df) = df.err_gap

function ladder_L(df, f, T, p)
    sel = df[(df.T_ρ .== T) .& (df.order .== p), :]
    pts = sort(collect(zip(Float64.(sel.elements_per_cell), f(sel))))
    return first.(pts) .* EPC_TO_EPW[T], last.(pts)
end

function fig_lattice_convergence()
    r15 = readcsv("L1-5", "errors.csv")
    r16 = readcsv("L1-6", "errors.csv")
    floor_ = Dict(:edges => 3e-10, :gap => 1e-8)
    epw_ticks = ([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"])

    fig = newfigure(2.55 * 72)
    for (j, f, key, ylab, t) in ((1, err_edges, :edges, L"\text{error of }\omega_\Gamma\text{, }\omega_X", "(a)"),
                                 (2, err_gap, :gap, L"\text{error of }\omega_\Gamma-\omega_X", "(b)"))
        ax = conv_axis(fig[1, j]; xlabel=L"\text{elements per }\lambda_p(\omega_r)", ylabel=ylab, xticks=epw_ticks,
                       ylims=(key == :edges ? 1e-13 : 1e-11, 1e-1), ystep=2)
        floorband!(ax, 1e-14, floor_[key])
        for T in (0.0, 9.8), p in (2, 3)
            x, y = ladder_L(r15, f, T, p)
            series!(ax, x, y; color=COLOUR_L[T], marker=MARKER[p], filled=p == 3)
        end
        x2, y2 = ladder_L(r15, f, 0.0, 2)
        slope!(ax, x2[1], y2[1] * 2.2, 2, x2[end])
        x3, y3 = ladder_L(r15, f, 0.0, 3)
        slope!(ax, x3[1], y3[1] * 2.2, 4, x3[3])
        tag!(ax, t)
        j == 1 && text!(ax, 160, floor_[:edges] / 3; text="floor", fontsize=8, color=MUTED, align=(:right, :top))
    end

    ax = conv_axis(fig[1, 3]; xlabel=L"\text{spacing }a\text{ (m)}", ylabel=L"\text{error of }\omega_\Gamma-\omega_X",
                   xticks=([0.25, 0.5, 1.0], ["0.25", "0.5", "1"]), ylims=(3e-12, 1e-1), ystep=2, yfirst=-10)
    for T in (0.0, 9.8), p in (2, 3)
        sel = r16[(r16.T_ρ .== T) .& (r16.order .== p), :]
        sel = sel[sel.elements_per_cell .== maximum(sel.elements_per_cell), :]
        pts = sort(collect(zip(Float64.(sel.a), err_gap(sel))))
        series!(ax, first.(pts), last.(pts); color=COLOUR_L[T], marker=MARKER[p], filled=p == 3)
    end
    tag!(ax, "(c)")

    elems = Any[[LineElement(color=COLOUR_L[T], linewidth=2)] for T in (0.0, 9.8)]
    push!(elems, marker_elem(:circle, INK; filled=false), marker_elem(:rect, INK))
    labels = Any[L"T_\rho=0", L"T_\rho=9.8", L"p=2", L"p=3"]
    Legend(fig[2, 1:3], elems, labels; orientation=:horizontal, framevisible=false, labelsize=7.5,
           colgap=14, patchsize=(22, 8), padding=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
    save_figure(fig, "fig_lattice_convergence")
    return fig
end

# ─── §6.1.3 Configuration B: free plate ──────────────────────────────────────

const FREQ_B = [(2.0, C1, :circle), (5.0, C2, :rect), (9.8, C3, :utriangle), (10.0, C4, :diamond), (10.2, C5, :dtriangle)]
const PLATE_B = [(5.0, :circle, INK), (20.0, :diamond, MUTED)]

function fig_freeplate_convergence()
    conv = readcsv("L2-1", "convergence.csv")
    row(w) = conv[findfirst(==(w), conv.ω), :]
    r24 = readcsv("L2-4", "errors.csv")

    fig = newfigure(2.55 * 72)

    ax = conv_axis(fig[1, 1]; xlabel=L"\text{mesh parameter }n", ylabel=L"\text{mesh change }\delta\omega/\omega",
                   xticks=([8, 16, 32], ["8", "16", "32"]), ylims=(3e-7, 3e-3))
    for (w, c, m) in FREQ_B
        r = row(w)
        pts = [(n, Float64(r[k])) for (n, k) in ((8, :shift_4_8), (16, :shift_8_16), (32, :shift_16_32))]
        pts = filter(p -> !isnan(p[2]), pts)
        series!(ax, first.(pts), last.(pts); color=c, marker=m)
    end
    slope!(ax, 8, row(2.0).shift_4_8 * 2.2, 2, 32)
    slope!(ax, 16, row(5.0).shift_8_16 * 0.4, 4, 32)
    xlims!(ax, 6.5, 42)
    tag!(ax, "(a)")

    ax = conv_axis(fig[1, 2]; xlog=false, xlabel=L"\text{open water }\ell_{\mathrm{out}}\text{ (decay lengths)}",
                   ylabel=L"\text{truncation change }\delta\omega/\omega", xticks=([4, 6, 8], ["4", "6\n(used)", "8"]), ylims=(3e-10, 3e-6))
    for (w, c, m) in FREQ_B
        r = row(w)
        series!(ax, [4.0, 8.0], [r.shift_trunc_4_6, r.shift_trunc_8_6]; color=c, marker=m)
    end
    xlims!(ax, 3.5, 8.5)
    tag!(ax, "(b)")

    ax = conv_axis(fig[1, 3]; xlog=false, xlabel=L"\text{attachment }x_1/L_p", ylabel="deviation from the bound",
                   ylims=(1e-9, 1e-3), xticks=(0:0.25:1, ["0.00", "0.25", "0.50", "0.75", "1.00"]))
    for (L, m, c) in PLATE_B
        for n in (8, 16)
            sel = r24[(r24.Lp .== L) .& (r24.elements_per_wavelength .== n), :]
            pts = sort(collect(zip(sel.x1_rel, abs.(sel.absorbed_crit ./ sel.bound .- 1))))
            series!(ax, first.(pts), last.(pts); color=c, marker=m, filled=n == 16, linewidth=0, markersize=7, strokewidth=1.3)
        end
        sel = r24[(r24.Lp .== L) .& (r24.elements_per_wavelength .== 8), :]
        ref = sort(collect(zip(sel.x1_rel, sel.zeta_crit .^ 2)))
        lines!(ax, first.(ref), last.(ref); color=c, linewidth=1.0, linestyle=DASH)
    end
    xlims!(ax, -0.03, 1.03)
    tag!(ax, "(c)")
    # filled row by row: L_p = 5, n = 8, ζ² / L_p = 20, n = 16 (the columns of the original)
    elems = Any[marker_elem(:circle, INK), marker_elem(:circle, INK; filled=false),
                LineElement(color=INK, linewidth=1.0, linestyle=DASH), marker_elem(:diamond, MUTED), marker_elem(:circle, INK)]
    labels = Any[L"L_p=5\text{ m}", L"n=8", L"\zeta_{\mathrm{crit}}^2", L"L_p=20\text{ m}", L"n=16"]
    axislegend(ax, elems, labels; position=:cb, nbanks=3, framevisible=false, labelsize=6.5,
               colgap=5, rowgap=0, patchsize=(12, 7), patchlabelgap=3)

    elems = [[LineElement(color=c, linewidth=2), marker_elem(m, c)] for (_, c, m) in FREQ_B]
    labels = [L"\omega=2", L"\omega=5", L"\omega=9.8", L"\omega=10", L"\omega=10.2"]
    Legend(fig[2, 1:3], elems, labels; orientation=:horizontal, framevisible=false, labelsize=7.5,
           colgap=14, patchsize=(22, 8), padding=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
    save_figure(fig, "fig_freeplate_convergence")
    return fig
end

# ─── §6.1.4 Three-dimensional tests ──────────────────────────────────────────

const OMEGA_TILDE = 9.9506
const STIFF_3D = [(0.05, C1, :circle, L"C_\rho=0.05g"), (0.005, C2, :rect, L"C_\rho=0.005g"),
                  (0.0005, C3, :utriangle, L"C_\rho=0.0005g")]

hticks(ns) = (1 ./ ns, ["1/$n" for n in ns])

"Grading levels of stiffness C/g, coarsest first."
levels(pts, c) = sort(pts[pts.C_over_g .== c, :], :hmin; rev=true)

function fig_3D_convergence()
    pts = readcsv("L3-2", "points.csv")
    freq = readcsv("L3-3", "frequencies.csv")
    zs = readcsv("L3-3", "zeta_sweep.csv")
    opt = Dict(k.ω => maximum(abs.(g.optical_residual)) for (k, g) in pairs(groupby(zs, :ω)))

    fig = newfigure(2.6 * 72)

    ax = conv_axis(fig[1, 1]; xlabel=L"h_{\min}/\lambda_p\text{ (finer level)}",
                   ylabel=L"\text{change of }G_h(\mathbf{x}_r,\mathbf{x}_r)", xticks=hticks([32, 64, 128]), xreversed=true,
                   ylims=(3e-4, 3e-2))
    for (c, col, m, lab) in STIFF_3D
        L = levels(pts, c)
        g = complex.(L.re_G, L.im_G)
        x = L.hmin[2:end] ./ L.lambda_p[2:end]
        y = abs.(g[2:end] .- g[1:end-1]) ./ abs(g[end])
        series!(ax, x, y; color=col, marker=m, label=lab)
    end
    slope!(ax, 1 / 32, 1.2e-2, 2, 1 / 128; sign=1, labelshift=0.92)
    axislegend(ax; position=:lb, framevisible=false, labelsize=7, rowgap=0, patchsize=(16, 8), merge=true)
    tag!(ax, "(a)")

    ax = conv_axis(fig[1, 2]; xlabel=L"h_{\min}/\lambda_p", ylabel=L"\text{change of }|G_h|\text{ with the attachment}",
                   xticks=hticks([16, 32, 64, 128]), xreversed=true,
                   ylims=(3e-5, 1e-1))
    L = levels(pts, 0.05)
    x = L.hmin ./ L.lambda_p
    for (col, colour, m, lab) in ((:abs_G_interior, INK, :rect, "cell interior"), (:abs_G_edge, MUTED, :diamond, "cell edge"))
        series!(ax, x, abs.(L[!, col] ./ L.abs_G .- 1); color=colour, marker=m, label=lab)
    end
    slope!(ax, 1 / 16, 4e-2, 2, 1 / 128; sign=1, labelshift=0.92)
    axislegend(ax; position=:lb, framevisible=false, labelsize=7, rowgap=0, patchsize=(16, 8), merge=true)
    tag!(ax, "(b)")

    ax = conv_axis(fig[1, 3]; xlog=false, xlabel=L"\omega\text{ (rad/s)}", ylabel="error (V11)", ylims=(1e-5, 2e-2))
    w = Float64.(freq.ω)
    series3 = [
        (L"|\mathrm{Im}\,G_h/\gamma_r-1|", abs.(freq.err_ImG), C1, :circle),
        (L"|C^+_h/(\mathrm{i}\gamma_r)-1|", abs.(freq.err_Cplus), C2, :rect),
        (L"\text{frame }|C^-/C^+|", abs.(freq.reflection), C3, :utriangle),
        ("optical theorem", [opt[x] for x in w], C4, :diamond),
    ]
    for (lab, y, col, m) in series3
        series!(ax, w, y; color=col, marker=m, linewidth=1.6, markersize=5.2, strokewidth=0)
    end
    vlines!(ax, [OMEGA_TILDE]; color=MUTED, linewidth=0.9, linestyle=:dot)
    text!(ax, OMEGA_TILDE + 0.02, 1.5e-2; text=L"\tilde{\omega}", fontsize=8, color=MUTED, align=(:left, :top))
    # filled row by row so that the columns read (Im G, C⁺) and (frame, optical theorem)
    order = [1, 3, 2, 4]
    axislegend(ax, [[LineElement(color=series3[i][3], linewidth=1.6), marker_elem(series3[i][4], series3[i][3]; markersize=5.2)]
                    for i in order], [series3[i][1] for i in order];
               position=:cb, nbanks=2, framevisible=false, labelsize=6.5, colgap=4, rowgap=0,
               patchsize=(14, 7), patchlabelgap=3)
    tag!(ax, "(c)")

    save_figure(fig, "fig_3D_convergence")
    return fig
end

# ─── Main ────────────────────────────────────────────────────────────────────

function main()
    fig_resonator_convergence()
    fig_lattice_convergence()
    fig_freeplate_convergence()
    fig_3D_convergence()
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
