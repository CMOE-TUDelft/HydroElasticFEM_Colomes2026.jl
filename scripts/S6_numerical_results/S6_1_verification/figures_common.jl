#=
figures_common.jl — Style and helpers shared by the convergence figures of §6.1
(CairoMakie). Included by the four S6_1_*_figure.jl scripts; the panels themselves
are drawn by the per-test scripts V*.jl.

Style: figure width 7.0 in (\linewidth of a two-column figure*), 1 unit = 1 pt,
PNG at 300 dpi; Computer Modern throughout. Dashed grey lines: reference slopes
2(p − 1). Grey bands: error floors (extraction and round-off). Colours:
categorical slots of the validated dataviz palette.
=#

const _VERIF_FIGURES_COMMON = true

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "tables_common.jl"))   # plots_dir, FLOOR

using CairoMakie
using CSV
using DataFrames

const FIG_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const FIG_EXP = joinpath(FIG_REPO, "data", "exp_pro")

# Figure size in pt (7.0 in wide); saved with 1 unit = 1 pt, PNG at 300 dpi.
const WIDTH = 7.0 * 72

# categorical slots 1-5 of the dataviz reference palette (validated, light surface);
# slots 3-5 are below 3:1 contrast, so series using them also carry their own marker
const C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
const INK, MUTED, GRID, FLOORBAND = "#2b2b2b", "#6b6b6b", "#e6e6e3", "#f1f1ef"
const DASH = Linestyle([0.0, 4.0, 7.0])
const MARKER = Dict(2 => :circle, 3 => :rect)

# λ_p(ω_r)/a of the reference line array (periodic_supercell_2D_band_edges header): T_ρ = 0 and 9.8
# (converts elements per cell into elements per wavelength; used by V3, V4)
const EPC_TO_EPW = Dict(0.0 => 2.29, 9.8 => 3.26)

# ─── Helpers ──────────────────────────────────────────────────────────────────

readcsv(id, file) = CSV.read(joinpath(FIG_EXP, id, file), DataFrame)

"LaTeX label (same as L\"…\"); the V*.jl scripts use it so that they parse without Makie."
tex(s) = Makie.latexstring(s)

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

"Horizontal legend below the panels (row 2 of the figure)."
function bottom_legend!(fig, elems, labels)
    Legend(fig[2, 1:3], elems, labels; orientation=:horizontal, framevisible=false, labelsize=7.5,
           colgap=14, patchsize=(22, 8), padding=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
end

"Save `fig` as `name`.{pdf,png} in `dir` (default plots/ mirror of the calling script: `plots_dir(@__DIR__)`)."
function save_figure(fig, name, dir)
    mkpath(dir)
    save(joinpath(dir, name * ".pdf"), fig; pt_per_unit=1)
    save(joinpath(dir, name * ".png"), fig; px_per_unit=300 / 72)
    println("wrote ", joinpath(dir, name), ".{pdf,png}")
end

# Computer Modern throughout, so that text and the LaTeX labels match (and the manuscript).
newfigure(h) = Figure(size=(WIDTH, h), fontsize=8, figure_padding=(4, 6, 2, 4),
                      fonts=(regular=Makie.texfont(), bold=Makie.texfont(:bold), italic=Makie.texfont(:italic)))
