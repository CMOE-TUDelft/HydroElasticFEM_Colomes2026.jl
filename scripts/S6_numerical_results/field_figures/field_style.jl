#=
field_style.jl — Shared style and helpers of the field figures of §6.2–6.7
(scripts F6_<k>_*.jl in this folder). Included, not a module.

Visual language (the same in all six figures):
  - fluid panels: snapshot Re(φ e^{-iωt}) at ωt = 0, normalised, diverging
    colormap `CMAP_DIV` with symmetric limits; magnitudes: log10|·| on `CMAP_SEQ`;
    true aspect ratio (DataAspect);
  - surface: thick line z = A·Re η on the plate, thin line z = A·Re κ in open
    water (A: exaggeration, stated in the caption);
  - resonators: mass-spring glyph at the attachment, mass displaced by A·Re q and
    filled by the phase arg(q/η) on the cyclic colormap `CMAP_PHASE`;
  - energy bar: stacked |R|², |T|², 𝒜.
Palette and type follow scripts/S6_numerical_results/S6_1_verification/figures_common.jl.
=#

using CairoMakie
using Gridap
using Gridap.CellData: Interpolable, KDTreeSearch
const GPoint = Gridap.Point            # (Makie also exports a Point)

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(@__DIR__, "..", "..", "section_paths.jl"))   # test_datadir
const SECTION_DIR = relpath(@__DIR__, joinpath(REPO, "scripts"))   # plots/ and data/ mirror scripts/

# ─── Paper style ────────────────────────────────────────────────────────────

const WIDTH = 7.0 * 72                 # full width (figure*), pt
const COLWIDTH = 3.4 * 72              # one column, pt
const C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
const INK, MUTED, GRID, SHADE = "#2b2b2b", "#6b6b6b", "#e6e6e3", "#f1f1ef"
const DASH = Linestyle([0.0, 4.0, 7.0])
const CMAP_DIV = :balance              # signed fields (perceptually uniform, diverging)
const CMAP_SEQ = :lipari               # magnitudes (sequential)
const CMAP_PHASE = :romaO              # phases (cyclic)
const C_R, C_T, C_A = C1, "#9fc3ea", C2   # energy bar: reflected, transmitted, absorbed

field_theme() = Theme(fontsize=9, fonts=(regular=Makie.texfont(), bold=Makie.texfont(:bold),
                                         italic=Makie.texfont(:italic)),
                      Axis=(xgridvisible=false, ygridvisible=false, topspinevisible=false,
                            rightspinevisible=false, leftspinecolor=MUTED, bottomspinecolor=MUTED,
                            xtickcolor=MUTED, ytickcolor=MUTED, xticksize=3, yticksize=3,
                            xticklabelsize=8, yticklabelsize=8, xlabelsize=8.5, ylabelsize=8.5),
                      Colorbar=(ticklabelsize=7.5, labelsize=8, ticksize=2.5, spinewidth=0.5),
                      Lines=(linewidth=1.2,))

tag!(ax, s; color=INK) = text!(ax, 0.01, 0.97; text=s, space=:relative, fontsize=9, color=color,
                               align=(:left, :top), font=:bold)

"Save `fig` as PDF (1 unit = 1 pt) and PNG (300 dpi) in plots/S6_numerical_results/field_figures/<id>/<name>."
function save_fig(fig, id, name)
    out = joinpath(REPO, "plots", SECTION_DIR, id)
    mkpath(out)
    save(joinpath(out, name * ".pdf"), fig; pt_per_unit=1)
    save(joinpath(out, name * ".png"), fig; px_per_unit=300 / 72)
    @info "saved" joinpath(out, name)
end

# ─── Field sampling ─────────────────────────────────────────────────────────

"""
    sample_points(fh, pts)

Values of the CellField `fh` at the points `pts`: direct evaluation, else an
`Interpolable` with a KD-tree search (mapped meshes, points on cell faces).
"""
function sample_points(fh, pts::AbstractVector)
    try
        return collect(fh(pts))
    catch
        fi = Interpolable(fh; searchmethod=KDTreeSearch(num_nearest_vertices=8))
        return [fi(p) for p in pts]
    end
end

"""
    sample_xz(fh, xs, zs; zoff=0)

Complex matrix F[i, j] = fh(xs[i], zs[j] + zoff) on a regular grid (the
surface is at z = 0 in the 2D set-ups; points on z = 0 are moved inside by
1e-9 m).
"""
function sample_xz(fh, xs, zs; zoff=0.0)
    zz = [min(z, -1e-9) + zoff for z in zs]
    pts = vec([GPoint(x, z) for x in xs, z in zz])
    return reshape(ComplexF64.(sample_points(fh, pts)), length(xs), length(zs))
end

"Values on the surface line z = `z0` (plate deflection, free surface)."
sample_x(fh, xs; z0=0.0) = ComplexF64.(sample_points(fh, [GPoint(x, z0) for x in xs]))

"Grid with spacing ≤ h/`per` on [a, b]."
grid(a, b, h; per=4) = range(a, b; length=ceil(Int, (b - a) / h * per) + 1)

# ─── Drawing ────────────────────────────────────────────────────────────────

"Symmetric colour limit: the `q` quantile of |F| (robust to source and near-field peaks)."
function symlim(F; q=0.995)
    v = sort!(vec(abs.(F)))
    return v[clamp(round(Int, q * length(v)), 1, length(v))]
end

"Heatmap of the real matrix `F` (x along rows), rasterised so that the PDF stays small."
function fluid_panel!(ax, xs, zs, F; lim=symlim(F), cmap=CMAP_DIV, colorrange=(-lim, lim))
    return heatmap!(ax, xs, zs, F; colormap=cmap, colorrange=colorrange, rasterize=3)
end

"Surface line z = A·Re(w) over `xs`; plate thick, open water thin."
surface_line!(ax, xs, w, A; plate=true, color=INK) =
    lines!(ax, xs, A .* real.(w); color=color, linewidth=plate ? 2.0 : 0.8)

"""
    resonator_glyph!(ax, x, q, η; A, size)

Mass-spring glyph of a resonator attached at (x, A Re η): a zigzag spring up
to a square mass at height 1.6`size` + A Re q, the mass filled by the phase of
q/η (cyclic colormap; 0 = in phase with the plate, 1 = antiphase).
"""
function resonator_glyph!(ax, x, q, η; A, Aq=A, size=0.25, nzig=4, markersize=5.5)
    zb = A * real(η)
    zt = 1.6size + Aq * real(q)
    zs = collect(range(zb, zt; length=2nzig + 3))
    xs = [i == 1 || i == length(zs) ? x : x + 0.25size * (isodd(i) ? 1 : -1) for i in eachindex(zs)]
    lines!(ax, xs, zs; color=INK, linewidth=0.6)
    lines!(ax, [x - 0.35size, x + 0.35size], fill(1.6size, 2); color=MUTED, linewidth=0.5)   # rest position of the mass
    ph = mod(angle(q / η) / π, 2.0)          # phase / π in [0, 2)
    scatter!(ax, [x], [zt]; marker=:rect, markersize=markersize, color=[ph], colormap=CMAP_PHASE,
             colorrange=(0, 2), strokecolor=INK, strokewidth=0.5)
end

"""
    energy_bar!(ax, R2, T2, A)

One stacked horizontal bar |R|² (reflected) + |T|² (transmitted) + 𝒜 (absorbed),
with the values written inside the segments wider than 0.12.
"""
function energy_bar!(ax, R2, T2, A; labels=true)
    vals = [R2, T2, max(A, 0.0)]
    cols = [C_R, C_T, C_A]
    x0 = 0.0
    for (v, c) in zip(vals, cols)
        poly!(ax, Rect(x0, 0.0, v, 1.0); color=c, strokewidth=0)
        if labels && v > 0.12
            text!(ax, x0 + v / 2, 0.5; text=string(round(v; digits=2)), align=(:center, :center),
                  fontsize=7, color=c == C_T ? INK : :white)
        end
        x0 += v
    end
    xlims!(ax, 0, 1)
    ylims!(ax, 0, 1)
    hidedecorations!(ax)
    hidespines!(ax)
end

"Legend entries of the energy bar (to place once per figure)."
energy_legend_elements() = ([PolyElement(color=C_R), PolyElement(color=C_T), PolyElement(color=C_A)],
                            [L"|R|^2", L"|T|^2", L"\mathcal{A}"])
