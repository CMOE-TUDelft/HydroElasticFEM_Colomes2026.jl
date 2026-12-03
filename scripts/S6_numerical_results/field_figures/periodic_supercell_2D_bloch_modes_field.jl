#=
periodic_supercell_2D_bloch_modes_field — Field figure of §6.3 (Bloch modes of line arrays).

Four Bloch modes, each as the forced response of a periodic supercell (periodic_supercell_2D_band_edges
`solve_cell`, patch loads with phase e^{iQx_n}) driven at ω_pole(1 + 1e-7). Near
the pole the response is the mode up to O(1e-7); the pole frequencies are those
stored in the records (the FE poles):
  top    a = 1 m line array (periodic_supercell_2D_band_edges reference, T_ρ = 0, p = 3, 16 el./cell):
         (a) lower edge ω_X (Qa = π, M = 2), (b) upper edge ω_Γ (Q = 0, M = 1);
  bottom ε_s = k_c a/2π = 1/8 lattice (periodic_supercell_2D_fluid_dilution reference case, 32 el./λ_c):
         (c) lower and (d) upper hybrid mode at Q = k_c (M = 8).
Check: |Im(1/g)/Re(1/g)| at the drive frequency (leakage) ≤ 1e-5, i.e. one
Bloch mode excited, and the plate field of the M = 1 and M = 2 cells periodic.

Figure (full width): 2 × 2 panels over eight cells, x/a and z/a; fluid Re φ
(displacement potential ψ = φ/(−iω), normalised per panel), surface line A Re η, resonator glyphs
(mass at A Re q, filled by arg(q/η)); all normalised so that max|q| = 1 at the
snapshot where resonator 1 is at its maximum. Bottom: dashed z = −1/k_c.

Outputs: data/sims/S6_numerical_results/field_figures/periodic_supercell_2D_bloch_modes_field/fields.jld2, plots/S6_numerical_results/field_figures/periodic_supercell_2D_bloch_modes_field/field.{pdf,png}
Run: julia --project -O1 scripts/S6_numerical_results/field_figures/periodic_supercell_2D_bloch_modes_field.jl [--force]
=#

using DrWatson
using JLD2
using Printf
using HydroElasticFEM_Colomes2026
using HydroElasticFEM_Colomes2026: PeriodicSupercell2DBandEdges, PeriodicSupercell2DFluidDilution
using HydroElasticFEM_Colomes2026.PeriodicSupercell2DBandEdges: PeriodicSupercell2DBandEdgesParams
using HydroElasticFEM_Colomes2026.PeriodicSupercell2DFluidDilution: PeriodicSupercell2DFluidDilutionParams
include(joinpath(@__DIR__, "field_style.jl"))

const ID = "periodic_supercell_2D_bloch_modes_field"
const EPS = 1e-7

findrecord(dir, prefix) = joinpath(dir, only(filter(f -> startswith(f, prefix), readdir(dir))))

"Supercell of M cells (spacing c.a) driven with Bloch index j at ω: fields and resonator displacements."
function mode(c, ω; M, j, xs, zs)
    a = c.a
    Q = 2π * j / (M * a)
    xn = [(n - 0.5) * a for n in 1:M]
    ph = cis.(Q .* xn)
    r = PeriodicSupercell2DBandEdges.resonator(c)
    sol = PeriodicSupercell2DBandEdges.solve_cell(c, ω; L=M * a, nx=M * c.elements_per_cell, x_load=xn, F_load=c.F .* ph,
                          x_res=xn, resonators=fill(r, M))
    g = sum(conj.(ph) .* sol.q) / (M * c.F)
    leak = abs(imag(1 / g) / real(1 / g))
    leak < 1e-5 || @warn "leakage $leak at ω = $ω"
    η_at = sample_x(sol.ηh, xn)
    # one supercell, then tiled (Bloch periodicity over M a: phase e^{iQMa} = 1)
    xc = filter(x -> x < M * a - 1e-12, xs)
    η = sample_x(sol.ηh, xc)
    φ = sample_xz(sol.ϕh, xc, zs)
    return (; q=sol.q, xn, η_at, xc, η, φ, leak, Q)
end

function compute()
    p5 = PeriodicSupercell2DBandEdgesParams(T_ρ=0.0, elements_per_cell=16, order=3)
    d5 = wload(findrecord(test_datadir(REPO, "sims", "periodic_supercell_2D_band_edges"), "T_ρ=0.0_elements_per_cell=16_order=3_"))
    p8 = PeriodicSupercell2DFluidDilutionParams()                                     # reference case: C_ρ = 0.49, H = 10, ω_r = 10, M = 8
    d8 = wload(findrecord(test_datadir(REPO, "sims", "periodic_supercell_2D_fluid_dilution"),
                          "C_ρ=0.49_H=10.0_M=8_T_ρ=0.0_elements_per_wavelength=32_order=3_ω_r=10.0_"))
    c8 = PeriodicSupercell2DFluidDilution.derived(p8)
    out = Dict{String,Any}("a5" => p5.a, "a8" => c8.a, "kc" => c8.kc)
    specs = [("a", p5, d5["omega_X_h"], 2, 1), ("b", p5, d5["omega_gamma_h"], 1, 0),
             ("c", c8.cell, d8["omega_minus_h"], 8, 1), ("d", c8.cell, d8["omega_plus_h"], 8, 1)]
    for (k, c, ωp, M, j) in specs
        he = c.a / c.elements_per_cell
        xs = grid(0.0, M * c.a, he; per=6)
        zs = grid(-3c.a, 0.0, he / 2; per=4)
        m = mode(c, ωp * (1 + EPS); M=M, j=j, xs=xs, zs=zs)
        @info "mode $k" ωp M j m.leak
        out[k] = Dict("omega" => ωp, "M" => M, "j" => j, "a" => c.a, "q" => m.q, "xn" => m.xn,
                      "eta_at" => m.η_at, "xc" => m.xc, "zs" => collect(zs), "eta" => m.η, "phi" => m.φ,
                      "leak" => m.leak, "Q" => m.Q)
    end
    return out
end

# ─── Plot ───────────────────────────────────────────────────────────────────

const NCELL = 8
const A_GLYPH = 0.4           # exaggeration (in units of a) for max|q| = 1

"Tile a supercell field (rows = x) to NCELL cells."
tile(v::AbstractVector, n) = repeat(v, n)
tile(F::AbstractMatrix, n) = repeat(F, n, 1)

function mode_panel!(ax, m)
    a, M = m["a"], m["M"]
    n = NCELL ÷ M
    s = conj(m["q"][1]) / abs(m["q"][1]) / maximum(abs.(m["q"]))   # resonator 1 real, max|q| = 1
    xc = m["xc"] ./ a
    ξ = vcat([xc .+ (k - 1) * M for k in 1:n]...)
    ζ = m["zs"] ./ a
    # displacement potential ψ = φ/(−iω) (∂_z ψ = η): in phase with η and q, whereas φ is in
    # quadrature with them for a lossless mode
    φ = real.(tile(m["phi"], n) .* s ./ (-im * m["omega"]))
    φ .-= sum(φ) / length(φ)          # φ is defined up to a constant in the closed periodic cell
    φ ./= symlim(φ; q=0.98)            # saturates the thin near-field peaks at the attachments
    fluid_panel!(ax, ξ, ζ, φ; lim=1.0)
    η = tile(m["eta"], n) .* s
    surface_line!(ax, ξ, η, A_GLYPH)
    for k in 1:n, (i, x) in enumerate(m["xn"])
        resonator_glyph!(ax, x / a + (k - 1) * M, m["q"][i] * s, m["eta_at"][i] * s;
                         A=A_GLYPH, size=0.6, markersize=5)
    end
    rs = @sprintf("%.3f", maximum(abs.(m["eta"])) / maximum(abs.(m["q"])))
    text!(ax, NCELL - 0.1, -2.9; text=L"\max|\eta|/\max|q| = %$(rs)", fontsize=7,
          align=(:right, :bottom), color=INK)
    xlims!(ax, 0, NCELL)
    ylims!(ax, -3, 1.9)
end

const TITLES = Dict("a" => (L"\omega_X", "lower edge, Qa = π"), "b" => (L"\omega_\Gamma", "upper edge, Q = 0"),
                    "c" => (L"\omega_-(k_c)", "lower hybrid"), "d" => (L"\omega_+(k_c)", "upper hybrid"))

function plot(d)
    fig = with_theme(field_theme()) do
        fig = Figure(size=(WIDTH, 300), figure_padding=(2, 6, 2, 2))
        for (k, pos) in zip(("a", "b", "c", "d"), ((1, 1), (1, 2), (2, 1), (2, 2)))
            m = d[k]
            ax = Axis(fig[pos...]; aspect=DataAspect(), xticks=0:2:NCELL, yticks=[-3, -2, -1, 0],
                      xlabel=pos[1] == 2 ? L"x/a" : "", ylabel=pos[2] == 1 ? L"z/a" : "",
                      xticklabelsvisible=pos[1] == 2, yticklabelsvisible=pos[2] == 1)
            mode_panel!(ax, m)
            sym, txt = TITLES[k]
            ax.title = rich("($(k)) ", txt, ",  ω = ", @sprintf("%.4f", m["omega"]), " rad/s";
                            font=:regular)
            ax.titlesize = 8.5
            ax.titlealign = :left
            if k in ("c", "d")
                hlines!(ax, [-1 / (d["kc"] * d["a8"])]; color=INK, linestyle=DASH, linewidth=0.7)
            end
        end
        Label(fig[1, 3], rich("a = 1 m\n(", rich("ε", font=:italic), subscript("s"), " = 0.44)");
              fontsize=8, rotation=0, halign=:left, tellheight=false)
        Label(fig[2, 3], rich("ε", font=:italic, subscript("s"), " = 1/8\n(a = $(round(d["a8"]; digits=3)) m)");
              fontsize=8, halign=:left, tellheight=false)
        g = fig[3, 1:2] = GridLayout()
        Colorbar(g[1, 1]; colormap=CMAP_DIV, limits=(-1, 1), vertical=false, height=5, width=150,
                 label=L"\mathrm{Re}\,\psi/\psi_\mathrm{ref},\ \ \psi = \phi/(-\mathrm{i}\omega)", flipaxis=false, ticks=[-1, 0, 1])
        Colorbar(g[1, 2]; colormap=CMAP_PHASE, limits=(0, 2), vertical=false, height=5, width=150,
                 label=L"\arg(q/\eta)/\pi\ \mathrm{(resonator\ mass)}", flipaxis=false, ticks=[0, 0.5, 1, 1.5, 2])
        colgap!(g, 30)
        rowgap!(fig.layout, 4)
        colgap!(fig.layout, 8)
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
