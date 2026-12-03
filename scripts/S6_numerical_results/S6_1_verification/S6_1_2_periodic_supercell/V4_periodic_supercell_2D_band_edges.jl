#=
V4 — Band edges, interior band frequencies and gap of the reference line array
(a = 1 m) on a closed periodic supercell (§6.1.2 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_L_in,  column V4              V4_inputs()
  Table tab:verif_L_res, the five V4 rows       V4_results()
  Figure fig:lattice_convergence, panels (a), (b)   V4_panels!(fig), V4_legend()
Assembled by S6_1_2_tables.jl (tables) and S6_1_2_figure.jl (figure).

FE run (periodic_supercell_2D_band_edges, also the source of Figure fig:fe_bands in §6.3):
  scripts/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_band_edges.jl
Data read: data/exp_pro/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_band_edges/checks.csv, errors.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/V4_periodic_supercell_2D_band_edges.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V4_ID = "periodic_supercell_2D_band_edges"

function V4_inputs()
    f5 = "periodic_supercell_2D_band_edges"
    return (head="V4 band edges", rows=[
        "Host" => "\$T_\\rho\\in\\{0,9.8\\}\$",
        "Spacing \$a\$ (\\si{\\meter})" => "\$$(P(f5,"a"))\$",
        "Loading" => "\$m_{\\rho,r}=$(P(f5,"m_ρr"))~\\si{\\meter\\squared}\$",
        "Bloch wavenumber" => "\$Q=0\$ (\$M=1\$), \$\\pi/a\$ (\$M=2\$), \$Qa\\in\\{\\tfrac\\pi4,\\tfrac\\pi2,\\tfrac{3\\pi}4\\}\$ (\$M=$(P(f5,"M_band"))\$)",
        "Mesh, \$p=3\$" => "4, 8, 16, 32 el./cell",
    ])
end

# The band edges and the gap are shown as convergence plots (panels a, b), not in the table.
function V4_results()
    id = V4_ID
    return [
        ("V4", "Interior band frequencies", "Lattice sums~\\eqref{eq:bloch}", E(cmax(id, r"^band samples, finest mesh, .*p=3$")), "floor"),
        ("V4", "Bare host \$\\omega_0(\\pi/a)\$", "Dispersion relation", E(cmax(id, r"^bare ω₀\(π/a\), finest mesh, .*p=3$")), "floor"),
        ("V4", "Bloch leakage \$|\\operatorname{Im}(1/g)|\$ (relative)", "\$0\$", E(cmax(id, r"^Bloch projection leakage, .*p=3$")), "--"),
        ("V4", "Distance of the FE edges to the lattice sums over their distance to the truncated local edges", "\$\\leq10^{-2}\$", E(cmax(id, r"closer to lattice sum.*p=3$")), "--"),
        ("V4", "Gap over the homogenised anticrossing width", "\$<\\tfrac12\$", @sprintf("\$%.3f\$--\$%.3f\$", crange(id, r"^gap / anticrossing width, .*p=3$")...), "--"),
    ]
end

# ─── Figure fig:lattice_convergence, panels (a) and (b) (needs figures_common.jl) ─

V4_colour(T) = T == 0.0 ? C1 : C2

V4_err_edges(df) = max.(df.err_X, df.err_gamma)
V4_err_gap(df) = df.err_gap

function V4_ladder(df, f, T, p)
    sel = df[(df.T_ρ .== T) .& (df.order .== p), :]
    pts = sort(collect(zip(Float64.(sel.elements_per_cell), f(sel))))
    return first.(pts) .* EPC_TO_EPW[T], last.(pts)
end

"Panels (a) band edges, max of the relative errors of ω_Γ and ω_X, and (b) gap ω_Γ − ω_X, a = 1 m, in fig[1, 1:2]."
function V4_panels!(fig)
    r15 = readcsv(V4_ID, "errors.csv")
    floor_ = Dict(:edges => 3e-10, :gap => 1e-8)
    epw_ticks = ([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"])
    for (j, f, key, ylab, t) in ((1, V4_err_edges, :edges, tex(raw"\text{error of }\omega_\Gamma\text{, }\omega_X"), "(a)"),
                                 (2, V4_err_gap, :gap, tex(raw"\text{error of }\omega_\Gamma-\omega_X"), "(b)"))
        ax = conv_axis(fig[1, j]; xlabel=tex(raw"\text{elements per }\lambda_p(\omega_r)"), ylabel=ylab, xticks=epw_ticks,
                       ylims=(key == :edges ? 1e-13 : 1e-11, 1e-1), ystep=2)
        floorband!(ax, 1e-14, floor_[key])
        for T in (0.0, 9.8), p in (2, 3)
            x, y = V4_ladder(r15, f, T, p)
            series!(ax, x, y; color=V4_colour(T), marker=MARKER[p], filled=p == 3)
        end
        x2, y2 = V4_ladder(r15, f, 0.0, 2)
        slope!(ax, x2[1], y2[1] * 2.2, 2, x2[end])
        x3, y3 = V4_ladder(r15, f, 0.0, 3)
        slope!(ax, x3[1], y3[1] * 2.2, 4, x3[3])
        tag!(ax, t)
        j == 1 && text!(ax, 160, floor_[:edges] / 3; text="floor", fontsize=8, color=MUTED, align=(:right, :top))
    end
end

"Legend entries of the figure: pre-tension T_ρ (colour), order p (marker); shared with panel (c), V5."
function V4_legend()
    elems = Any[[LineElement(color=V4_colour(T), linewidth=2)] for T in (0.0, 9.8)]
    push!(elems, marker_elem(:circle, INK; filled=false), marker_elem(:rect, INK))
    labels = Any[tex(raw"T_\rho=0"), tex(raw"T_\rho=9.8"), tex(raw"p=2"), tex(raw"p=3")]
    return elems, labels
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V4_inputs(), V4_results())
end
