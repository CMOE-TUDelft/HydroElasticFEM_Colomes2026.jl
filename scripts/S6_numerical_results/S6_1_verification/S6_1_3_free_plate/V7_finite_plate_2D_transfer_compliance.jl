#=
V7 — Transfer compliance G_{B,h} of a free plate of length 20 m at 25 points and
five frequencies (§6.1.3 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_B_in,  column V7              V7_inputs()
  Table tab:verif_B_res, the two V7 rows        V7_results()
  Figure fig:freeplate_convergence, panels (a), (b)   V7_panels!(fig), V7_legend()
Assembled by S6_1_3_tables.jl (tables) and S6_1_3_figure.jl (figure).

FE run (finite_plate_2D_transfer_compliance, also the source of Figure fig:GB_diagonal in §6.5):
  scripts/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_transfer_compliance.jl
Data read: data/exp_pro/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_transfer_compliance/checks.csv, convergence.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/V7_finite_plate_2D_transfer_compliance.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V7_ID = "finite_plate_2D_transfer_compliance"

V7_inputs() = (head="V7 transfer compliance", rows=[
    "\$L_p\$ (\\si{\\meter})" => "\$$(P("finite_plate_2D_transfer_compliance","Lp"))\$",
    "Points" => "25: \$x=0.5,1.5,\\dots,19.5\$ and 5 random (fixed seed)",
    "Resonators" => "--",
    "\$\\omega\$ (\\si{\\radian\\per\\second})" => "\$2\$, \$5\$, \$9.8\$, \$10\$, \$10.2\$; \$\\omega(1\\pm10^{-6})\$ for \$\\partial_\\omega\\mathbf{G}_{B,h}\$",
    "Truncation" => "\$4\$, \$6\$, \$8\$ decay lengths",
    "Mesh, \$p=3\$" => "\$n=4,8,16\$; 32 at \$\\omega\\in\\{2,5\\}\$",
])

# The mesh and truncation changes are shown in panels (a), (b), not in the table.
function V7_results()
    id = V7_ID
    return [
        ("V7", "Reciprocity \$\\|\\mathbf{G}_{B,h}-\\mathbf{G}_{B,h}^{\\mathsf T}\\|/\\|\\mathbf{G}_{B,h}\\|\$, 37 cases", "\$0\$, Remark~\\ref{rem:reciprocity}", E(cmax(id, r"^reciprocity")), "--"),
        ("V7", "Mirror symmetry about the plate centre", "\$0\$", E(cmax(id, r"^mirror symmetry")), "--"),
    ]
end

# ─── Figure fig:freeplate_convergence, panels (a) and (b) (needs figures_common.jl) ─

V7_freqs() = [(2.0, C1, :circle), (5.0, C2, :rect), (9.8, C3, :utriangle), (10.0, C4, :diamond), (10.2, C5, :dtriangle)]

"""
Panels (a) change of G_B between successive meshes as an equivalent frequency shift
δω/ω against the mesh parameter n (finer mesh) and (b) change of G_B when the open
water is truncated at 4 or 8 instead of 6 decay lengths; colour and marker =
frequency; in fig[1, 1:2].
"""
function V7_panels!(fig)
    conv = readcsv(V7_ID, "convergence.csv")
    row(w) = conv[findfirst(==(w), conv.ω), :]

    ax = conv_axis(fig[1, 1]; xlabel=tex(raw"\text{mesh parameter }n"), ylabel=tex(raw"\text{mesh change }\delta\omega/\omega"),
                   xticks=([8, 16, 32], ["8", "16", "32"]), ylims=(3e-7, 3e-3))
    for (w, c, m) in V7_freqs()
        r = row(w)
        pts = [(n, Float64(r[k])) for (n, k) in ((8, :shift_4_8), (16, :shift_8_16), (32, :shift_16_32))]
        pts = filter(p -> !isnan(p[2]), pts)
        series!(ax, first.(pts), last.(pts); color=c, marker=m)
    end
    slope!(ax, 8, row(2.0).shift_4_8 * 2.2, 2, 32)
    slope!(ax, 16, row(5.0).shift_8_16 * 0.4, 4, 32)
    xlims!(ax, 6.5, 42)
    tag!(ax, "(a)")

    ax = conv_axis(fig[1, 2]; xlog=false, xlabel=tex(raw"\text{open water }\ell_{\mathrm{out}}\text{ (decay lengths)}"),
                   ylabel=tex(raw"\text{truncation change }\delta\omega/\omega"), xticks=([4, 6, 8], ["4", "6\n(used)", "8"]), ylims=(3e-10, 3e-6))
    for (w, c, m) in V7_freqs()
        r = row(w)
        series!(ax, [4.0, 8.0], [r.shift_trunc_4_6, r.shift_trunc_8_6]; color=c, marker=m)
    end
    xlims!(ax, 3.5, 8.5)
    tag!(ax, "(b)")
end

"Legend entries of panels (a), (b): frequency (colour and marker)."
function V7_legend()
    elems = [[LineElement(color=c, linewidth=2), marker_elem(m, c)] for (_, c, m) in V7_freqs()]
    labels = [tex(raw"\omega=2"), tex(raw"\omega=5"), tex(raw"\omega=9.8"), tex(raw"\omega=10"), tex(raw"\omega=10.2")]
    return elems, labels
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V7_inputs(), V7_results())
end
