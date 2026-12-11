#=
V9 — One resonator at seven positions on free plates of 5 and 20 m, wave incident
from the left: absorbed fraction against the bound (§6.1.3 of the paper).

Output                                        Produced here by
  Input table, column V9                      V9_inputs()
  Results table, the four V9 rows             V9_results()
  Convergence figure, panel (c)               V9_panel!(fig)
Assembled by S6_1_3_tables.jl (tables) and S6_1_3_figure.jl (figure).

FE run (finite_plate_2D_asymmetric_absorption, also the source of the asymmetric-absorption figure in §6.5):
  scripts/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption.jl
Data read: data/exp_pro/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption/checks.csv, errors.csv

Run alone, to print its input and result summaries:
  julia --project scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/V9_finite_plate_2D_asymmetric_absorption.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V9_ID = "finite_plate_2D_asymmetric_absorption"

function V9_inputs()
    f4 = "finite_plate_2D_asymmetric_absorption"
    return (head="V9 absorption bound", rows=[
        "\$L_p\$ (\\si{\\meter})" => "\$5\$, \$20\$",
        "Points" => "one resonator at \$x_1\\in\\{\\tfrac{L_p}2,\\tfrac{L_p}4,\\tfrac{L_p}8,0.25\\}\$ and \$L_p-x_1\$",
        "Resonators" => "\$m_{\\rho,r}=$(P(f4,"m_ρr"))~\\si{\\meter\\squared}\$, \$\\omega_r=$(P(f4,"ω_r"))\$; 41 values of \$\\zeta\$ log-spaced in \$[10^{-3},10^{-1}]\$",
        "\$\\omega\$ (\\si{\\radian\\per\\second})" => "\$\\widetilde\\omega_r\$ of the lossless resonator",
        "Truncation" => "\$6\$ decay lengths",
        "Mesh, \$p=3\$" => "\$n=8\$; 16 for \$L_p=5\$ and as a check",
    ])
end

# 𝒜 at critical coupling against the bound is shown in panel (c).
function V9_results()
    id = V9_ID
    return [
        ("V9", "\$\\max_\\zeta\\mathcal{A}\$ against the bound", "analytical absorption bound", E(cmax(id, r"^max_ζ 𝒜 vs bound")), "--"),
        ("V9", "Bound at \$x_1\$ plus bound at \$L_p-x_1\$", "\$1\$", E(cmax(id, r"^bound\(x1\) \+ bound")), "--"),
        ("V9", "Radiated power \$\\tfrac12\\omega\\operatorname{Im}G\$ against open-water flux", "Equal", E(cmax(id, r"^radiated power")), "--"),
        ("V9", "Bound, mesh \$n=8\$ against \$16\$", "--", E(cmax(id, r"^bound, mesh 8 vs 16")), "--"),
    ]
end

# ─── Convergence figure, panel (c) (needs figures_common.jl) ─────

"""
Panel (c): deviation of the absorbed fraction at critical coupling from the bound
against the attachment position, n = 8 (open) and 16 (filled); dashed: ζ_crit²;
in fig[1, 3].
"""
function V9_panel!(fig)
    r24 = readcsv(V9_ID, "errors.csv")
    plates = [(5.0, :circle, INK), (20.0, :diamond, MUTED)]
    ax = conv_axis(fig[1, 3]; xlog=false, xlabel=tex(raw"\text{attachment }x_1/L_p"), ylabel="deviation from the bound",
                   ylims=(1e-9, 1e-3), xticks=(0:0.25:1, ["0.00", "0.25", "0.50", "0.75", "1.00"]))
    for (L, m, c) in plates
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
    labels = Any[tex(raw"L_p=5\text{ m}"), tex(raw"n=8"), tex(raw"\zeta_{\mathrm{crit}}^2"), tex(raw"L_p=20\text{ m}"), tex(raw"n=16")]
    axislegend(ax, elems, labels; position=:cb, nbanks=3, framevisible=false, labelsize=6.5,
               colgap=5, rowgap=0, patchsize=(12, 7), patchlabelgap=3)
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V9_inputs(), V9_results())
end
