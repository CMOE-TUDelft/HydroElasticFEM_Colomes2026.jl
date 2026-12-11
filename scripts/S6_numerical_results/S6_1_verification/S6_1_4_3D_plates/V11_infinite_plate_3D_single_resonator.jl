#=
V11 — Point resonator at the centre of a plate covering the whole surface: one
quarter of a square of side 16 λ_p with a Kelvin–Voigt absorbing frame, p = 3
(§6.1.4 of the paper).

Output                                        Produced here by
  Input table, column V11                     V11_inputs()
  Results table, the four V11 rows            V11_results()
  Convergence figure, panel (c)               V11_panel!(fig)
Assembled by S6_1_4_tables.jl (tables) and S6_1_4_figure.jl (figure).

FE run (infinite_plate_3D_single_resonator, also the source of the capture-width figure in §6.7):
  scripts/S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator.jl
Data read: data/exp_pro/S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator/checks.csv, frequencies.csv, zeta_sweep.csv

Run alone, to print its input and result summaries:
  julia --project scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/V11_infinite_plate_3D_single_resonator.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V11_ID = "infinite_plate_3D_single_resonator"

function V11_inputs()
    f3 = "infinite_plate_3D_single_resonator"
    return (head="V11 capture width", rows=[
        "Plate" => "\$m_\\rho=0.01\$, \$C_\\rho=0.49\$, \$T_\\rho=0\$",
        "Domain" => "quarter of a square of side \$16\\lambda_p\$, two symmetry planes; plate over the whole surface",
        "Absorption" => "Kelvin--Voigt frame from \$4.89\\lambda_p\$, width \$3.11\\lambda_p\$, \$\\omega\\tau=$(P(f3,"sponge_strength"))\$, ramp \$\\xi^2\$",
        "Resonator" => "point, \$m_r=$(P(f3,"m_r"))~\\si{\\meter\\cubed}\$, \$\\omega_r=$(P(f3,"ω_r"))\$; \$\\zeta\$ swept by Sherman--Morrison",
        "Forcing" => "unit point load",
        "\$\\omega\$" => "11 values in \$\\widetilde\\omega\\pm0.56\$, \$\\widetilde\\omega=9.9506\$",
        "Order, penalty" => "\$p=3\$, \$\\gamma=$(P(f3,"γ"))\$",
        "Mesh" => "\$h=\\lambda_p/$(P(f3,"epw"))\$; variants \$\\lambda_p/4\$ and frame at \$4\\lambda_p\$",
        "Extraction" => "far-field amplitude fitted on rings \$1.5\\lambda_p\\leq r\\leq4.4\\lambda_p\$",
    ])
end

# Im G, C⁺, the optical theorem and the frame reflection are shown in panel (c).
function V11_results()
    id = V11_ID
    zs = table(id, "zeta_sweep.csv")
    return [
        ("V11", "Wavenumber \$|k_h/k_0-1|\$", "Dispersion relation", E(cmax(id, r"^\|k_h/k₀ − 1\|")), "--"),
        ("V11", "\$|\\operatorname{Re}G_h(\\mathbf{0})/\\operatorname{Re}G(\\mathbf{0})-1|\$", "Green function", E(cmax(id, r"^\|Re G_h")), "--"),
        ("V11", "Absorption cross-section \$\\sigma_{\\rm abs}k_0\$", "Theory", E(cmax(id, r"^σ_abs k₀ FE vs theory")), "--"),
        ("V11", "Maximum of \$k_0\\sigma_{\\rm abs}\$", "Bound \$1\$", @sprintf("\$%.3f\$", maximum(num(r["sigma_abs_k0"]) for r in zs)), "--"),
    ]
end

# ─── Convergence figure, panel (c) (needs figures_common.jl) ────────────

const V11_OMEGA_TILDE = 9.9506

"Panel (c): errors of V11 against the frequency; dotted: renormalised resonance; in fig[1, 3]."
function V11_panel!(fig)
    freq = readcsv(V11_ID, "frequencies.csv")
    zs = readcsv(V11_ID, "zeta_sweep.csv")
    opt = Dict(k.ω => maximum(abs.(g.optical_residual)) for (k, g) in pairs(groupby(zs, :ω)))

    ax = conv_axis(fig[1, 3]; xlog=false, xlabel=tex(raw"\omega\text{ (rad/s)}"), ylabel="error (V11)", ylims=(1e-5, 2e-2))
    w = Float64.(freq.ω)
    series3 = [
        (tex(raw"|\mathrm{Im}\,G_h/\gamma_r-1|"), abs.(freq.err_ImG), C1, :circle),
        (tex(raw"|C^+_h/(\mathrm{i}\gamma_r)-1|"), abs.(freq.err_Cplus), C2, :rect),
        (tex(raw"\text{frame }|C^-/C^+|"), abs.(freq.reflection), C3, :utriangle),
        ("optical theorem", [opt[x] for x in w], C4, :diamond),
    ]
    for (lab, y, col, m) in series3
        series!(ax, w, y; color=col, marker=m, linewidth=1.6, markersize=5.2, strokewidth=0)
    end
    vlines!(ax, [V11_OMEGA_TILDE]; color=MUTED, linewidth=0.9, linestyle=:dot)
    text!(ax, V11_OMEGA_TILDE + 0.02, 1.5e-2; text=tex(raw"\tilde{\omega}"), fontsize=8, color=MUTED, align=(:left, :top))
    # filled row by row so that the columns read (Im G, C⁺) and (frame, optical theorem)
    order = [1, 3, 2, 4]
    axislegend(ax, [[LineElement(color=series3[i][3], linewidth=1.6), marker_elem(series3[i][4], series3[i][3]; markersize=5.2)]
                    for i in order], [series3[i][1] for i in order];
               position=:cb, nbanks=2, framevisible=false, labelsize=6.5, colgap=4, rowgap=0,
               patchsize=(14, 7), patchlabelgap=3)
    tag!(ax, "(c)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V11_inputs(), V11_results())
end
