#=
V10 — Point resonator at the centre of a plate in a channel of width 2 m, cells
graded down to λ_p/128 next to the attachment, p = 2 (§6.1.4 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_3D_in,  column V10            V10_inputs()
  Table tab:verif_3D_res, the two V10 rows      V10_results()
  Figure fig:3D_convergence, panels (a), (b)    V10_panels!(fig)
Assembled by S6_1_4_tables.jl (tables) and S6_1_4_figure.jl (figure).

FE run (finite_plate_3D_point_resonator; its figure goes to the supplementary material):
  scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator.jl
Data read: data/exp_pro/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator/checks.csv, points.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/V10_finite_plate_3D_point_resonator.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V10_ID = "finite_plate_3D_point_resonator"

function V10_inputs()
    f2 = "finite_plate_3D_point_resonator"
    pts = table(V10_ID, "points.csv")
    lv = sort(unique([(r["level"], num(r["lambda_p"]) / num(r["hmin"])) for r in pts if num(r["C_over_g"]) == 0.05]))
    hmin = "\\lambda_p/$(round(Int, lv[1][2]))\$ (level 1) to \$\\lambda_p/$(round(Int, lv[end][2]))\$ (level $(length(lv)))"
    return (head="V10 point resonator", rows=[
        "Plate" => "\$m_\\rho=0.01\$, \$C_\\rho/g\\in\\{0.05,0.005,5\\times10^{-4}\\}\$",
        "Domain" => "channel \$W=2~\\si{\\meter}\$ (scaled with \$\\lambda_p\$ for the variants); damping zones \$4\\lambda_0\$, gaps \$\\lambda_0/2\$, plate \$4\\lambda_p\$ with free lateral edges",
        "Absorption" => "open-water damping zones",
        "Resonator" => "point, \$M_\\rho=$(P(f2,"M_ρ"))~\\si{\\meter\\cubed}\$, \$\\omega_r=$(P(f2,"ω_r"))\$, at the plate centre",
        "Forcing" => "incident wave (\$\\eta_0=$(P(f2,"η₀"))~\\si{\\meter}\$); unit point load",
        "\$\\omega\$" => "\$\\omega_r\$, \$0.9\\omega_r\$",
        "Order, penalty" => "\$p=2\$, \$\\gamma=$(P(f2,"γ"))\$",
        # far field: the `params` overrides of the finite_plate_3D_point_resonator script (`far_mesh=:nested`), not the
        # Params defaults.
        "Mesh" => "far field \$\\lambda_p/16\$, \$W/14\$ (plate), \$\\lambda_0/$(P(f2,"dx_open_over_λ0"))\$ (open water); the $(P(f2,"zone_far_cells")) far cells next to \$\\xvec_r\$ graded with ratio \$\\leq$(P(f2,"ratio"))\$ to \$h_{\\min}=$(hmin)",
        "Extraction" => "fit of the \$r^2\\ln r\$ term near \$\\xvec_r\$",
    ])
end

# The driving-point compliance and the attachment position are shown in panels (a), (b).
function V10_results()
    id = V10_ID
    return [
        ("V10", "Deflection at \$\\xvec_r\$ at \$\\omega_r\$, lossless resonator", "\$0\$", E(cmax(id, r"^B-P1 .* at node")), "--"),
        ("V10", "Coefficient of \$r^2\\ln r\$, \$C_\\rho=0.05g\$", "\$f/(8\\pi C_\\rho)\$, Remark~\\ref{rem:point}", pct(only(checks(id, r"^B-P5 .*\(S3.*C=0.05g$"))), "--"),
    ]
end

# ─── Figure fig:3D_convergence, panels (a) and (b) (needs figures_common.jl) ───

V10_stiffness() = [(0.05, C1, :circle, raw"C_\rho=0.05g"), (0.005, C2, :rect, raw"C_\rho=0.005g"),
                   (0.0005, C3, :utriangle, raw"C_\rho=0.0005g")]

V10_hticks(ns) = (1 ./ ns, ["1/$n" for n in ns])

"Grading levels of stiffness C/g, coarsest first."
V10_levels(pts, c) = sort(pts[pts.C_over_g .== c, :], :hmin; rev=true)

"""
Panels (a) change of the driving-point compliance G_h(x_r, x_r) between successive
grading levels, relative to the finest level, against h_min/λ_p of the finer level,
colour and marker = C_ρ/g, and (b) relative difference of |G_h| with the attachment
on a cell edge or in a cell interior from the attachment on a node, C_ρ = 0.05 g;
in fig[1, 1:2].
"""
function V10_panels!(fig)
    pts = readcsv(V10_ID, "points.csv")

    ax = conv_axis(fig[1, 1]; xlabel=tex(raw"h_{\min}/\lambda_p\text{ (finer level)}"),
                   ylabel=tex(raw"\text{change of }G_h(\mathbf{x}_r,\mathbf{x}_r)"), xticks=V10_hticks([32, 64, 128]), xreversed=true,
                   ylims=(3e-4, 3e-2))
    for (c, col, m, lab) in V10_stiffness()
        L = V10_levels(pts, c)
        g = complex.(L.re_G, L.im_G)
        x = L.hmin[2:end] ./ L.lambda_p[2:end]
        y = abs.(g[2:end] .- g[1:end-1]) ./ abs(g[end])
        series!(ax, x, y; color=col, marker=m, label=tex(lab))
    end
    slope!(ax, 1 / 32, 1.2e-2, 2, 1 / 128; sign=1, labelshift=0.92)
    axislegend(ax; position=:lb, framevisible=false, labelsize=7, rowgap=0, patchsize=(16, 8), merge=true)
    tag!(ax, "(a)")

    ax = conv_axis(fig[1, 2]; xlabel=tex(raw"h_{\min}/\lambda_p"), ylabel=tex(raw"\text{change of }|G_h|\text{ with the attachment}"),
                   xticks=V10_hticks([16, 32, 64, 128]), xreversed=true,
                   ylims=(3e-5, 1e-1))
    L = V10_levels(pts, 0.05)
    x = L.hmin ./ L.lambda_p
    for (col, colour, m, lab) in ((:abs_G_interior, INK, :rect, "cell interior"), (:abs_G_edge, MUTED, :diamond, "cell edge"))
        series!(ax, x, abs.(L[!, col] ./ L.abs_G .- 1); color=colour, marker=m, label=lab)
    end
    slope!(ax, 1 / 16, 4e-2, 2, 1 / 128; sign=1, labelshift=0.92)
    axislegend(ax; position=:lb, framevisible=false, labelsize=7, rowgap=0, patchsize=(16, 8), merge=true)
    tag!(ax, "(b)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V10_inputs(), V10_results())
end
