#=
V1 — Single resonator on the infinite plate (§6.1.1 of the paper).
A resonator on a node or at an element midpoint, with c/c_crit ∈ {0, 1}.

Output                                        Produced here by
  Input table, column V1                      V1_inputs()
  Results table, the five V1 rows             V1_results()
  Convergence figure, panels (a), (b)         V1_panels!(fig), V1_legend()
Assembled by S6_1_1_tables.jl (tables) and S6_1_1_figure.jl (figure).

FE run (infinite_plate_2D_single_resonator, also the source of the single-resonator figure in §6.2):
  scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl
Data read: data/exp_pro/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/checks.csv, rates.csv, errors.csv

Run alone, to print its input and result summaries:
  julia --project scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/V1_infinite_plate_2D_single_resonator.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V1_ID = "infinite_plate_2D_single_resonator"

function V1_inputs()
    f3 = "infinite_plate_2D_single_resonator"
    return (head="V1 single resonator", rows=[
        "\$T_\\rho\$ (\\si{\\meter\\cubed\\per\\second\\squared})" => "\$0\$, \$9.8\$",
        "Resonators" => "one, \$m_{\\rho,r}=$(P(f3,"m_ρr"))~\\si{\\meter\\squared}\$, \$\\omega_r=$(P(f3,"ω_r"))\$",
        "Damping, attachment" => "\$c/c_{\\rm crit}\\in\\{0,1\\}\$ on a node; \$0\$ at an element midpoint",
        "\$\\omega\$ (\\si{\\radian\\per\\second})" => "\$\\widetilde\\omega_r\$ by secant in \$\\omega_r(1\\pm5/Q_{\\rm rad})\$",
        "Mesh, \$p=3\$" => "10, 20, 40 el./\$\\lambda_p(\\omega_r)\$",
    ])
end

function V1_results()
    id = V1_ID
    rates(col, snap) = dsel(id, "rates.csv", col, r -> isp3(r) && r["snap"] == snap)
    ω_node = cmax(id, r"^ω̃, finest mesh, .*node, p=3$")
    w_node = cmax(id, r"^width, finest mesh, .*node, p=3$")
    ω_mid = cmax(id, r"^ω̃, finest mesh, .*midelement, p=3$")
    return [
        ("V1", "Renormalised resonance \$\\widetilde\\omega_r\$, on a node", "single-resonator solution", E(ω_node), obs(ω_node, rates("rate_err_omega", "node"))),
        ("V1", "Half-power bandwidth, on a node", "single-resonator solution", E(w_node), obs(w_node, rates("rate_err_width", "node"))),
        ("V1", "\$\\widetilde\\omega_r\$, at an element midpoint", "single-resonator solution", E(ω_mid), obs(ω_mid, rates("rate_err_omega", "midelement"))),
        ("V1", "Total reflection \$|\\mathcal{R}(\\widetilde\\omega_r)+1|\$, lossless", "\$\\mathcal{R}=-1\$", E(cmax(id, r"^\|R\(ω̃\) \+ 1\|, finest mesh, .*p=3$")), "--"),
        ("V1", "Resonator response \$q/\\eta\$ at \$\\widetilde\\omega_r\$", "\$\\kappa/(\\kappa-\\omega^2m)\$", E(cmax(id, r"^q/η at ω̃, .*p=3$")), "--"),
    ]
end

# ─── Convergence figure, panels (a) and (b) (needs figures_common.jl) ──────

const V1_CASES = [  # (c/c_crit, snap, label, colour slot)
    (0.0, "node", raw"\text{node, }c=0", 1),
    (1.0, "node", raw"\text{node, }c=c_{\mathrm{crit}}", 2),
    (0.0, "midelement", raw"\text{element midpoint, }c=0", 3),
]
V1_colour(slot) = (C1, C2, C3)[slot]

function V1_ladder(df, col; T, c, snap, p)
    sel = df[(df.T_ρ .== T) .& (df.c_factor .== c) .& (df.snap .== snap) .& (df.order .== p), :]
    pts = sort(unique(collect(zip(Float64.(sel.elements_per_wavelength), Float64.(sel[!, col])))))
    return first.(pts), last.(pts)
end

"Panels (a) renormalised resonance and (b) half-power bandwidth, T_ρ = 0, in fig[1, 1:2]."
function V1_panels!(fig)
    r13 = filter(r -> r.n_omega == 0, readcsv(V1_ID, "errors.csv"))
    epw_ticks = ([10, 20, 40, 80], ["10", "20", "40", "80"])
    xlab = tex(raw"\text{elements per }\lambda_p(\omega_r)")
    for (j, col, ylab, t, ylo, ystep) in ((1, :err_omega, tex(raw"\text{error of }\tilde{\omega}_r"), "(a)", 1e-11, 2),
                                          (2, :err_width, "error of the bandwidth", "(b)", 3e-10, 1))
        ax = conv_axis(fig[1, j]; xlabel=xlab, ylabel=ylab, xticks=epw_ticks, ylims=(ylo, 3e-2), ystep)
        floorband!(ax, 1e-13, FLOOR)
        for (c, snap, _, slot) in V1_CASES, p in (2, 3)
            x, y = V1_ladder(r13, col; T=0.0, c, snap, p)
            series!(ax, x, y; color=V1_colour(slot), marker=MARKER[p], filled=p == 3)
        end
        x2, y2 = V1_ladder(r13, col; T=0.0, c=0.0, snap="node", p=2)
        slope!(ax, x2[1], y2[1] * 2.2, 2, x2[end])
        x3, y3 = V1_ladder(r13, col; T=0.0, c=0.0, snap="midelement", p=3)
        slope!(ax, x3[1], y3[1] * 2.2, 4, x3[end])
        tag!(ax, t)
        j == 1 && text!(ax, 10.5, 2e-7; text="floor", fontsize=8, color=MUTED, align=(:left, :center))
    end
end

"Legend entries of panels (a), (b): attachment and damping (colour), order p (marker)."
function V1_legend()
    elems = Any[[LineElement(color=V1_colour(slot), linewidth=2)] for (_, _, _, slot) in V1_CASES]
    labels = Any[tex(lab) for (_, _, lab, _) in V1_CASES]
    push!(elems, marker_elem(:circle, INK; filled=false), marker_elem(:rect, INK))
    push!(labels, tex(raw"p=2"), tex(raw"p=3"))
    return elems, labels
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V1_inputs(), V1_results())
end
