#=
V3 — Line arrays of N ∈ {1, 2, 5, 10, 20, 40} resonators against the Foldy
solution (§6.1.1 of Paper C).

Paper output                                  Produced here by
  Table tab:verif_A_in,  column V3              V3_inputs()
  Table tab:verif_A_res, the four V3 rows       V3_results()
  Figure fig:convergence, panel (c)             V3_panel!(fig)
Assembled by S6_1_1_tables.jl (tables) and S6_1_1_figure.jl (figure).

FE run (infinite_plate_2D_finite_array, also the source of Figures fig:fe_transmission and
fig:fe_decay in §6.4):
  scripts/S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array.jl
Data read: data/exp_pro/S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array/checks.csv, errors.csv

Run alone (Base Julia), to print its table cells:
  julia scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/V3_infinite_plate_2D_finite_array.jl
=#

isdefined(@__MODULE__, :_VERIF_TABLES_COMMON) || include(joinpath(@__DIR__, "..", "tables_common.jl"))

const V3_ID = "infinite_plate_2D_finite_array"

V3_inputs() = (head="V3 finite arrays", rows=[
    "\$T_\\rho\$ (\\si{\\meter\\cubed\\per\\second\\squared})" => "\$0\$, \$9.8\$",
    "Resonators" => "\$N\\in\\{1,2,5,10,20,40\\}\$, \$a=$(P("infinite_plate_2D_finite_array","a"))~\\si{\\meter}\$, \$m_{\\rho,r}=0.01~\\si{\\meter\\squared}\$, \$\\omega_r=10\$",
    "Damping, attachment" => "\$\\zeta\\in\\{0,0.05\\}\$; \$\\zeta=0.01\$ for \$N\\in\\{10,40\\}\$, \$T_\\rho=0\$",
    "\$\\omega\$ (\\si{\\radian\\per\\second})" => "41 in \$[8,12]\$ and 61 in \$[9.55,10.05]\$; 5 for the mesh study",
    "Mesh, \$p=3\$" => "4 el./cell (\$\\approx9\$/\$\\lambda_p\$); 4, 8, 16 for the mesh study",
])

function V3_results()
    id = V3_ID
    coarse = maximum(cmax(id, Regex("^max \\|" * q * "_h − " * q * "\\|, T=")) for q in ("R", "T", "𝒜"))
    return [
        ("V3", "\$\\mathcal{R}\$, \$\\mathcal{T}\$, \$\\mathcal{A}\$ over all frequencies, 4 el./cell (absolute)", "Foldy system~\\eqref{eq:foldy}", E(coarse), "--"),
        ("V3", "\$\\mathcal{T}\$, 16 el./cell (absolute)", "As above", E(cmax(id, r"^max \|T_h − T\|, finest mesh")), "--"),
        ("V3", "Power balance of the FE solution", "Identity~\\eqref{eq:energy_1d}", E(cmax(id, r"^FE power balance")), "--"),
        ("V3", "Decay rate in the stop band (\\si{\\per\\meter})", "Foldy system", E(cmax(id, r"^decay rate FE vs Foldy")), "--"),
    ]
end

# ─── Figure fig:convergence, panel (c) (needs figures_common.jl) ───────────────

"Panel (c): transmission of the N = 10 array, p = 3, maximum over the damping ratios, in fig[1, 3]."
function V3_panel!(fig)
    r14 = filter(r -> r.sweep == "check", readcsv(V3_ID, "errors.csv"))
    epw_ticks = ([10, 20, 40, 80], ["10", "20", "40", "80"])
    ax = conv_axis(fig[1, 3]; xlabel=tex(raw"\text{elements per }\lambda_p(\omega_r)"),
                   ylabel=tex(raw"\text{error of }\mathcal{T}\text{ (absolute)}"), xticks=epw_ticks, ylims=(1e-8, 3e-3))
    floorband!(ax, 1e-13, FLOOR)
    for (T, mk) in ((0.0, :rect), (9.8, :diamond))
        sel = r14[r14.T_ρ .== T, :]
        epc = sort(unique(Float64.(sel.elements_per_cell)))
        err = [maximum(sel.err_T[sel.elements_per_cell .== n]) for n in epc]
        series!(ax, epc .* EPC_TO_EPW[T], err; color=INK, marker=mk, label=T == 0 ? tex(raw"T_\rho=0") : tex(raw"T_\rho=9.8"))
    end
    slope!(ax, 4 * EPC_TO_EPW[0.0], 5e-5 * 2.2, 4, 16 * EPC_TO_EPW[0.0])
    tag!(ax, "(c)")
    axislegend(ax; position=:lb, framevisible=false, labelsize=7.5, rowgap=0, patchsize=(18, 8), merge=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    show_test(V3_inputs(), V3_results())
end
