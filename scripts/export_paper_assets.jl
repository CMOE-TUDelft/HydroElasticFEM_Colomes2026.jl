#=
export_paper_assets.jl — map every figure and table of the paper to the script output
that produces it, and print the `cp` commands that update the Overleaf project.

The Overleaf project is read only for agents: this script never writes there. It
compares each source under plots/ with its copy in the Overleaf folder and prints a
`cp` command for every copy that differs or is missing. It also scans the Overleaf
.tex files and warns about any included figure or table that has no source here.

Usage (Base Julia only):
  julia scripts/export_paper_assets.jl [sections...] [--all] [--overleaf DIR]
    sections    section prefixes (S6_1, S6, SM); default: everything
    --all       print commands also for identical files
    --overleaf  Overleaf project folder (default below)
=#

const REPO = normpath(joinpath(@__DIR__, ".."))
const OVERLEAF_DEFAULT = "/Users/ocolomesgene/Library/CloudStorage/Dropbox/Aplicaciones/Overleaf/Locally_resonant_hydroelasticity"

# (paper section, producing script, source relative to the repo, destination relative to the Overleaf project)
const ASSETS = [
    ("S3_2", "S3_local_theory/S3_2_homogeneous/S3_2_homogeneous_figures.jl", "plots/S3_local_theory/S3_2_homogeneous/LRH_t0.png", "figures/LRH_t0.png"),
    ("S3_2", "S3_local_theory/S3_2_homogeneous/S3_2_homogeneous_figures.jl", "plots/S3_local_theory/S3_2_homogeneous/LRH_tpositive.png", "figures/LRH_tpositive.png"),
    ("S3_2", "S3_local_theory/S3_2_homogeneous/S3_2_homogeneous_figures.jl", "plots/S3_local_theory/S3_2_homogeneous/graded_dilution.png", "figures/graded_dilution.png"),
    ("S4_1", "S4_discrete_theory/S4_1_single_resonator/S4_1_single_resonator_figures.jl", "plots/S4_discrete_theory/S4_1_single_resonator/resonator_damping.png", "figures/resonator_damping.png"),
    ("S4_2", "S4_discrete_theory/S4_2_bloch_lattices/S4_2_lattice_figures.jl", "plots/S4_discrete_theory/S4_2_bloch_lattices/discrete_vs_homogenised_bands.png", "figures/discrete_vs_homogenised_bands.png"),
    ("S4_2", "S4_discrete_theory/S4_2_bloch_lattices/S4_2_lattice_figures.jl", "plots/S4_discrete_theory/S4_2_bloch_lattices/lattice_stopband.png", "figures/lattice_stopband.png"),
    # §6.1: per subsubsection, Tables tab:verif_<c>_in, tab:verif_<c>_res and one convergence figure
    # (which test script V*.jl gives which column, rows and panels: S6_1_verification/README.md)
    [(sec, "S6_numerical_results/S6_1_verification/$(dir)/$(sec)_tables.jl", "plots/S6_numerical_results/S6_1_verification/$(dir)/verif_$(c)_$(k).tex", "tables/verif_$(c)_$(k).tex")
     for (sec, dir, c) in (("S6_1_1", "S6_1_1_infinite_plate", "A"), ("S6_1_2", "S6_1_2_periodic_supercell", "L"),
                           ("S6_1_3", "S6_1_3_free_plate", "B"), ("S6_1_4", "S6_1_4_3D_plates", "3D"))
     for k in ("inputs", "results")]...,
    ("S6_1_1", "S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_figure.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/fig_resonator_convergence.pdf", "figures/fig_resonator_convergence.pdf"),
    ("S6_1_2", "S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_figure.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/fig_lattice_convergence.pdf", "figures/fig_lattice_convergence.pdf"),
    ("S6_1_3", "S6_numerical_results/S6_1_verification/S6_1_3_free_plate/S6_1_3_figure.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/fig_freeplate_convergence.pdf", "figures/fig_freeplate_convergence.pdf"),
    ("S6_1_4", "S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/S6_1_4_figure.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/fig_3D_convergence.pdf", "figures/fig_3D_convergence.pdf"),
    ("S6_2", "S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl", "plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/response_curves.png", "figures/infinite_plate_2D_single_resonator_response_curves.png"),
    ("S6_2", "S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_optimal_damping.jl", "plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_optimal_damping/zeta_opt.png", "figures/infinite_plate_2D_optimal_damping_zeta_opt.png"),
    ("S6_3", "S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_band_edges.jl", "plots/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_band_edges/bands.png", "figures/periodic_supercell_2D_band_edges_bands.png"),
    ("S6_3", "S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_spacing_law.jl", "plots/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_spacing_law/gap.png", "figures/periodic_supercell_2D_spacing_law_gap.png"),
    ("S6_3", "S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_fluid_dilution.jl", "plots/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_fluid_dilution/dilution.png", "figures/periodic_supercell_2D_fluid_dilution.png"),
    ("S6_4", "S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array.jl", "plots/S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array/transmission.png", "figures/infinite_plate_2D_finite_array_transmission.png"),
    ("S6_4", "S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array.jl", "plots/S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array/decay.png", "figures/infinite_plate_2D_finite_array_decay.png"),
    ("S6_5", "S6_numerical_results/S6_5_finite_structures/finite_plate_2D_transfer_compliance.jl", "plots/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_transfer_compliance/diagonal.png", "figures/finite_plate_2D_transfer_compliance_diagonal.png"),
    ("S6_5", "S6_numerical_results/S6_5_finite_structures/finite_membrane_2D_wet_resonance.jl", "plots/S6_numerical_results/S6_5_finite_structures/finite_membrane_2D_wet_resonance/resonance.png", "figures/finite_membrane_2D_wet_resonance.png"),
    ("S6_5", "S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption.jl", "plots/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption/bound.png", "figures/finite_plate_2D_asymmetric_absorption_bound.png"),
    ("S6_5", "S6_numerical_results/S6_5_finite_structures/finite_plate_2D_dilution_cutoff.jl", "plots/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_dilution_cutoff/splitting.png", "figures/finite_plate_2D_dilution_cutoff_splitting.png"),
    ("S6_6", "S6_numerical_results/S6_6_graded_arrays/finite_plate_2D_graded_arrays.jl", "plots/S6_numerical_results/S6_6_graded_arrays/finite_plate_2D_graded_arrays/footprint_wkb.png", "figures/finite_plate_2D_graded_arrays_footprint_wkb.png"),
    ("S6_7", "S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator.jl", "plots/S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator/single_resonator.png", "figures/infinite_plate_3D_single_resonator.png"),
    # Field figures (lead figure of each subsection 6.2–6.7)
    ("S6_2", "S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field.jl", "plots/S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field/field.pdf", "figures/infinite_plate_2D_single_resonator_field.pdf"),
    ("S6_3", "S6_numerical_results/field_figures/periodic_supercell_2D_bloch_modes_field.jl", "plots/S6_numerical_results/field_figures/periodic_supercell_2D_bloch_modes_field/field.pdf", "figures/periodic_supercell_2D_bloch_modes_field.pdf"),
    ("S6_4", "S6_numerical_results/field_figures/infinite_plate_2D_finite_array_field.jl", "plots/S6_numerical_results/field_figures/infinite_plate_2D_finite_array_field/field.pdf", "figures/infinite_plate_2D_finite_array_field.pdf"),
    ("S6_5", "S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field.jl", "plots/S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field/field.pdf", "figures/finite_plate_2D_asymmetric_absorption_field.pdf"),
    ("S6_6", "S6_numerical_results/field_figures/finite_plate_2D_graded_arrays_field.jl", "plots/S6_numerical_results/field_figures/finite_plate_2D_graded_arrays_field/field.pdf", "figures/finite_plate_2D_graded_arrays_field.pdf"),
    ("S6_7", "S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field.jl", "plots/S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field/field.pdf", "figures/infinite_plate_3D_single_resonator_field.pdf"),
    # Supplementary material
    ("SM", "S6_numerical_results/field_figures/animations.jl", "plots/S6_numerical_results/field_figures/infinite_plate_2D_single_resonator_field/anim.mp4", "supplementary/animations/infinite_plate_2D_single_resonator_field.mp4"),
    ("SM", "S6_numerical_results/field_figures/animations.jl", "plots/S6_numerical_results/field_figures/finite_plate_2D_asymmetric_absorption_field/anim.mp4", "supplementary/animations/finite_plate_2D_asymmetric_absorption_field.mp4"),
    ("SM", "S6_numerical_results/field_figures/animations.jl", "plots/S6_numerical_results/field_figures/infinite_plate_3D_single_resonator_field/anim.mp4", "supplementary/animations/infinite_plate_3D_single_resonator_field.mp4"),
    ("SM", "S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl", "plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/convergence_p2.png", "supplementary/figures/infinite_plate_2D_single_resonator_convergence_p2.png"),
    ("SM", "S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl", "plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/convergence_p3.png", "supplementary/figures/infinite_plate_2D_single_resonator_convergence_p3.png"),
    ("SM", "S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array.jl", "plots/S6_numerical_results/S6_4_finite_arrays/infinite_plate_2D_finite_array/transmission.png", "supplementary/figures/infinite_plate_2D_finite_array_transmission.png"),
    ("SM", "SM_supplementary/SM3_homogenised_field/infinite_plate_2D_homogenised_resonators.jl", "plots/SM_supplementary/SM3_homogenised_field/infinite_plate_2D_homogenised_resonators/bands_overlay.png", "supplementary/figures/infinite_plate_2D_homogenised_resonators_bands_overlay.png"),
    ("SM", "S6_numerical_results/S6_1_verification/S6_1_3_free_plate/finite_plate_2D_woodbury_update.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/finite_plate_2D_woodbury_update/woodbury.png", "supplementary/figures/finite_plate_2D_woodbury_update_woodbury.png"),
    ("SM", "S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption.jl", "plots/S6_numerical_results/S6_5_finite_structures/finite_plate_2D_asymmetric_absorption/absorption.png", "supplementary/figures/finite_plate_2D_asymmetric_absorption.png"),
    ("SM", "S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator.jl", "plots/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator/point_resonator.png", "supplementary/figures/finite_plate_3D_point_resonator.png"),
]

"Overleaf paths (relative to the project) of the figures and tables included by its .tex files."
function included(overleaf)
    found = Set{String}()
    for (dir, _, files) in walkdir(overleaf), f in files
        endswith(f, ".tex") || continue
        rel = relpath(dir, overleaf)
        src = join(filter(l -> !startswith(lstrip(l), "%"), readlines(joinpath(dir, f))), "\n")
        for m in eachmatch(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)
            push!(found, normpath(joinpath(rel, m.captures[1])))
        end
        for m in eachmatch(r"\\input\{(tables/[^}]+)\}", src)
            push!(found, normpath(joinpath(rel, endswith(m.captures[1], ".tex") ? m.captures[1] : m.captures[1] * ".tex")))
        end
    end
    return found
end

same_file(a, b) = isfile(a) && isfile(b) && read(a) == read(b)

function main(args)
    i = findfirst(==("--overleaf"), args)
    overleaf = i === nothing ? OVERLEAF_DEFAULT : args[i+1]
    all_cmds = "--all" in args
    wanted = filter(a -> !startswith(a, "--") && a != overleaf, args)

    if isdir(overleaf)
        inc = included(overleaf)
        mapped = Set(normpath(a[4]) for a in ASSETS)
        miss = sort(collect(setdiff(inc, mapped)))
        isempty(miss) || println("WARNING: included by the paper but without a source here: ", join(miss, ", "))
        unused = sort(collect(setdiff(mapped, inc)))
        isempty(unused) || println("NOTE: mapped here but not included by the paper: ", join(unused, ", "))
    else
        println("NOTE: Overleaf folder not found ($(overleaf)); listing sources only.")
    end

    cmds = String[]
    nmissing = 0
    for (sec, script, src, dst) in ASSETS
        isempty(wanted) || any(w -> startswith(sec, w), wanted) || continue
        s, d = joinpath(REPO, src), joinpath(overleaf, dst)
        if !isfile(s)
            println("MISSING   ", rpad(sec, 7), rpad(src, 48), " (run scripts/", script, ")")
            nmissing += 1
            continue
        end
        same = same_file(s, d)
        println(rpad(same ? "identical" : (isfile(d) ? "differs" : "new"), 10), rpad(sec, 7), rpad(src, 48), " → ", dst)
        (all_cmds || !same) && push!(cmds, "cp \"$(s)\" \"$(d)\"")
    end
    println()
    if isempty(cmds)
        println("Overleaf is up to date for the selection.")
    else
        println("# Commands to update the Overleaf project (run them yourself):")
        foreach(println, cmds)
    end
    return nmissing == 0 ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
