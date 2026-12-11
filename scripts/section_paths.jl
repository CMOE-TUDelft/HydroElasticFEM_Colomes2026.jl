#=
section_paths.jl — where a test keeps its outputs. Included, not a module (Base Julia only).

plots/, data/sims/ and data/exp_pro/ mirror scripts/: the outputs of the test
`<name>` sit under the folder of scripts/ that holds `<name>.jl`, e.g.

  scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl
  data/sims/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/
  data/exp_pro/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/
  plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/

A script finds its own folder from where it sits (`relpath(@__DIR__, scripts/)`),
so a script moved later takes its outputs with it (move data/sims/ by hand: it is
not committed). A script that reads the outputs of another test uses
`test_datadir`, which looks up the folder of that test's script.
=#

# guarded: several included files may each include this one into the same module
if !isdefined(@__MODULE__, :test_datadir)
    const SECTION_SCRIPTS = @__DIR__

    "Folder of `<name>.jl`, relative to scripts/ (e.g. `S6_numerical_results/S6_3_line_arrays`)."
    function section_of(name::AbstractString)
        for (dir, _, files) in walkdir(SECTION_SCRIPTS)
            "$(name).jl" in files && return relpath(dir, SECTION_SCRIPTS)
        end
        error("no script $(name).jl under $(SECTION_SCRIPTS)")
    end

    "`<root>/data/<kind>/<section of name>/<name>`, kind = \"sims\" or \"exp_pro\"."
    test_datadir(root, kind::AbstractString, name::AbstractString) =
        joinpath(root, "data", kind, section_of(name), name)
end
