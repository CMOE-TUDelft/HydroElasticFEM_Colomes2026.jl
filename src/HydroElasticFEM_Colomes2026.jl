"""
Numerical tests of the paper "Locally resonant hydroelasticity: theory and
monolithic finite element formulation", built on HydroElasticFEM.jl.

Layout (see README.md): `src/` and `scripts/` follow the sections and
subsections of the paper, `S<sec>_<name>/S<sec>_<subsec>_<name>/`.

- `src/references.jl` — shared analytical references of the paper
  (Sections 3–4), no FE;
- `src/solvers.jl` — `Solvers.MetisLUSolver`, a Gridap `LinearSolver`
  (UMFPACK LU, METIS ordering) passed through `config.solver` for 3D runs;
- `src/S6_*/S6_*/Lx_y_<name>.jl` — one self-contained module per test: its
  parameter struct (fixed and variable parameters), the FE problem written with
  the HydroElasticFEM.jl API, and the observables of one case.

L1-7 (supplementary) and L3-3 (§6.7) are not included here: their scripts
include them directly (L1-7 needs `envs/resonator_field`).
"""
module HydroElasticFEM_Colomes2026

include("references.jl")
include("solvers.jl")                     # Gridap LinearSolver: UMFPACK LU with METIS ordering (3D runs)

const S6 = "S6_numerical_results"
# §6.1 Verification: configuration-A problem (shared), Woodbury, 3D helpers and point resonator
include(joinpath(S6, "S6_1_verification", "S6_1_1_infinite_plate", "L1_1_bare_host_dispersion.jl"))
# §6.2 Single resonator
include(joinpath(S6, "S6_2_single_resonator", "L1_3_single_line_resonator.jl"))     # L1-1 problem with a resonator
# §6.4 Finite arrays
include(joinpath(S6, "S6_4_finite_arrays", "L1_4_finite_array_foldy.jl"))           # L1-1 problem with N resonators
# §6.3 Line arrays (periodic supercells)
include(joinpath(S6, "S6_3_line_arrays", "L1_5_discrete_stop_band.jl"))             # reused by L1-6, L1-8
include(joinpath(S6, "S6_3_line_arrays", "L1_6_spacing_sweep.jl"))
include(joinpath(S6, "S6_3_line_arrays", "L1_8_fluid_dilution.jl"))
# §6.5 Finite structures (configuration B)
include(joinpath(S6, "S6_5_finite_structures", "L2_1_transfer_compliance.jl"))      # G_B columns (reused by L2-2 … L2-6)
include(joinpath(S6, "S6_1_verification", "S6_1_3_free_plate", "L2_2_woodbury.jl"))                      # L2-1 columns vs monolithic resonators
include(joinpath(S6, "S6_5_finite_structures", "L2_3_wet_resonance.jl"))
include(joinpath(S6, "S6_5_finite_structures", "L2_4_asymmetric_absorption.jl"))
include(joinpath(S6, "S6_5_finite_structures", "L2_5_finite_size_dilution.jl"))
# §6.6 Graded arrays
include(joinpath(S6, "S6_6_graded_arrays", "L2_6_graded_arrays.jl"))
# §6.1.4 Three-dimensional verification
include(joinpath(S6, "S6_1_verification", "S6_1_4_3D_plates", "L3_0_memory_sizing.jl"))                 # 3D mesh helpers used by L3-2
include(joinpath(S6, "S6_1_verification", "S6_1_4_3D_plates", "L3_2_point_resonator.jl"))

export References, Solvers, L1_1, L1_3, L1_4, L1_5, L1_6, L1_8, L2_1, L2_2, L2_3, L2_4, L2_5, L2_6, L3_0, L3_2

end
