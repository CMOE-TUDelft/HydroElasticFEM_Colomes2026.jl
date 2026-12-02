"""
Numerical tests of the paper "Locally resonant hydroelasticity: theory and
monolithic finite element formulation", built on HydroElasticFEM.jl.

Layout (see README.md): `src/` and `scripts/` follow the sections and
subsections of the paper, `S<sec>_<name>/S<sec>_<subsec>_<name>/`.

- `src/references.jl` — shared analytical references of the paper
  (Sections 3–4), no FE;
- `src/solvers.jl` — `Solvers.MetisLUSolver`, a Gridap `LinearSolver`
  (UMFPACK LU, METIS ordering) passed through `config.solver` for 3D runs;
- `src/S6_*/S6_*/[S6_*/]<problem>_<dim>_<quantity>.jl` — one self-contained
  module per test (module name in CamelCase): its parameter struct (fixed and
  variable parameters), the FE problem written with the HydroElasticFEM.jl API,
  and the observables of one case.

`InfinitePlate2DHomogenisedResonators` (supplementary) and
`InfinitePlate3DSingleResonator` (§6.7) are not included here: their scripts
include them directly (the first needs `envs/resonator_field`).
"""
module HydroElasticFEM_Colomes2026

include("references.jl")
include("solvers.jl")                     # Gridap LinearSolver: UMFPACK LU with METIS ordering (3D runs)

const S6 = "S6_numerical_results"
# §6.1 Verification: configuration-A problem (shared), Woodbury, 3D helpers and point resonator
include(joinpath(S6, "S6_1_verification", "S6_1_1_infinite_plate", "infinite_plate_2D_bare_host.jl"))
# §6.2 Single resonator
include(joinpath(S6, "S6_2_single_resonator", "infinite_plate_2D_single_resonator.jl"))     # infinite_plate_2D_bare_host problem with a resonator
# §6.4 Finite arrays
include(joinpath(S6, "S6_4_finite_arrays", "infinite_plate_2D_finite_array.jl"))           # infinite_plate_2D_bare_host problem with N resonators
# §6.3 Line arrays (periodic supercells)
include(joinpath(S6, "S6_3_line_arrays", "periodic_supercell_2D_band_edges.jl"))             # reused by periodic_supercell_2D_spacing_law, periodic_supercell_2D_fluid_dilution
include(joinpath(S6, "S6_3_line_arrays", "periodic_supercell_2D_spacing_law.jl"))
include(joinpath(S6, "S6_3_line_arrays", "periodic_supercell_2D_fluid_dilution.jl"))
# §6.5 Finite structures (configuration B)
include(joinpath(S6, "S6_5_finite_structures", "finite_plate_2D_transfer_compliance.jl"))      # G_B columns (reused by finite_plate_2D_woodbury_update … finite_plate_2D_graded_arrays)
include(joinpath(S6, "S6_1_verification", "S6_1_3_free_plate", "finite_plate_2D_woodbury_update.jl"))                      # finite_plate_2D_transfer_compliance columns vs monolithic resonators
include(joinpath(S6, "S6_5_finite_structures", "finite_membrane_2D_wet_resonance.jl"))
include(joinpath(S6, "S6_5_finite_structures", "finite_plate_2D_asymmetric_absorption.jl"))
include(joinpath(S6, "S6_5_finite_structures", "finite_plate_2D_dilution_cutoff.jl"))
# §6.6 Graded arrays
include(joinpath(S6, "S6_6_graded_arrays", "finite_plate_2D_graded_arrays.jl"))
# §6.1.4 Three-dimensional verification
include(joinpath(S6, "S6_1_verification", "S6_1_4_3D_plates", "infinite_plate_3D_mesh_sizing.jl"))                 # 3D mesh helpers used by finite_plate_3D_point_resonator
include(joinpath(S6, "S6_1_verification", "S6_1_4_3D_plates", "finite_plate_3D_point_resonator.jl"))

export References, Solvers, InfinitePlate2DBareHost, InfinitePlate2DSingleResonator, InfinitePlate2DFiniteArray, PeriodicSupercell2DBandEdges, PeriodicSupercell2DSpacingLaw, PeriodicSupercell2DFluidDilution, FinitePlate2DTransferCompliance, FinitePlate2DWoodburyUpdate, FiniteMembrane2DWetResonance, FinitePlate2DAsymmetricAbsorption, FinitePlate2DDilutionCutoff, FinitePlate2DGradedArrays, InfinitePlate3DMeshSizing, FinitePlate3DPointResonator

end
