using Test

include("test_references.jl")   # shared analytical references
include("test_verification_summaries.jl")
include("test_solvers.jl")      # MetisLUSolver vs LUSolver (2D, 3D), multi-RHS
include("test_infinite_plate_2D_bare_host.jl")         # infinite_plate_2D_bare_host configuration-A problem (bare host)
include("test_infinite_plate_2D_single_resonator.jl")         # infinite_plate_2D_single_resonator single line resonator
include("test_periodic_supercell_2D_band_edges.jl")         # periodic_supercell_2D_band_edges, periodic_supercell_2D_spacing_law, periodic_supercell_2D_fluid_dilution periodic supercells
