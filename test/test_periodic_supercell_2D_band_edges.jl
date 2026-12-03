"""
Tests of the periodic-supercell tests periodic_supercell_2D_band_edges, periodic_supercell_2D_spacing_law, periodic_supercell_2D_fluid_dilution (src/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_band_edges.jl,
src/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_spacing_law.jl, src/S6_numerical_results/S6_3_line_arrays/periodic_supercell_2D_fluid_dilution.jl and their scripts): the
new references (Bloch phase at given ω, bare branch, gap laws), the derived
geometry of periodic_supercell_2D_fluid_dilution, and a smoke run of each script into a temporary folder.
"""

using Test
import HydroElasticFEM_Colomes2026.PeriodicSupercell2DBandEdges
import HydroElasticFEM_Colomes2026.PeriodicSupercell2DSpacingLaw
import HydroElasticFEM_Colomes2026.PeriodicSupercell2DFluidDilution
using HydroElasticFEM_Colomes2026.References

const PERIODIC_SUPERCELL_2D_BAND_EDGES_SCRIPT = joinpath(@__DIR__, "..", "scripts", "S6_numerical_results", "S6_3_line_arrays", "periodic_supercell_2D_band_edges.jl")
const PERIODIC_SUPERCELL_2D_SPACING_LAW_SCRIPT = joinpath(@__DIR__, "..", "scripts", "S6_numerical_results", "S6_3_line_arrays", "periodic_supercell_2D_spacing_law.jl")
const PERIODIC_SUPERCELL_2D_FLUID_DILUTION_SCRIPT = joinpath(@__DIR__, "..", "scripts", "S6_numerical_results", "S6_3_line_arrays", "periodic_supercell_2D_fluid_dilution.jl")

@testset "periodic_supercell_2D_band_edges/6/8: references" begin
    h = HostSpec(m_ρ=0.01, C_ρ=0.49)
    r = resonator_from_frequency(0.01, 10.0)
    # Bloch phase at given ω is the inverse of the band at given q
    for qa in (0.4, 1.3, 2.5)
        for ω in bloch_roots_1d(h, r, qa, 1.0, range(8.0, 12.0; length=801))
            @test any(x -> isapprox(x, qa; atol=1e-6), bloch_qa_1d(h, r, 1.0, ω))
        end
    end
    @test isempty(bloch_qa_1d(h, r, 1.0, 9.8))                           # inside [ω_X, ω_Γ] = [9.646, 9.986]
    @test D0(h, π, bare_frequency(h, π)) ≈ 0 atol = 1e-9
    # gap laws against the lattice sums (test matrix §0.2b: within 2 % for ak_c/π ≲ 0.75)
    for a in (0.25, 0.5)
        ra = resonator_from_frequency(0.01a, 10.0)
        exact = (omega_gamma_1d(h, ra, a) - omega_X_1d(h, ra, a; ωmin=9.0, npts=4001)) / 10
        @test gap_asymptotic_1d(h, ra, a) ≈ exact rtol = 0.02
    end
    @test gap_a4_1d(h, resonator_from_frequency(0.0025, 10.0), 0.25) ≈ 7.6e-5 rtol = 0.05
end

@testset "periodic_supercell_2D_fluid_dilution: geometry at the crossing" begin
    p = PeriodicSupercell2DFluidDilution.PeriodicSupercell2DFluidDilutionParams(M=8, elements_per_wavelength=32)
    d = PeriodicSupercell2DFluidDilution.derived(p)
    @test 2π * p.j / (p.M * d.a) ≈ d.kc rtol = 1e-14
    @test d.cell.m_ρr ≈ p.loading * d.a
    @test d.cell.elements_per_cell == 4
    @test_throws ArgumentError PeriodicSupercell2DFluidDilution.derived(PeriodicSupercell2DFluidDilution.PeriodicSupercell2DFluidDilutionParams(M=16, elements_per_wavelength=24))
    @test PeriodicSupercell2DSpacingLaw.fixed_hash(PeriodicSupercell2DSpacingLaw.PeriodicSupercell2DSpacingLawParams(a=0.5)) == PeriodicSupercell2DSpacingLaw.fixed_hash(PeriodicSupercell2DSpacingLaw.PeriodicSupercell2DSpacingLawParams(a=1.0))
end

module PeriodicSupercell2DBandEdgesScriptSandbox
include(Main.PERIODIC_SUPERCELL_2D_BAND_EDGES_SCRIPT)
end
module PeriodicSupercell2DSpacingLawScriptSandbox
include(Main.PERIODIC_SUPERCELL_2D_SPACING_LAW_SCRIPT)
end
module PeriodicSupercell2DFluidDilutionScriptSandbox
include(Main.PERIODIC_SUPERCELL_2D_FLUID_DILUTION_SCRIPT)
end

@testset "periodic_supercell_2D_band_edges/6/8: script smoke runs" begin
    mktempdir() do tmp
        out = PeriodicSupercell2DBandEdgesScriptSandbox.main(; smoke=true, root=tmp)
        @test out.errors.err_X[1] < 1e-7                 # P3, 8 el./cell: ≈ 5e-9
        @test out.errors.err_gamma[1] < 1e-9
        @test isfile(joinpath(tmp, "plots", "S6_numerical_results", "S6_3_line_arrays", "periodic_supercell_2D_band_edges", "bands.pdf"))
        out = PeriodicSupercell2DSpacingLawScriptSandbox.main(; smoke=true, root=tmp)
        @test out.errors.err_gap[1] < 1e-3
        out = PeriodicSupercell2DFluidDilutionScriptSandbox.main(; smoke=true, root=tmp)
        @test out.errors.err_split[1] < 1e-4
        @test isfile(joinpath(tmp, "data", "exp_pro", "S6_numerical_results", "S6_3_line_arrays", "periodic_supercell_2D_fluid_dilution", "checks.csv"))
    end
end
