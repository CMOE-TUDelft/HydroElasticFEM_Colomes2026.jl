"""
Tests of infinite_plate_2D_bare_host (src/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/infinite_plate_2D_bare_host.jl),
the configuration-A problem shared by infinite_plate_2D_single_resonator, infinite_plate_2D_finite_array, periodic_supercell_2D_spacing_law, periodic_supercell_2D_fluid_dilution and finite_plate_2D_asymmetric_absorption: the wave fit on
synthetic fields, the layout and mesh rules and record naming.
"""

using Test
using HydroElasticFEM_Colomes2026.References
using HydroElasticFEM_Colomes2026.InfinitePlate2DBareHost

@testset "infinite_plate_2D_bare_host: wave fit on a synthetic field" begin
    p = InfinitePlate2DBareHostParams()
    h, ω = InfinitePlate2DBareHost.host(p), 10.0
    roots = host_roots(h, ω; n_evanescent=20)
    kp = real(roots[1])
    xa, xb, xr = 3.0, 12.0, 1.5
    Ap, Am = 0.7 - 0.2im, 0.1 + 0.3im
    field(x; k=kp) = Ap * exp(im * k * (x - xr)) + Am * exp(-im * k * (x - xr)) +
                     0.02exp(im * roots[4] * (x - xa)) + 0.01im * exp(im * roots[4] * (xb - x)) +
                     0.05exp(im * roots[2] * (x - xa)) + 0.03exp(im * roots[3] * (xb - x))
    xs = range(xa, xb; length=300)
    fit = InfinitePlate2DBareHost.fit_waves(xs, field.(xs), roots; x_ref=xr, n_modes=6, k=kp)
    @test fit.Aplus ≈ Ap rtol = 1e-10
    @test fit.Aminus ≈ Am rtol = 1e-10
    kh = 0.997kp                                   # a discrete wavenumber is recovered
    fitk = InfinitePlate2DBareHost.fit_waves(xs, field.(xs; k=kh), roots; x_ref=xr, n_modes=6)
    @test fitk.k ≈ kh rtol = 1e-9
    @test fitk.Aplus ≈ Ap rtol = 1e-7
end

@testset "infinite_plate_2D_bare_host: layout, mesh and record naming" begin
    p = InfinitePlate2DBareHostParams(elements_per_wavelength=40)
    lay = InfinitePlate2DBareHost.layout(p)
    h = InfinitePlate2DBareHost.host(p)
    @test lay.x_s - lay.Ls >= p.gap_decays / kappa1(h, p.ω) - 1e-9      # evanescent buffer
    @test lay.buffer >= lay.λ - 1e-12
    n = lay.L / lay.λ - p.length_fraction                                  # off the cavity resonances
    @test isapprox(n, round(n); atol=1e-9)
    @test isapprox(lay.x_s / lay.he, round(lay.x_s / lay.he); atol=1e-9)   # source on a node
    vm = InfinitePlate2DBareHost.vertical_mesh(p, lay.he)
    r = vm.ratio
    @test 1 < r <= 1 + (p.max_ratio - 1) * p.ratio_elements / p.elements_per_wavelength
    @test p.H * (r - 1) / (r^vm.ny - 1) ≈ p.top_fraction * lay.he          # top cell
    # variable parameters name the record, fixed ones change the hash
    @test fixed_hash(p) == fixed_hash(InfinitePlate2DBareHostParams(elements_per_wavelength=80, ω=5.0, order=3, T_ρ=9.8))
    @test fixed_hash(p) != fixed_hash(InfinitePlate2DBareHostParams(elements_per_wavelength=40, H=20.0))
end
