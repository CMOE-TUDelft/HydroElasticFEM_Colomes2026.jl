using CSV
using DataFrames

module VerificationA
include("../scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_tables.jl")
end
module VerificationL
include("../scripts/S6_numerical_results/S6_1_verification/S6_1_2_periodic_supercell/S6_1_2_tables.jl")
end
module VerificationB
include("../scripts/S6_numerical_results/S6_1_verification/S6_1_3_free_plate/S6_1_3_tables.jl")
end
module Verification3D
include("../scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/S6_1_4_tables.jl")
end
module Finite3DStudy
include("../scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator.jl")
end
module Infinite3DStudy
include("../scripts/S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator.jl")
end

@testset "Verification CSV summaries" begin
    for (mod, id, tests) in ((VerificationA, "A", ["V1", "V2", "V3"]),
                             (VerificationL, "L", ["V4", "V5", "V6"]),
                             (VerificationB, "B", ["V7", "V8", "V9"]),
                             (Verification3D, "3D", ["V10", "V11"]))
        mktempdir() do dir
            @test mod.main(["--out", dir]) == 0
            inputs = CSV.read(joinpath(dir, "verif_$(id)_inputs.csv"), DataFrame; types=String)
            results = CSV.read(joinpath(dir, "verif_$(id)_results.csv"), DataFrame; types=String)
            @test names(inputs) == ["test", "parameter", "value"]
            @test names(results) == ["test", "quantity", "reference", "error", "observed_order"]
            @test Set(results.test) == Set(tests)
            @test all(t -> any(s -> startswith(s, t * " "), inputs.test), tests)
            @test all(!ismissing, results.observed_order)
            @test all(!occursin("As above", s) for s in results.reference)
            @test length(readdir(dir)) == 2
        end

    end
    @test_throws ErrorException VerificationA.inputs_summary(
        [(head="one", rows=["a" => "x"]), (head="two", rows=["b" => "y"])], [])
    @test VerificationA.E(-0.00123) == "-1.2e-03"
    @test VerificationA.pct(0.125) == "12%"
end

@testset "3D case-count CLI" begin
    root = dirname(@__DIR__)
    project = dirname(Base.active_project())
    for (mod, script) in (
        (Finite3DStudy, "scripts/S6_numerical_results/S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator.jl"),
        (Infinite3DStudy, "scripts/S6_numerical_results/S6_7_3D_plates/infinite_plate_3D_single_resonator.jl"),
    )
        output = read(`$(Base.julia_cmd()) --project=$project -O1 $(joinpath(root, script)) --case-count`, String)
        @test parse(Int, strip(output)) == length(mod.cases())
    end
end
