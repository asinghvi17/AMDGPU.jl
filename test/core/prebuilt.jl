using Test
using AMDGPU

@testset "Prebuilt architecture matching" begin
    if !isdefined(AMDGPU.Compiler, :prebuilt_arch_matches)
        @test_skip false
    else
        matches = AMDGPU.Compiler.prebuilt_arch_matches
        @test matches("gfx942", "gfx942:sramecc+:xnack-")
        @test matches("gfx942:xnack-:sramecc+", "gfx942:sramecc+:xnack-")
        @test matches("gfx942:sramecc+", "gfx942:sramecc+:xnack-")
        @test !matches("gfx942:xnack+", "gfx942:xnack-")
        @test !matches("gfx942:xnack-", "gfx942")
        @test !matches("gfx942", "gfx950")
        @test !matches("gfx942", "gfx9420")
    end
end
