using Test
using AMDGPU

@testset "Array cleanup after tasks finish" begin
    expected = Float32.(1:64)
    for _ in 1:8
        a = fetch(@async ROCArray(expected))
        @test Array(a) == expected
        AMDGPU.unsafe_free!(a)
    end

    function abandoned_arrays(expected)
        arrays = [fetch(@async ROCArray(expected)) for _ in 1:8]
        @test all(a -> Array(a) == expected, arrays)
        return WeakRef.(arrays)
    end
    refs = abandoned_arrays(expected)
    before = Base.@atomic AMDGPU.alloc_stats.free_count
    GC.gc(true)
    AMDGPU.drain_retired()
    GC.gc(true)
    AMDGPU.drain_retired()
    @test all(ref -> ref.value === nothing, refs)
    @test (Base.@atomic AMDGPU.alloc_stats.free_count) >= before + length(refs)
    AMDGPU.synchronize()
end
