module TrimAMDGPU

using AMDGPU
using KernelAbstractions

function increment!(a)
    i = (workgroupIdx().x - 1) * AMDGPU.workgroupDim().x + workitemIdx().x
    if i <= length(a)
        @inbounds a[i] += 1.0f0
    end
    return
end

Base.@ccallable function check_increment()::Cint
    a = ROCArray(collect(Float32, 1:64))
    @roc groupsize=64 gridsize=64 maxthreads=64 increment!(a)
    AMDGPU.synchronize()
    return Array(a) == collect(Float32, 2:65) ? 0 : 1
end

@kernel function ka_increment!(a)
    i = @index(Global, Linear)
    @inbounds a[i] += 1.0f0
end

function check_ka()
    a = ROCArray(Float32.(1:64))
    ka_increment!(ROCBackend(), 64)(a; ndrange=64)
    AMDGPU.synchronize()
    return Array(a) == Float32.(2:65)
end

function check_broadcast()
    a = ROCArray(Float32.(1:64))
    a .= a .+ 2.0f0
    return Array(a) == Float32.(3:66)
end

triple(x) = 3.0f0 * x
function check_map()
    a = ROCArray(Float32.(1:64))
    map!(triple, a, a)
    return Array(a) == triple.(Float32.(1:64))
end

function check_queues()
    expected = Float32.(1:64)
    a, b = ROCArray(expected), ROCArray(expected)
    first, second = HIPStream(), HIPStream()
    @roc groupsize=64 gridsize=1 maxthreads=64 stream=first increment!(a)
    @roc groupsize=64 gridsize=1 maxthreads=64 stream=second increment!(b)
    AMDGPU.synchronize(first)
    AMDGPU.synchronize(second)
    return Array(a) == expected .+ 1 && Array(b) == expected .+ 1
end

function check_threads()
    results = fill(Cint(-1), 4)
    Threads.@threads for i in 1:4
        results[i] = check_increment()
    end
    return all(iszero, results)
end

Base.@ccallable runtime_threads()::Cint = Threads.nthreads()

Base.@ccallable function check_missing_bound()::Cint
    a = ROCArray(Float32.(1:64))
    try
        @roc groupsize=64 gridsize=1 maxthreads=nothing increment!(a)
    catch err
        if err isa ArgumentError && err.msg isa String && occursin("prebuilt_maxthreads", err.msg)
            println(Core.stderr, err.msg::String)
            return 0
        end
        rethrow()
    end
    return 1
end

Base.@ccallable function check_larger_bound()::Cint
    a = ROCArray(Float32.(1:64))
    try
        @roc groupsize=64 gridsize=1 maxthreads=128 increment!(a)
    catch err
        if err isa ArgumentError && err.msg isa String && occursin("prebuilt_maxthreads", err.msg)
            println(Core.stderr, err.msg::String)
            return 0
        end
        rethrow()
    end
    return 1
end

Base.@ccallable function check_matrix()::Cint
    println(Core.stderr, "Checking raw kernel")
    check_increment() == 0 || return 1
    println(Core.stderr, "Checking KernelAbstractions")
    check_ka() || return 2
    println(Core.stderr, "Checking broadcast")
    check_broadcast() || return 3
    println(Core.stderr, "Checking map!")
    check_map() || return 4
    println(Core.stderr, "Checking two queues")
    check_queues() || return 5
    println(Core.stderr, "Checking Julia threads")
    check_threads() || return 6
    println(Core.stderr, "Checking garbage collection")
    GC.gc(true)
    AMDGPU.drain_retired()
    return 0
end

include("probes.jl")
include("review_probes.jl")

end
