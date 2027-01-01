# Additional kernels exercise the same public launch path in normal and trimmed Julia.
function atomic_sum!(a)
    AMDGPU.@atomic a[1] += one(eltype(a))
    return
end

function maths!(a, s, e, p)
    i = workitemIdx().x
    @inbounds begin
        x = a[i]
        s[i] = sin(x)
        e[i] = exp(x)
        p[i] = x ^ oftype(x, 1.7)
    end
    return
end

function local_reverse!(a)
    i = workitemIdx().x
    shared = AMDGPU.@ROCStaticLocalArray(Float32, 256)
    @inbounds shared[i] = a[i]
    AMDGPU.Device.sync_workgroup()
    @inbounds a[i] = shared[257-i]
    return
end

function wave_size!(a)
    @inbounds a[workitemIdx().x] = AMDGPU.Device.wavefrontsize()
    return
end

function check_maths(::Type{T}) where T
    x = T.(1:256) ./ T(64)
    a = ROCArray(x)
    s, e, p = similar(a), similar(a), similar(a)
    @roc groupsize=256 gridsize=1 maths!(a, s, e, p)
    AMDGPU.synchronize()
    hs, he, hp = Array(s), Array(e), Array(p)
    refs = (sin.(x), exp.(x), x .^ T(1.7))
    actual = (hs, he, hp)
    println(Core.stdout, "MATH ", T, " sums ", sum(hs), " ", sum(he), " ", sum(hp))
    tolerance = T === Float32 ? 2e-6 : 2e-14
    return all(isapprox(a, b; rtol=tolerance) for (a,b) in zip(actual, refs))
end

Base.@ccallable function check_probes()::Cint
    a = ROCArray(zeros(Float32, 1))
    @roc groupsize=256 gridsize=1 atomic_sum!(a)
    AMDGPU.synchronize()
    Array(a) == [256f0] || return 1
    b = ROCArray(Float32.(1:256))
    @roc groupsize=256 gridsize=1 local_reverse!(b)
    AMDGPU.synchronize()
    Array(b) == Float32.(256:-1:1) || return 2
    w = ROCArray(zeros(Int32, 256))
    @roc groupsize=256 gridsize=1 wave_size!(w)
    AMDGPU.synchronize()
    all(==(AMDGPU.HIP.wavefrontsize(AMDGPU.device())), Array(w)) || return 5
    check_maths(Float32) || return 3
    check_maths(Float64) || return 4
    println(Core.stdout, "Atomics, local memory/barrier and Float32/Float64 sin/exp/pow: PASS")
    return 0
end

function out_of_bounds!(a)
    a[length(a)+1] = 1f0
    return
end

Base.@ccallable function check_kernel_error()::Cint
    a = ROCArray(zeros(Float32, 1))
    caught = false
    try
        @roc groupsize=1 gridsize=1 out_of_bounds!(a)
        AMDGPU.synchronize()
    catch err
        err isa AMDGPU.KernelException || rethrow()
        showerror(Core.stderr, err)
        println(Core.stderr)
        site = err.site
        caught = site !== nothing && site.name == "BoundsError"
    end
    caught || return 1
    result = check_increment()
    println(Core.stdout, "Kernel BoundsError caught; next launch result: ", result)
    return result
end

function saxpy!(a, b)
    i = (workgroupIdx().x-1) * AMDGPU.workgroupDim().x + workitemIdx().x
    @inbounds b[i] = 3f0 * a[i] + b[i]
    return
end

function heavy!(a, b)
    i = (workgroupIdx().x-1) * AMDGPU.workgroupDim().x + workitemIdx().x
    @inbounds x = a[i]
    for _ in 1:32
        x = sin(x) + 0.1f0 * exp(-x)
    end
    @inbounds b[i] = x
    return
end

Base.@ccallable function check_load_time()::Cint
    a = ROCArray(Float32.(1:64))
    start = time_ns()
    @roc groupsize=64 gridsize=1 maxthreads=64 increment!(a)
    AMDGPU.synchronize()
    seconds = (time_ns()-start)/1e9
    println(Core.stdout, "FIRST_KERNEL_SECONDS ", seconds)
    return Array(a) == Float32.(2:65) ? 0 : 1
end

Base.@ccallable function check_speed()::Cint
    n = 2^24
    a, b = ROCArray(fill(0.25f0, n)), ROCArray(fill(2f0, n))
    @roc groupsize=256 gridsize=n÷256 saxpy!(a, b)
    AMDGPU.synchronize()
    all(==(2.75f0), Array(b)) || return 1
    @roc groupsize=256 gridsize=n÷256 heavy!(a, b)
    AMDGPU.synchronize()
    ref = 0.25f0
    for _ in 1:32
        ref = sin(ref) + 0.1f0 * exp(-ref)
    end
    for x in Array(b)
        isapprox(x, ref; rtol=2e-6) || return 2
    end
    saxpy_times, heavy_times = Float64[], Float64[]
    for _ in 1:20
        push!(saxpy_times, AMDGPU.@elapsed @roc groupsize=256 gridsize=n÷256 saxpy!(a,b))
        push!(heavy_times, AMDGPU.@elapsed @roc groupsize=256 gridsize=n÷256 heavy!(a,b))
    end
    sort!(saxpy_times); sort!(heavy_times)
    println(Core.stdout, "GPU_SECONDS saxpy ", (saxpy_times[10]+saxpy_times[11])/2,
            " heavy ", (heavy_times[10]+heavy_times[11])/2, " n ", n)
    return 0
end
