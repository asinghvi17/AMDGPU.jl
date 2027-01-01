function convert_ints!(y, x)
    i = workitemIdx().x
    @inbounds y[i] = Int32(x[i])
    return
end

Base.@ccallable function check_conversion()::Cint
    x = ROCArray(Int64.(1:64)); y = ROCArray(zeros(Int32,64))
    @roc groupsize=64 gridsize=1 convert_ints!(y,x)
    AMDGPU.synchronize()
    Array(y) == Int32.(1:64) || return 1
    bad = Int64[1,2,3,2^40]
    xbad = ROCArray(bad); ybad = ROCArray(zeros(Int32,4))
    caught = false
    try
        @roc groupsize=4 gridsize=1 convert_ints!(ybad,xbad)
        AMDGPU.synchronize()
    catch err
        err isa AMDGPU.KernelException || rethrow()
        showerror(Core.stderr,err); println(Core.stderr)
        site=err.site
        caught=site !== nothing && site.name=="InexactError"
    end
    caught || return 2
    check_increment()==0 || return 3
    println(Core.stdout,"Int64 to Int32, InexactError and recovery: PASS")
    return 0
end

function wave_reduce!(out)
    i=workitemIdx().x
    @inbounds out[i]=AMDGPU.Device.wfred(+,Cint(i))
    return
end

Base.@ccallable function check_wfred()::Cint
    a=ROCArray(zeros(Int32,64))
    @roc groupsize=64 gridsize=1 wave_reduce!(a)
    AMDGPU.synchronize()
    ws=AMDGPU.HIP.wavefrontsize(AMDGPU.device())
    expected=[Int32(sum(((i-1)÷ws)*ws+1:((i-1)÷ws+1)*ws)) for i in 1:64]
    Array(a)==expected || return 1
    println(Core.stdout,"Default-wave wfred: PASS")
    return 0
end

Base.@ccallable function check_nondefault_wave()::Cint
    a=ROCArray(zeros(Int32,64))
    try
        @roc groupsize=64 gridsize=1 wavefrontsize64=true wave_reduce!(a)
        AMDGPU.synchronize()
    catch err
        if err isa ArgumentError && err.msg isa String
            message=err.msg::String
            if occursin("wavefrontsize64",message) && occursin("prebuilt_arch",message)
                println(Core.stdout,"Non-default wave refused: ",message)
                return 0
            end
        end
        rethrow()
    end
    all(==(Int32(2080)),Array(a)) || return 1
    println(Core.stdout,"Non-default wave uses matching machine code: PASS")
    return 0
end

# A live Julia-symbol address is returned as bits, never dereferenced on the GPU.
# Unlike a dead exception slot, this value must be patched for every host process.
function live_relocation!(out)
    @inbounds out[1]=UInt(pointer_from_objref(:amdgpu_live_relocation_r2))
    return
end
Base.@ccallable function check_live_relocation()::Cint
    a=ROCArray(zeros(UInt,1))
    @roc groupsize=1 gridsize=1 live_relocation!(a)
    AMDGPU.synchronize()
    expected=UInt(pointer_from_objref(:amdgpu_live_relocation_r2))
    Array(a)==[expected] || return 1
    println(Core.stdout,"Live relocation address matches this process: PASS")
    return 0
end

struct ReviewParameters
    scale::Int32
    offset::UInt8
    enabled::Bool
end
function struct_kernel!(out,x,p::ReviewParameters)
    i=workitemIdx().x
    @inbounds out[i]=p.enabled ? p.scale*x[i]+Int32(p.offset) : -x[i]
    return
end
Base.@ccallable function check_struct()::Cint
    x=ROCArray(Int32.(1:64)); out=similar(x)
    @roc groupsize=64 gridsize=1 struct_kernel!(out,x,ReviewParameters(3,0x07,true))
    AMDGPU.synchronize()
    Array(out)==Int32.(3 .* (1:64) .+ 7) || return 1
    println(Core.stdout,"Struct argument: PASS")
    return 0
end

function bytes_kernel!(bytes,flags)
    i=workitemIdx().x
    @inbounds begin
        bytes[i]=flags[i] ? xor(bytes[i],0xa5) : bytes[i]+0x01
        flags[i]=iseven(bytes[i])
    end
    return
end
Base.@ccallable function check_bytes()::Cint
    h=UInt8.(0:63); flags=Bool[isodd(i) for i in 1:64]
    b=ROCArray(h); f=ROCArray(flags)
    @roc groupsize=64 gridsize=1 bytes_kernel!(b,f)
    AMDGPU.synchronize()
    expected=[flags[i] ? xor(h[i],0xa5) : h[i]+0x01 for i in 1:64]
    Array(b)==expected && Array(f)==iseven.(expected) || return 1
    println(Core.stdout,"Bool and UInt8 arrays: PASS")
    return 0
end

function integer_division!(out,x)
    i=workitemIdx().x
    @inbounds out[i]=div(x[i],Int64(7))+rem(x[i],Int64(7))
    return
end
Base.@ccallable function check_integer_division()::Cint
    h=Int64.(1:64) .* 31 .- 500
    x=ROCArray(h); y=similar(x)
    @roc groupsize=64 gridsize=1 integer_division!(y,x)
    AMDGPU.synchronize()
    Array(y)==div.(h,7).+rem.(h,7) || return 1
    println(Core.stdout,"Integer division/remainder: PASS")
    return 0
end

Base.@ccallable function check_closure()::Cint
    a=ROCArray(Int32.(1:64)); b=ROCArray(fill(Int32(7),64)); c=similar(a)
    f=() -> begin
        i=workitemIdx().x
        @inbounds c[i]=a[i]+2*b[i]
        return
    end
    @roc groupsize=64 gridsize=1 f()
    AMDGPU.synchronize()
    Array(c)==Int32.(15:78) || return 1
    println(Core.stdout,"Closure over three arrays: PASS")
    return 0
end

# Ordinary comparison only: the pinned GPUArraysCore/AcceleratedKernels path
# currently fails native trim verification (24 errors), before any fallback load.
function check_mapreduce()::Cint
    a=ROCArray(Float32.(1:256))
    value=mapreduce(identity,+,a)
    AMDGPU.synchronize()
    value==32896f0 || return 1
    println(Core.stdout,"mapreduce(+): PASS")
    return 0
end

function narrow_atomic!(x,previous)
    i=workitemIdx().x
    old=AMDGPU.@atomic x[1] += UInt8(1)
    @inbounds previous[i]=old
    return
end
Base.@ccallable function check_narrow_atomic()::Cint
    x=ROCArray(zeros(UInt8,1)); previous=ROCArray(zeros(UInt8,64))
    @roc groupsize=64 gridsize=1 narrow_atomic!(x,previous)
    AMDGPU.synchronize()
    Array(x)==UInt8[64] && sort!(Array(previous))==UInt8.(1:64) || return 1
    println(Core.stdout,"Live UInt8 atomic results: PASS")
    return 0
end
