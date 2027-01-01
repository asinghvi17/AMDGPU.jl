# Kernels of `juliac --trim` programs are compiled without a device during the build.
# Unlike PTX, a code object only runs on the architecture it was compiled for.
const PREBUILT_BITCODE = Preferences.@load_preference("prebuilt_bitcode", false)
function prebuilt_bitcode()
    value = PREBUILT_BITCODE
    value isa Bool || throw(ArgumentError("`prebuilt_bitcode` must be a boolean"))
    return value
end

function prebuilt_archs(;
    archs = Preferences.load_preference(AMDGPU, "prebuilt_arch", nothing),
)
    prebuilt_bitcode() && archs === nothing && return String[]
    archs isa Vector && (!isempty(archs) || prebuilt_bitcode()) && all(x -> x isa String, archs) ||
        throw(ArgumentError("set AMDGPU's `prebuilt_arch` preference to a nonempty list, such as [\"gfx942\"]"))
    for arch in archs
        parts = split(arch, ':')
        occursin(r"^gfx[0-9a-f]+$", first(parts)) ||
            throw(ArgumentError("invalid prebuilt architecture: $arch"))
        features = parts[2:end]
        all(x -> x in ("sramecc+", "sramecc-", "xnack+", "xnack-"), features) &&
            length(unique(x[1:end-1] for x in features)) == length(features) ||
            throw(ArgumentError("invalid or repeated target features in $arch"))
        prebuilt_wavefrontsize64(first(parts))
    end
    return String[archs...]
end

function prebuilt_wavefrontsize64(arch::AbstractString)
    any(prefix -> startswith(arch, prefix), ("gfx6", "gfx7", "gfx8", "gfx9")) && return true
    any(prefix -> startswith(arch, prefix), ("gfx10", "gfx11", "gfx12")) && return false
    throw(ArgumentError("unknown wavefront size for $arch"))
end

# Unspecified features are wildcards; explicit features must also be reported by the
# device, with the same sign. Feature order is irrelevant, and the ISA must match exactly.
function prebuilt_arch_matches(image::String, device::String)
    required = split(image, ':')
    available = split(device, ':')
    first(required) == first(available) || return false
    return all(feature -> feature in @view(available[2:end]), @view(required[2:end]))
end

const PREBUILT_OPTIONS = (;
    wavefrontsize64=Bool, unsafe_fp_atomics=Bool, atomic_memory_assumptions=Bool,
    maxthreads=Union{Nothing,Int,Dims}, minthreads=Nothing, waves_per_eu=Nothing,
    name=Nothing, kernel=Bool)

function prebuilt_maxthreads(;
    value = Preferences.load_preference(AMDGPU, "prebuilt_maxthreads", nothing),
)
    value === nothing && return nothing
    value isa Int && !(value isa Bool) && value > 0 ||
        throw(ArgumentError("invalid `prebuilt_maxthreads` preference $(repr(value)): expected a positive integer"))
    return value
end

struct PrebuiltKernel
    arch::String
    wavefrontsize64::Bool
    unsafe_fp_atomics::Bool
    atomic_memory_assumptions::Bool
    maxthreads::Union{Nothing,Int}
    obj::Vector{UInt8}
    entry::String
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    functions::Vector{Tuple{HIP.HIPDevice,HIP.HIPFunction}}
end

GPUCompiler.prebuilt_type(::Type{<:KernelLinker}) =
    prebuilt_bitcode() ? PrebuiltImages : Vector{PrebuiltKernel}

# Explicit hostcall arguments and captures don't use the global hostcall markers.
function prebuilt_uses_hostcall(@nospecialize(T), seen=Set{Any}())
    T isa Type || return false
    T <: Device.HostCall && return true
    T isa Union && return any(t -> prebuilt_uses_hostcall(t, seen), Base.uniontypes(T))
    T isa DataType && isconcretetype(T) || return false
    T in seen && return false
    push!(seen, T)
    return any(t -> prebuilt_uses_hostcall(t, seen), fieldtypes(T))
end

function GPUCompiler.prebuild(::Type{<:KernelLinker}, ft::Type, tt::Type,
    ::Type{Tuple{HIP.HIPDevice,NamedTuple{names,types}}},
) where {names,types}
    archs = prebuilt_archs()
    maxthreads = prebuilt_maxthreads()
    for (name, T) in zip(names, fieldtypes(types))
        T <: get(PREBUILT_OPTIONS, name, Union{}) ||
            throw(ArgumentError("trimmed programs don't support the compiler option `$name::$T`"))
    end
    (prebuilt_uses_hostcall(ft) || prebuilt_uses_hostcall(tt)) &&
        throw(ArgumentError("trimmed programs don't support HostCall arguments or captures"))
    variants = [(;)]
    for name in (:wavefrontsize64, :unsafe_fp_atomics, :atomic_memory_assumptions)
        name in names || continue
        variants = [merge(kw, NamedTuple{(name,)}((value,))) for kw in variants
                                                             for value in (false, true)]
    end
    native = PrebuiltKernel[prebuild_variant(ft, tt, arch; maxthreads, kw...) for arch in archs
                                                               for kw in variants]
    prebuilt_bitcode() || return native
    # Fallback uses the device default wave size, so do not duplicate neutral IR for it.
    options = unique([(; unsafe_fp_atomics=get(kw, :unsafe_fp_atomics, true),
                         atomic_memory_assumptions=get(kw, :atomic_memory_assumptions, true))
                      for kw in variants])
    return PrebuiltImages(native, [cached_prebuild_bitcode(ft, tt; maxthreads, kw...) for kw in options])
end

function prebuild_variant(ft::Type, tt::Type, arch::String;
    wavefrontsize64::Bool=prebuilt_wavefrontsize64(first(split(arch, ':'))),
    unsafe_fp_atomics::Bool=true, atomic_memory_assumptions::Bool=true,
    maxthreads::Union{Nothing,Int}=nothing,
)
    parts = split(arch, ':')
    features = String[(last(p) == '+' ? "+" : "-") * p[1:end-1] for p in parts[2:end]]
    append!(features, wavefrontsize64 ? ["-wavefrontsize32", "+wavefrontsize64"] :
                                      ["+wavefrontsize32", "-wavefrontsize64"])
    target = GCNCompilerTarget(; dev_isa=String(first(parts)), features=join(features, ','), maxthreads)
    params = HIPCompilerParams(wavefrontsize64, unsafe_fp_atomics, atomic_memory_assumptions)
    config = CompilerConfig(target, params; always_inline=true)
    res = hipcompile(CompilerJob(methodinstance(ft, tt), config))
    isempty(res.global_hostcalls) ||
        throw(ArgumentError("trimmed programs don't support kernels requiring hostcalls: $(res.global_hostcalls)"))
    return PrebuiltKernel(arch, wavefrontsize64, unsafe_fp_atomics, atomic_memory_assumptions, maxthreads,
                         res.obj, res.entry, res.relocations, res.exception_sites, [])
end

function GPUCompiler.load_prebuilt(variants::Vector{PrebuiltKernel},
    (dev, kw)::Tuple{HIP.HIPDevice,NamedTuple},
)
    get(kw, :kernel, true) || throw(ArgumentError("trimmed programs require `kernel=true`"))
    selected = select_native(variants, dev, kw)
    selected === nothing &&
        throw(ArgumentError("no prebuilt kernel matches device $(HIP.gcn_arch(dev)) and its compiler options; rebuild with a matching `prebuilt_arch` preference"))
    check_prebuilt_bound(selected.maxthreads, kw)
    return load_variant(selected, dev)
end

function select_native(variants::Vector{PrebuiltKernel}, dev::HIP.HIPDevice, kw::NamedTuple)
    selected = nothing
    specificity = -1
    for image in variants
        prebuilt_arch_matches(image.arch, HIP.gcn_arch(dev)) || continue
        get(kw, :wavefrontsize64, HIP.wavefrontsize(dev) == 64) == image.wavefrontsize64 || continue
        get(kw, :unsafe_fp_atomics, true) == image.unsafe_fp_atomics || continue
        get(kw, :atomic_memory_assumptions, true) == image.atomic_memory_assumptions || continue
        score = count(==(':'), image.arch)
        score > specificity || continue
        selected, specificity = image, score
    end
    return selected
end

function check_prebuilt_bound(bound::Union{Nothing,Int}, kw::NamedTuple)
    requested = get(kw, :maxthreads, nothing)
    if bound !== nothing
        requested === nothing && throw(ArgumentError("this kernel was compiled with `prebuilt_maxthreads=$bound`; pass `maxthreads` or rebuild without this preference"))
        threads = requested isa Tuple ? prod(requested) : requested
        0 < threads <= bound || throw(ArgumentError("requested `maxthreads=$requested` exceeds the compiled `prebuilt_maxthreads=$bound`; change the preference and rebuild"))
    end
    return nothing
end

function load_variant(image::PrebuiltKernel, dev::HIP.HIPDevice)
    Base.@lock hipfunction_lock begin
        for (cached_dev, fun) in image.functions
            cached_dev == dev && return fun
        end
        fun = hiplink(image.obj, image.entry, Symbol[], image.relocations,
                      image.exception_sites, Val(false))
        push!(image.functions, (dev, fun))
        return fun
    end
end
