# Only the opt-in image contains bitcode. The default image type and stored native
# objects remain the original Vector{PrebuiltKernel}.
struct PrebuiltBitcode
    code::Vector{UInt8}
    entry::String
    unsafe_fp_atomics::Bool
    atomic_memory_assumptions::Bool
    maxthreads::Union{Nothing,Int}
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    functions::Vector{Tuple{HIP.HIPDevice,HIP.HIPFunction}}
end

struct PrebuiltImages
    native::Vector{PrebuiltKernel}
    bitcode::Vector{PrebuiltBitcode}
end

# Build-only cache: GPUCompiler's fresh prebuild_worker process owns its lifetime.
# Share across launch key types; world age avoids stale IR in manual/redefined use.
const prebuilt_bitcode_cache = Dict{Tuple{Type,Type,UInt,Bool,Bool,Union{Nothing,Int}},PrebuiltBitcode}()
const prebuilt_bitcode_cache_lock = ReentrantLock()
function cached_prebuild_bitcode(ft::Type, tt::Type; maxthreads::Union{Nothing,Int}=nothing,
                                unsafe_fp_atomics::Bool=true, atomic_memory_assumptions::Bool=true)
    Base.@lock prebuilt_bitcode_cache_lock begin
        key = (ft, tt, GPUCompiler.tls_world_age(), unsafe_fp_atomics, atomic_memory_assumptions, maxthreads)
        get!(prebuilt_bitcode_cache, key) do
            prebuild_bitcode(ft, tt; maxthreads, unsafe_fp_atomics, atomic_memory_assumptions)
        end
    end
end

function prebuild_bitcode(ft::Type, tt::Type; maxthreads::Union{Nothing,Int}=nothing,
                         unsafe_fp_atomics::Bool=true, atomic_memory_assumptions::Bool=true)
    target = GCNCompilerTarget(; dev_isa="", features="", maxthreads)
    params = BitcodeCompilerParams(false, unsafe_fp_atomics, atomic_memory_assumptions, 0)
    job = CompilerJob(methodinstance(ft, tt), CompilerConfig(target, params; always_inline=true))
    image = GPUCompiler.invoke_compiler(job) do job
        hostcalls = Symbol[]
        task_local_storage(:amdgpu_early_hostcalls, hostcalls) do
            GPUCompiler.compile(:llvm, job) do ir, meta
                # GPUCompiler has no public lowered-LLVM output; this internal entry
                # point prunes, lowers and freezes the patchable relocation manifest.
                GPUCompiler.prepare_execution!(job, ir, meta.relocations)
                append!(hostcalls, find_global_hostcalls(ir))
                isempty(hostcalls) || throw(ArgumentError("trimmed programs don't support kernels requiring hostcalls"))
                relocated = Set(rec.name for rec in meta.relocations.records)
                any(gv -> gv.externally_initialized && gv.name ∉ relocated, ir.globals) &&
                    throw(ArgumentError("prebuilt bitcode does not support unrelocated extinit globals"))
                for f in ir.functions, attr in collect(f.function_attributes)
                    attr isa StringAttribute || continue
                    name = LLVM.kind(attr)
                    (name in ("target-cpu", "target-features", "amdgpu-waves-per-eu") || startswith(name, "amdgpu-no-")) || continue
                    delete!(f.function_attributes, attr)
                end
                # finish_ir! annotated atomics after sync-scope lowering. These metadata
                # express the user's memory/denormal permissions, not GPU-specific lowering.
                PrebuiltBitcode(GPUCompiler.bitcode(ir), meta.entry.name, unsafe_fp_atomics,
                    atomic_memory_assumptions, maxthreads, meta.relocations, meta.exception_sites, [])
            end
        end
    end::PrebuiltBitcode
    return image
end

function GPUCompiler.load_prebuilt(images::PrebuiltImages,
                                  (dev, kw)::Tuple{HIP.HIPDevice,NamedTuple})
    get(kw, :kernel, true) || throw(ArgumentError("trimmed programs require `kernel=true`"))
    native = select_native(images.native, dev, kw)
    if native !== nothing
        return GPUCompiler.load_prebuilt(images.native, (dev, kw))
    end
    for image in images.bitcode
        get(kw, :unsafe_fp_atomics, true) == image.unsafe_fp_atomics || continue
        get(kw, :atomic_memory_assumptions, true) == image.atomic_memory_assumptions || continue
        check_prebuilt_bound(image.maxthreads, kw)
        default_wave64 = HIP.wavefrontsize(dev) == 64
        get(kw, :wavefrontsize64, default_wave64) == default_wave64 ||
            throw(ArgumentError("bitcode fallback requires `wavefrontsize64` to match the device default; use matching `prebuilt_arch` machine code for a non-default wave size"))
        Base.@lock hipfunction_lock begin
            for (cached_dev, fun) in image.functions
                cached_dev == dev && return fun
            end
            arch = HIP.gcn_arch(dev)
            obj = comgr_compile_bitcode(image.code, arch)
            fun = hiplink(obj, image.entry, Symbol[], image.relocations, image.exception_sites, Val(false))
            push!(image.functions, (dev, fun))
            return fun
        end
    end
    throw(ArgumentError("no prebuilt bitcode matches the requested compiler options"))
end

# Runtime code below deliberately uses no LLVM.jl or compiler objects. Handles are
# reference counted by COMGR; ownership is transferred only on successful return.
import AMDGPU: libamd_comgr

comgr_check(status::Cint, what::String) =
    status == 0 ? nothing : error("AMD COMGR $what failed (status $status)")

function comgr_set()
    set = Ref{UInt64}(0)
    comgr_check(ccall((:amd_comgr_create_data_set, libamd_comgr), Cint,
                     (Ref{UInt64},), set), "create data set")
    return set[]
end
comgr_destroy(set::UInt64) = ccall((:amd_comgr_destroy_data_set, libamd_comgr), Cint, (UInt64,), set)
comgr_release(data::UInt64) = ccall((:amd_comgr_release_data, libamd_comgr), Cint, (UInt64,), data)

function comgr_add_bitcode(set::UInt64, bytes::Vector{UInt8}, name::String)
    data = Ref{UInt64}(0)
    comgr_check(ccall((:amd_comgr_create_data, libamd_comgr), Cint,
                     (Cint,Ref{UInt64}), 6, data), "create bitcode")
    try
        comgr_check(ccall((:amd_comgr_set_data, libamd_comgr), Cint,
                         (UInt64,Csize_t,Ptr{UInt8}), data[], length(bytes), bytes), "set bitcode")
        comgr_check(ccall((:amd_comgr_set_data_name, libamd_comgr), Cint,
                         (UInt64,Cstring), data[], name), "name bitcode")
        comgr_check(ccall((:amd_comgr_data_set_add, libamd_comgr), Cint,
                         (UInt64,UInt64), set, data[]), "add bitcode")
    finally
        comgr_release(data[])
    end
    return
end

function comgr_bytes(data::UInt64)
    size = Ref{Csize_t}(0)
    comgr_check(ccall((:amd_comgr_get_data, libamd_comgr), Cint,
                     (UInt64,Ref{Csize_t},Ptr{UInt8}), data, size, C_NULL), "data size")
    bytes = Vector{UInt8}(undef, size[])
    comgr_check(ccall((:amd_comgr_get_data, libamd_comgr), Cint,
                     (UInt64,Ref{Csize_t},Ptr{UInt8}), data, size, bytes), "get data")
    return bytes
end

function comgr_logs(set::UInt64)
    result = ""
    for kind in (Cint(4), Cint(5)) # diagnostic and log
        count = Ref{Csize_t}(0)
        comgr_check(ccall((:amd_comgr_action_data_count, libamd_comgr), Cint,
                         (UInt64,Cint,Ref{Csize_t}), set, kind, count), "log count")
        for i in 1:count[]
            data = Ref{UInt64}(0)
            comgr_check(ccall((:amd_comgr_action_data_get_data, libamd_comgr), Cint,
                             (UInt64,Cint,Csize_t,Ref{UInt64}), set, kind, i-1, data), "get log")
            try
                result *= String(comgr_bytes(data[])) * "\n"
            finally
                comgr_release(data[])
            end
        end
    end
    return result
end

function comgr_action(kind::Cint, input::UInt64, arch::String)
    info = Ref{UInt64}(0)
    comgr_check(ccall((:amd_comgr_create_action_info, libamd_comgr), Cint,
                     (Ref{UInt64},), info), "create action")
    output = UInt64(0)
    try
        output = comgr_set()
        comgr_check(ccall((:amd_comgr_action_info_set_logging, libamd_comgr), Cint,
                         (UInt64,Bool), info[], true), "enable logging")
        status = ccall((:amd_comgr_action_info_set_isa_name, libamd_comgr), Cint,
                       (UInt64,Cstring), info[], "amdgcn-amd-amdhsa--" * arch)
        status == 0 || error("AMD COMGR rejected GPU $arch (status $status)\n" * comgr_logs(output))
        # Keep kernel entries and llvm.used relocation slots visible, while allowing
        # unused device-library functions to disappear from this executable image.
        options = kind in (Cint(4), Cint(5)) ?
            ["-O3", "-mllvm", "-amdgpu-internalize-symbols"] : ["-O3"]
        comgr_check(ccall((:amd_comgr_action_info_set_option_list, libamd_comgr), Cint,
                         (UInt64,Ptr{Cstring},Csize_t), info[], options, length(options)), "set options")
        status = ccall((:amd_comgr_do_action, libamd_comgr), Cint,
                       (Cint,UInt64,UInt64,UInt64), kind, info[], input, output)
        status == 0 || error("AMD COMGR action $kind for $arch failed (status $status)\n" * comgr_logs(output))
        return output
    catch
        output == 0 || comgr_destroy(output)
        rethrow()
    finally
        ccall((:amd_comgr_destroy_action_info, libamd_comgr), Cint, (UInt64,), info[])
    end
end

function comgr_compile_bitcode(code::Vector{UInt8}, arch::String)
    isfile(libamd_comgr) || error("prebuilt bitcode requires missing libamd_comgr; set `prebuilt_bitcode=false` and build matching `prebuilt_arch` machine code to avoid it")
    major, minor = Ref{Csize_t}(0), Ref{Csize_t}(0)
    ccall((:amd_comgr_get_version, libamd_comgr), Cvoid,
          (Ref{Csize_t},Ref{Csize_t}), major, minor)
    # Action/data enum values below are from the installed COMGR 3.x header.
    major[] == 3 || error("prebuilt bitcode requires AMD COMGR major version 3; found $(major[]).$(minor[]); use matching `prebuilt_arch` machine code with `prebuilt_bitcode=false`")
    # Validate before selecting target control files, so an unknown GPU is not
    # misreported as an incomplete device-library installation.
    info = Ref{UInt64}(0)
    comgr_check(ccall((:amd_comgr_create_action_info, libamd_comgr), Cint,
                     (Ref{UInt64},), info), "create ISA check")
    try
        status = ccall((:amd_comgr_action_info_set_isa_name, libamd_comgr), Cint,
                       (UInt64,Cstring), info[], "amdgcn-amd-amdhsa--" * arch)
        status == 0 || error("AMD COMGR does not recognize GPU $arch (status $status)")
    finally
        ccall((:amd_comgr_destroy_action_info, libamd_comgr), Cint, (UInt64,), info[])
    end
    # Use the same discovered directory and controls as ordinary AMDGPU compilation.
    isa_short = replace(first(split(arch, ':')), "gfx" => "")
    wave64 = prebuilt_wavefrontsize64(first(split(arch, ':')))
    required = ["ocml", "ockl", "oclc_isa_version_$isa_short", "oclc_abi_version_500",
                "oclc_finite_only_off", "oclc_unsafe_math_off",
                wave64 ? "oclc_wavefrontsize64_on" : "oclc_wavefrontsize64_off"]
    libraries = String[]
    for name in required
        path = locate_lib(name)
        path === nothing && error("prebuilt bitcode requires missing device library $name.bc in $libdevice_libs; set `prebuilt_bitcode=false` and build matching `prebuilt_arch` machine code to avoid it")
        push!(libraries, path)
    end
    for name in ("oclc_correctly_rounded_sqrt_on", "oclc_daz_opt_off")
        path = locate_lib(name)
        path === nothing || push!(libraries, path)
    end
    sets = UInt64[]
    try
        input = comgr_set()
        push!(sets, input)
        comgr_add_bitcode(input, code, "kernel.bc")
        for path in libraries
            comgr_add_bitcode(input, read(path), basename(path))
        end
        for kind in (Cint(3), Cint(4), Cint(7)) # link BC, codegen -O3, link executable
            input = comgr_action(kind, input, arch)
            push!(sets, input)
        end
        data = Ref{UInt64}(0)
        comgr_check(ccall((:amd_comgr_action_data_get_data, libamd_comgr), Cint,
                         (UInt64,Cint,Csize_t,Ref{UInt64}), input, 8, 0, data), "get executable")
        try
            return comgr_bytes(data[])
        finally
            comgr_release(data[])
        end
    finally
        for set in reverse(sets)
            comgr_destroy(set)
        end
    end
end
