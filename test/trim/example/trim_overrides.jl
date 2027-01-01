# Caught exceptions have an unknown type. JuliaC cannot resolve generic showerror
# dispatch; keep HIP's normal text, and use Julia's static printer for other failures.
# This changes rendering only: the caller still throws or records the failure.
import AMDGPU

# Base.finalizer erases both argument types. Keep them for the trim verifier;
# validation and registration are otherwise identical to Base's implementation.
function Base.finalizer(f::F, object::T) where {F,T}
    Base._check_mutable(object)
    Core.finalizer(f, object)
    return object
end

function Base.sprint(::typeof(showerror), @nospecialize(err);
                     context=nothing, sizehint::Integer=0)
    if err isa AMDGPU.HIP.HIPError && context === nothing
        io = IOBuffer(; sizehint)
        showerror(io, err)
        return String(take!(io))
    end
    Base.showerror_nostdio(err, "GPU initialization or kernel loading failed")
    return "Exception details were written to stderr"
end
