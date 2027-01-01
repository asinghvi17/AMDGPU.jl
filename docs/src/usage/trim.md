# Trimmed libraries

On Julia 1.14+, GPUCompiler and JuliaC can compile an application's GPU kernels
while building its trimmed library. The application must be a package. This
interface is experimental.
It requires GPUCompiler's prebuilt-kernel API, pinned by the example project;
ordinary sessions also support GPUCompiler 2.33 without that API.

Set preferences on AMDGPU in the application's LocalPreferences.toml:

```toml
[AMDGPU]
prebuilt_arch = ["gfx942", "gfx950", "gfx1200"]
prebuilt_maxthreads = 64
```

`prebuilt_arch` is required unless `prebuilt_bitcode` is set. Each entry produces machine code for that exact ISA;
there is no build-machine fallback. To also support other GPUs, see below.
CDNA uses 64-wide wavefronts by default, while RDNA uses 32-wide wavefronts.

Target IDs may include `:sramecc+`, `:sramecc-`, `:xnack+` or `:xnack-`.
Unspecified features match either setting; specified features must also appear
in the device target ID with the same sign. Feature order does not matter.
The most specific matching entry wins, with list order breaking ties.
Loading fails clearly if no entry matches.

The optional `prebuilt_maxthreads` fixes the compiler's workgroup upper bound.
Every launch must then supply `maxthreads` no greater than that bound. A static
KernelAbstractions workgroup size supplies this option automatically. Without
the preference, a launch's `maxthreads` remains part of the lookup key but does
not constrain offline compilation. Actual launch dimensions are still checked
by HIP, as in ordinary sessions.

The boolean options `wavefrontsize64`, `unsafe_fp_atomics`, and
`atomic_memory_assumptions` produce separate variants when passed. `minthreads`
and `waves_per_eu` must be omitted or `nothing`. Custom kernel names and kernels
requiring hostcalls, including printing, allocation or freeing, are rejected
during the build. Normal sessions retain their usual compiler and options.

## Supporting other GPUs

```toml
[AMDGPU]
prebuilt_arch = ["gfx942", "gfx1200"]
prebuilt_bitcode = true
```

With `prebuilt_bitcode`, the library also stores each kernel as LLVM bitcode. When no machine
code matches the device, AMD's code object manager (`libamd_comgr`, version 3) finishes the
bitcode for it on the first launch. This needs the ROCm device libraries, but not Julia's
compiler. The result is reused for later launches, but isn't saved to disk.

The bitcode only supports the default wavefront size of the device. Launches that pass
another `wavefrontsize64` need matching machine code.
