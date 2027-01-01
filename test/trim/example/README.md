# Trimmed AMDGPU example

A small package whose GPU kernels are compiled while `juliac --trim` builds it into a shared
library. It needs Julia 1.14; the other dependencies are pinned in `Project.toml`. Run from
the root of this repository, replacing `gfx1200` with your GPU:

```sh
julia --project=test/trim/example -e 'using Pkg; Pkg.instantiate()'
julia --project=test/trim/example test/trim/example/configure.jl gfx1200 --unbounded
julia --project=test/trim/example test/trim/example/build.jl
cc -O2 test/trim/example/host.c -ldl -o test/trim/example/host
TRIM_CHECK=check_matrix test/trim/example/host "$PWD/test/trim/example/libtrimamdgpu.so"
```

`TRIM_CHECK` selects the exported check to run. `configure.jl` writes the
`LocalPreferences.toml`; without `--unbounded` it also sets `prebuilt_maxthreads = 64`.
`host_threads.c` calls a kernel from four C threads.

`trim_overrides.jl` works around two parts of Base that can't be trimmed yet: the argument
types of finalizers, and printing of caught exceptions.

To test the LLVM bitcode instead of machine code, set `prebuilt_arch = []` and
`prebuilt_bitcode = true` under `[AMDGPU]` in `LocalPreferences.toml` before building.
