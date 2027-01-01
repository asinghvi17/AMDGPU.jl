# Trim integration checks

Use Julia 1.14.0-rc2 and the pinned environment in test/trim/example. From the
repository root, configure an explicit architecture and run:

```sh
julia --project=test/trim/example test/trim/example/configure.jl gfx942 --unbounded
AMDGPU_TEST_TRIM=true JULIA_PKG_GC_AUTO=false JULIA_NUM_THREADS=2 \
  JULIA_NUM_PRECOMPILE_TASKS=2 nice -n 10 \
  julia --project=test/trim/example test/trim/runtests.jl
```

This builds and links the example and checks that printing and explicit hostcall
arguments, non-default
minthreads/waves_per_eu, and a missing architecture preference reject the build.
The checks use packages and the public launch API. No GPU is needed for builds.
For CPU comparisons, queues and thread checks, run the C hosts as documented in
example/README.md on a device.
