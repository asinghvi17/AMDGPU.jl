using TOML

isempty(ARGS) && error("pass one or more architectures, e.g. gfx942 gfx950")
unbounded = "--unbounded" in ARGS
archs = filter(!=("--unbounded"), ARGS)
isempty(archs) && error("pass at least one architecture")
amdgpu = Dict{String,Any}("prebuilt_arch" => archs)
unbounded || (amdgpu["prebuilt_maxthreads"] = 64)
preferences = Dict(
    "AMDGPU" => amdgpu,
    "ROCm_Runtime" => Dict("arch" => first(archs)),
)
open(joinpath(@__DIR__, "LocalPreferences.toml"), "w") do io
    TOML.print(io, preferences)
end
