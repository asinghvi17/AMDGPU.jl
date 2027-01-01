using JuliaC

root = @__DIR__
image = JuliaC.ImageRecipe(;
    file=root, output_type="--output-lib",
    add_ccallables=true, trim_mode="safe", quiet=true,
    trim_overrides=[joinpath(root, "trim_overrides.jl")],
    jl_options=Dict("threads" => "4", "handle-signals" => "yes"),
)
JuliaC.compile_products(image)
link = JuliaC.LinkRecipe(; image_recipe=image,
    outname=joinpath(root, "libtrimamdgpu"))
JuliaC.link_products(link)
