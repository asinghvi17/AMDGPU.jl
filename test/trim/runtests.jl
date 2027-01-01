using Test

if VERSION < v"1.14-" || get(ENV, "AMDGPU_TEST_TRIM", "false") != "true"
    @testset "Trimmed library (opt in with AMDGPU_TEST_TRIM=true)" begin
        @test_skip false
    end
else
    using JuliaC, TOML, UUIDs

    example = abspath(joinpath(@__DIR__, "example"))
    overrides = joinpath(example, "trim_overrides.jl")
    scratch = mktempdir()
    project = TOML.parsefile(joinpath(example, "Project.toml"))
    for source in values(project["sources"])
        haskey(source, "path") || continue
        source["path"] = abspath(joinpath(example, source["path"]))
    end
    preferences = TOML.parsefile(joinpath(example, "LocalPreferences.toml"))

    @testset "Trimmed library" begin
        image = JuliaC.ImageRecipe(; file=example, output_type="--output-lib",
            add_ccallables=true, trim_mode="safe", quiet=true,
            trim_overrides=[overrides],
            jl_options=Dict("threads" => "4", "handle-signals" => "yes"))
        JuliaC.compile_products(image)
        link = JuliaC.LinkRecipe(; image_recipe=image,
            outname=joinpath(scratch, "libtrimtest"))
        JuliaC.link_products(link)
        @test isfile(joinpath(scratch, "libtrimtest." * Base.BinaryPlatforms.platform_dlext()))
    end

    @testset "Rejected builds" begin
        cases = (
            ("Hostcall", "@rocprint \"unsupported\"", "", "requiring hostcalls"),
            ("HostcallArgument", "AMDGPU.hostcall!(hc)", "", "HostCall arguments"),
            ("Minthreads", "", "minthreads=64", "minthreads"),
            ("Waves", "", "waves_per_eu=1", "waves_per_eu"),
            ("Noarch", "", "", "prebuilt_arch"),
        )
        for (name, body, options, message) in cases
            package = joinpath(scratch, name)
            mkpath(joinpath(package, "src"))
            metadata = deepcopy(project)
            metadata["name"] = name
            metadata["uuid"] = string(uuid4())
            open(joinpath(package, "Project.toml"), "w") do io
                TOML.print(io, metadata)
            end
            prefs = deepcopy(preferences)
            if name == "Noarch"
                delete!(prefs["AMDGPU"], "prebuilt_arch")
                prefs["AMDGPU"]["__clear__"] = ["prebuilt_arch"]
            end
            open(joinpath(package, "LocalPreferences.toml"), "w") do io
                TOML.print(io, prefs)
            end
            arguments = name == "HostcallArgument" ? "hc" : ""
            setup = name == "HostcallArgument" ? """
                holder = AMDGPU.HostCallHolder(() -> nothing, Nothing, Tuple{})
                hc = holder.hc::AMDGPU.HostCall{Nothing,Tuple{}}
                """ : ""
            write(joinpath(package, "src", "$name.jl"), """
                module $name
                using AMDGPU
                function kernel($arguments)
                    $body
                    return
                end
                Base.@ccallable function rejected_launch()::Cint
                    $setup
                    @roc maxthreads=64 $options kernel($arguments)
                    return 0
                end
                end
                """)
            script = """
                using JuliaC
                image = JuliaC.ImageRecipe(; file=ARGS[1], output_type="--output-lib",
                    add_ccallables=true, trim_mode="safe", quiet=true,
                    trim_overrides=[ARGS[2]])
                JuliaC.compile_products(image)
                """
            command = `$(Base.julia_cmd()) --startup-file=no --project=$example -e $script $package $overrides`
            log = joinpath(scratch, "$name.log")
            process = open(log, "w") do io
                run(pipeline(ignorestatus(command); stdout=io, stderr=io))
            end
            @test !success(process)
            @test occursin(message, read(log, String))
        end
    end
end
