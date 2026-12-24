# Generated code kept on disk as a precompiled package. The functions come from
# a module that is loaded inside the test set, so the tests call them with
# `Base.invokelatest`, as running code must.
include("ode_helpers.jl")
import LinearAlgebra
using OrdinaryDiffEqRosenbrock: Rodas5P
using SimpleNonlinearSolve: SimpleNewtonRaphson
using StaticArrays: SVector, SMatrix

# A function in a module of Main, which is not in a package.
module CacheModels
drag(v) = [v[1]^2 * v[2], sin(v[1]) + v[3]]
end

"Does the method of `g` hold compiled code for these argument types before any call?"
compiled_for(g, types) = any(mi -> mi.specTypes <: Tuple{typeof(g),types...}, Iterators.flatten(map(Base.specializations, methods(g))))

@testset "cache of generated code on disk" begin
    directory = mktempdir()
    x, p = SX.sym("x", 3), SX.sym("p", 2, 2)
    y = vcat(sin(x[1]) * p[1, 1] + x[3], x[2]^2 * p[2, 2])
    f = CasADiCodegen.Function("f", [x, p], [y, jacobian(y, x)])
    g, g! = build_function(f; expression = Val{false})
    h, h! = build_function(f; expression = Val{false}, cache = directory)
    packages = readdir(directory)
    @test length(packages) == 1 && startswith(packages[1], "CasADiCodegenCache_")
    Arrays = (Vector{Float64}, Matrix{Float64})
    @test compiled_for(h!, (Tuple{Arrays...}, Tuple{Arrays...}))
    @test compiled_for(h, Arrays)

    xv, pv = [0.3, 1.7, -0.4], [2.0 0.5; 0.1 3.0]
    @test Base.invokelatest(h, xv, pv) == g(xv, pv)
    res = (zeros(2), zeros(2, 3))
    Base.invokelatest(h!, res, (xv, pv))
    @test res == g(xv, pv)
    @test Base.invokelatest((r, a) -> @allocated(h!(r, a)), res, (xv, pv)) == 0

    # The same function again: the same package and the same functions.
    again, again! = build_function(f; expression = Val{false}, cache = directory)
    @test again === h && again! === h!
    @test length(readdir(directory)) == 1

    # Other options give another package; the form with static arrays is compiled with force_SA.
    s, _ = build_function(f; expression = Val{false}, cache = directory, force_SA = true, nanmath = false)
    @test length(readdir(directory)) == 2
    @test compiled_for(s, (SVector{3,Float64}, SMatrix{2,2,Float64,4}))
    @test Base.invokelatest(s, SVector{3}(xv), SMatrix{2,2}(pv)) == g(SVector{3}(xv), SMatrix{2,2}(pv))

    # A new Julia process with the same model finds the package and compiles nothing.
    # (A package name that depends on the session would make a third package here.)
    compiled_files(g) = sort!([(file, stat(file).inode) for file in Base.find_all_in_cache_path(Base.PkgId(parentmodule(parentmodule(g))))])
    before = compiled_files(h!)
    script = """
        using CasADiCodegen
        x, p = SX.sym("x", 3), SX.sym("p", 2, 2)
        y = vcat(sin(x[1]) * p[1, 1] + x[3], x[2]^2 * p[2, 2])
        f = CasADiCodegen.Function("f", [x, p], [y, jacobian(y, x)])
        h, h! = build_function(f; expression = Val{false}, cache = $(repr(directory)))
        print(length(readdir($(repr(directory)))), " ", Base.invokelatest(h, $xv, $pv)[1] == $(g(xv, pv)[1]))
        """
    seconds = @elapsed out = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`, String)
    haskey(ENV, "CASADI_TEST_VERBOSE") && println("cache in a new process: ", round(seconds; digits = 1), " s")
    @test out == "2 true"
    # A compilation writes a new file; a load leaves the file in its place.
    @test !isempty(before) && compiled_files(h!) == before

    # Without vector_columns, an output of one column is a matrix in the precompiled in-place call,
    # which the static out-of-place function does not make.
    m, m! = build_function(f; expression = Val{false}, cache = directory, force_SA = true, vector_columns = false)
    @test compiled_for(m!, (Tuple{Matrix{Float64},Matrix{Float64}}, Tuple{Arrays...}))
    @test Base.invokelatest(m, SVector{3}(xv), SMatrix{2,2}(pv))[1] isa SMatrix{2,1,Float64}
end

@testset "cache: function on nonzeros and a Julia function of a package" begin
    directory = mktempdir()
    len = callback(LinearAlgebra.norm, "len", (3,), (1,))
    v = MX.sym("v", 3)
    f = CasADiCodegen.Function("f", [v], [len(2 * v) + v[1]])
    n = build_function(f; expression = Val{false}, cache = directory, nonzeros = true)
    @test compiled_for(n, (Vector{Vector{Float64}}, Tuple{Vector{Float64}}))
    @test Base.invokelatest(n, [zeros(1)], ([3.0, 0.0, 4.0],)) == [[13.0]]
    package = only(readdir(directory))
    @test occursin("LinearAlgebra = ", read(joinpath(directory, package, "Project.toml"), String))
end

# Regression: the addresses of the library are null in a package that Julia loads from its file, and the call crashed.
@testset "cache: a function of a compiled library" begin
    compiler = something(Sys.which("cc"), Sys.which("gcc"), Some(nothing))
    if compiler === nothing
        @test_skip "no C compiler"
    else
        directory = mktempdir()
        a = SX.sym("a", 2)
        # The function needs work vectors, whose sizes come from the library.
        model = CasADiCodegen.Function("model", [a], [casadi.sin(a) * casadi.exp(a[1]) + casadi.cos(a[2])])
        cd(directory) do
            casadi.generate(model, "model.c", Dict("with_header" => false))
            run(`$compiler -shared -fPIC -O1 model.c -o libmodel.so`)
        end
        x = MX.sym("x", 2)
        f = CasADiCodegen.Function("f", [x], [2 * casadi.external("model", joinpath(directory, "libmodel.so"))(x)])
        g = build_function(f; expression = Val{false}, nonzeros = true, cache = mktempdir())
        v = [0.4, -1.1]
        expected = [2 .* (sin.(v) .* exp(v[1]) .+ cos(v[2]))]
        # Several tasks make the first call at the same time.
        tasks = [Threads.@spawn Base.invokelatest(g, [zeros(2)], (v,)) for _ in 1:4]
        @test all(task -> fetch(task) ≈ expected, tasks)
        results = [zeros(2)]
        Base.invokelatest(g, results, (v,))
        @test Base.invokelatest((r, x) -> @allocated(g(r, x)), results, (v,)) <= 256
    end
end

@testset "cache: a function without inputs" begin
    k = CasADiCodegen.Function("k", SX[], [SX(2.5)])
    for force_SA in (false, true)
        g, g! = build_function(k; expression = Val{false}, force_SA)
        h, h! = build_function(k; expression = Val{false}, force_SA, cache = mktempdir())
        @test compiled_for(h, ())
        @test Base.invokelatest(h) == g()
        @test Base.invokelatest(h!, (zeros(1),), ()) == ([2.5],)
    end
end

@testset "cache: packages of one name and different UUIDs give different names" begin
    package(n) = Base.PkgId(Base.UUID(n), "Model")
    name(n) = CasADiCodegen.Codegen.cache_name("module Generated end", "", [package(n)])
    @test name(1) == name(1) != name(2)
end

@testset "cache: wrong use" begin
    x = SX.sym("x", 2)
    f = CasADiCodegen.Function("f", [x], [x[1] * x[2]])
    directory = mktempdir()
    @test_throws ArgumentError build_function(f; cache = directory)                 # an expression has no cache
    local_function = callback(v -> [v[1]], "local", (2,), (1,))
    v = MX.sym("v", 2)
    @test_throws ArgumentError build_function(CasADiCodegen.Function("f", [v], [local_function(v)]);
                                              expression = Val{false}, cache = directory)
    main = callback(CacheModels.drag, "drag", (3,), (2,))          # a function of Main is not in a package
    w = MX.sym("w", 3)
    @test_throws ArgumentError build_function(CasADiCodegen.Function("f", [w], [main(w)]); expression = Val{false}, cache = directory)
    @test isempty(readdir(directory))
    @test startswith(CasADiCodegen.Codegen.cache_directory(true), first(DEPOT_PATH))
    @test CasADiCodegen.Codegen.cache_directory("somewhere") == "somewhere"
    # A package that is loaded and is not a dependency of CasADiCodegen.jl, and one that does not exist.
    @test CasADiCodegen.Codegen.dependency(:Test) == Base.PkgId(Test)
    @test_throws ArgumentError CasADiCodegen.Codegen.dependency(:NoSuchPackage)
end

# Integrators and rootfinders in source files. The written module makes the
# solvers again from their algorithms and options, and it holds the code of
# the right sides, so it gives the numbers of `build_function` exactly.
written_nonzeros(owner, name, f, arguments) =
    Base.invokelatest((r, a) -> getfield(getfield(owner, name[1]), name[2])(r, a), [zeros(casadi.nnz_out(f, i - 1)) for i in 1:casadi.n_out(f)], arguments)

@testset "an integrator in a written module" begin
    F = integrator("WF", Vern9(), two_body(), 0.0, 3.0; abstol = 1e-12, reltol = 1e-12, specialize = SciMLBase.AutoSpecialize)
    f = with_derivatives(F, 1)
    text = sprint(io -> generate_julia(f, io; module_name = :Orbit, name = :arc!))
    src = Module()
    Base.include_string(src, text)
    emitted = ode_emitted(f, (ODE_X0, ODE_MU))
    @test written_nonzeros(src, (:Orbit, :arc_nonzeros!), f, (ODE_X0, ODE_MU)) == emitted
    @test Base.invokelatest((a, b) -> getfield(getfield(src, :Orbit), :arc)(a, b), ODE_X0, ODE_MU)[1] == emitted[1]
end

# The set above writes an integrator in scalar code; this one writes an event, adjoint sensitivities and a rootfinder in matrix code.
@testset "an event, adjoint sensitivities and a rootfinder in a written module" begin
    y, z, a = SX.sym("y", 2), MX.sym("z"), MX.sym("a")
    swing = Dict("x" => y, "ode" => vcat(y[2], -y[1]), "zero" => y[1])
    E = integrator("WE", Vern9(), swing; adjoint = true, direction = -1, TIGHT...)
    root = rootfinder("WR", SimpleNewtonRaphson(), CasADiCodegen.Function("cube", [z, a], [z^3 + z - a]); abstol = 1e-13)
    y0 = MX.sym("y0", 2)
    xe, te = E(y0, MX(0.0), MX(50.0))
    solved = root(MX(1.0), te + xe[2])
    # A grid of times with adjoint sensitivities.
    K = integrator("WK", Vern9(), delete!(copy(swing), "zero"), 0.0, [1.0, 2.0]; adjoint = true, TIGHT...)
    g = CasADiCodegen.Function("mixed", [y0], [xe, te, solved, gradient(solved, y0), gradient(casadi.sumsqr(K(y0)), y0)])
    text = sprint(io -> generate_julia(g, io; module_name = :Mixed, name = :mixed!, expand = false))
    src = Module()
    Base.include_string(src, text)
    # CasADi, which calls the integrators and the rootfinder as Julia functions, is the oracle.
    @test closeto(written_nonzeros(src, (:Mixed, :mixed_nonzeros!), g, ([1.0, 0.2],)), casadi_eval(g, [1.0, 0.2]), 1e-9)
end

# Regression: the values of an enumeration in the algorithm and the options that are other integers were refused.
@testset "an algorithm with enumeration values in a written module" begin
    y, y0 = SX.sym("y"), MX.sym("y0")
    decay = integrator("WD", Rodas5P(), Dict("x" => y, "ode" => -y), 0.0, 1.0; TIGHT..., maxiters = Int32(10^6))
    text = sprint(io -> generate_julia(CasADiCodegen.Function("f", [y0], [decay(y0)]), io; module_name = :Stiff, name = :run!))
    src = Module()
    Base.include_string(src, text)
    @test Base.invokelatest(() -> src.Stiff.run_nonzeros!([[0.0]], ([2.0],)))[1] ≈ [2 * exp(-1.0)] rtol = 1e-8
end

@testset "what a written module cannot hold" begin
    # A solver that is a local function, and a call through CasADi.
    y, y0 = SX.sym("y", 2), MX.sym("y0", 2)
    swing = Dict("x" => y, "ode" => vcat(y[2], -y[1]))
    local_solver(rhs!, n, m) = (x0, q) -> x0
    x, p = SX.sym("x", 1), SX.sym("p", 1)
    H = CasADiCodegen.Codegen.ode_integrator("WH", Dict("x" => x, "p" => p, "ode" => -p * x), 0.0, 1.0, local_solver)
    x0, q = MX.sym("x0", 1), MX.sym("q", 1)
    @test_throws "named function" generate_julia(CasADiCodegen.Function("f", [x0, q], [H(x0, q)]), IOBuffer())
    odd = integrator("WO", Vern9(), swing, 0.0, 1.0; TIGHT..., callback = Ref(1))
    @test_throws "a source file cannot hold the value" generate_julia(CasADiCodegen.Function("f", [y0], [odd(y0)]), IOBuffer())
end

@testset "cache: a function with an integrator" begin
    directory = mktempdir()
    F = integrator("CF", Vern9(), two_body(), 0.0, 3.0; abstol = 1e-12, reltol = 1e-12, specialize = SciMLBase.AutoSpecialize)
    f = with_derivatives(F, 1)
    cached = build_function(f; expression = Val{false}, cache = directory, nonzeros = true)
    result = [zeros(casadi.nnz_out(f, i - 1)) for i in 1:casadi.n_out(f)]
    @test Base.invokelatest(cached, result, (ODE_X0, ODE_MU)) == ode_emitted(f, (ODE_X0, ODE_MU))
    project = read(joinpath(directory, only(readdir(directory)), "Project.toml"), String)
    @test occursin("SciMLBase = ", project) && occursin("OrdinaryDiffEqVerner = ", project)
end

@testset "cache: names that the module of the cache needs" begin
    x = SX.sym("x", 2)
    f = CasADiCodegen.Function("f", [x], [x[1] * x[2]])
    g = build_function(f; nonzeros = true, name = :foo, expression = Val{false}, cache = mktempdir())
    @test Base.invokelatest(g, [zeros(1)], ([2.0, 3.0],)) == [[6.0]]
    named = CasADiCodegen.Function("Generated", [x], [x[1] * x[2]])
    @test Base.invokelatest(build_function(named; expression = Val{false}, cache = mktempdir())[1], [2.0, 3.0]) == [6.0]
end
