# Julia functions called from CasADi graphs and from the generated code.
import ADTypes
import DifferentiationInterface
import ForwardDiff
import LinearAlgebra
using OrdinaryDiffEqVerner: Vern9
import SciMLBase
using StaticArrays: SVector, SMatrix

module CallbackModels
drag(v) = [v[1]^2 * v[2], sin(v[1]) + v[3]]
drag_jacobian(v) = [2v[1]*v[2] v[1]^2 0.0; cos(v[1]) 0.0 1.0]
mix(A, v) = (A * v, [sum(A) * v[1]])
# A curve with its time derivatives, as an ephemeris gives them, and a function of two arguments.
using StaticArrays: SVector, SMatrix
curve(t) = SVector(sin(t[1]), t[1]^3, exp(2t[1]))
curve1(t) = SVector(cos(t[1]), 3t[1]^2, 2exp(2t[1]))
curve2(t) = SVector(-sin(t[1]), 6t[1], 4exp(2t[1]))
curve3(t) = SVector(-cos(t[1]), 6.0, 8exp(2t[1]))
# A function with a check of its own, which generated code must keep.
Base.@propagate_inbounds guarded(t) = (@boundscheck(t[1] <= 1.0 || throw(DomainError(t[1]))); SVector(2t[1]))
# A function of a matrix and a vector with two results, and its four Jacobian blocks.
blend(A, v) = (A * v, SVector(sum(A) * v[1]))
blend1(A, v) = (SMatrix{2,6}(v[1], 0, 0, v[1], v[2], 0, 0, v[2], v[3], 0, 0, v[3]), A,
                SMatrix{1,6}(ntuple(_ -> v[1], 6)), SMatrix{1,3}(sum(A), 0, 0))
pull(r, m) = [m[1] * r[1] * r[2], r[2]^2 + m[1]]
pull1(r, m) = ([m[1]*r[2] m[1]*r[1]; 0.0 2r[2]], [r[1] * r[2]; 1.0;;])               # blocks by r and by m
pull2(r, m) = ([0.0 m[1]; 0.0 0.0; m[1] 0.0; 0.0 2.0], [r[2]; 0.0; r[1]; 0.0;;],      # block 1 by r and by m
               [r[2] r[1]; 0.0 0.0], [0.0; 0.0;;])                                    # block 2 by r and by m
end

struct PlainCallback <: Callback end
casadi.eval_(::PlainCallback, arg) = [arg[1]]

const DRAG_X = [0.7, -1.3, 0.4]

emitted_form(f; kwargs...) = build_function(f; nonzeros = true, expression = Val{false}, kwargs...)
emitted(f, res, arg; kwargs...) = emitted_form(f; kwargs...)(res, arg)

@testset "two Julia functions of one name stay apart" begin
    # CasADi serializes a callback as its class and name, so the text alone does not tell them apart.
    once = callback(CallbackModels.drag, "same", (3,), (2,))
    thrice = callback(v -> 3 * CallbackModels.drag(v), "same", (3,), (2,))
    v = MX.sym("v", 3)
    f = CasADiCodegen.Function("pair", [v], [once(v) + thrice(v)])
    for expand in (true, false)
        @test emitted(f, [zeros(2)], (DRAG_X,); expand)[1] == 4 * CallbackModels.drag(DRAG_X)
    end
end

@testset "a Julia function is a CasADi function" begin
    drag = callback(CallbackModels.drag, "drag", (3,), (2,))
    @test casadi.nonzeros(drag(casadi.DM(DRAG_X))) == CallbackModels.drag(DRAG_X)
    v = MX.sym("v", 3)
    f = CasADiCodegen.Function("f", [v], [2 * drag(v * 3)])
    @test casadi.nonzeros(f(casadi.DM(DRAG_X))) == 2 * CallbackModels.drag(3 * DRAG_X)
    @test emitted(f, [zeros(2)], (DRAG_X,))[1] == 2 * CallbackModels.drag(3 * DRAG_X)
    @test emitted(f, [zeros(2)], (DRAG_X,); expand = false, chunk_size = 1)[1] == 2 * CallbackModels.drag(3 * DRAG_X)
end

@testset "matrix arguments and many results" begin
    mix = callback(CallbackModels.mix, "mix", ((2, 3), 3), (2, 1))
    A, v = MX.sym("A", 2, 3), MX.sym("v", 3)
    both = mix(A, v)
    f = CasADiCodegen.Function("f", [A, v], [both[1] + both[2]])
    g = CasADiCodegen.Function("g", [A, v], [both[2] * 2])          # the first result is not read
    M = [1.0 2.0 3.0; -1.0 0.5 2.0]
    expected = CallbackModels.mix(M, DRAG_X)
    @test emitted(f, [zeros(2)], (vec(M), DRAG_X))[1] == expected[1] .+ expected[2]
    @test emitted(g, [zeros(1)], (vec(M), DRAG_X))[1] == 2 * expected[2]
    @test casadi_nonzeros(f(casadi.DM(M), casadi.DM(DRAG_X)))[1] == expected[1] .+ expected[2]
end

@testset "Jacobian from a Julia function" begin
    drag = callback(CallbackModels.drag, "drag", (3,), (2,); jacobian = CallbackModels.drag_jacobian)
    v = MX.sym("v", 3)
    f = CasADiCodegen.Function("f", [v], [jacobian(drag(2 * v), v)])
    expected = 2 * CallbackModels.drag_jacobian(2 * DRAG_X)
    @test reshape(casadi.nonzeros(f(casadi.DM(DRAG_X))), 2, 3) == expected
    @test reshape(emitted(f, [zeros(6)], (DRAG_X,))[1], 2, 3) == expected
end

@testset "Jacobian from an automatic differentiation backend" begin
    drag = callback(CallbackModels.drag, "drag", (3,), (2,); jacobian = ADTypes.AutoForwardDiff())
    v = MX.sym("v", 3)
    y = drag(v)
    f = CasADiCodegen.Function("f", [v], [jacobian(y, v)])
    @test reshape(emitted(f, [zeros(6)], (DRAG_X,))[1], 2, 3) ≈ CallbackModels.drag_jacobian(DRAG_X)
    @test reshape(casadi.nonzeros(f(casadi.DM(DRAG_X))), 2, 3) ≈ CallbackModels.drag_jacobian(DRAG_X)
    # Second derivatives: the backend differentiates its own Jacobian.
    h = CasADiCodegen.Function("h", [v], [jacobian(jacobian(y[1], v), v)])
    x = DRAG_X
    @test reshape(emitted(h, [zeros(9)], (x,))[1], 3, 3) ≈ [2x[2] 2x[1] 0; 2x[1] 0 0; 0 0 0]
    mix = callback(CallbackModels.mix, "mix", ((2, 3), 3), (2, 1); jacobian = ADTypes.AutoForwardDiff())
    A = MX.sym("A", 2, 3)
    m = CasADiCodegen.Function("m", [A, v], [jacobian(mix(A, v)[1], v), jacobian(mix(A, v)[2], A)])
    M = [1.0 2.0 3.0; -1.0 0.5 2.0]
    r = emitted(m, [zeros(6), zeros(6)], (vec(M), x))
    @test reshape(r[1], 2, 3) ≈ M && r[2] ≈ fill(x[1], 6)
    @test_throws "DifferentiationInterface" CasADiCodegen.Codegen.backend_jacobian(sin, :none, (1,), (1,))
end

# Bugs: the backend failed for a function that returns a number, and an empty matrix lost its shape in CasADi.
@testset "a number as the result and an empty matrix as an argument" begin
    x = MX.sym("x", 2)
    norm2 = callback(v -> sqrt(v[1]^2 + v[2]^2), "norm2", (2,), (1,); jacobian = ADTypes.AutoForwardDiff())
    slope = CasADiCodegen.Function("slope", [x], [casadi.densify(casadi.jacobian(norm2(x), x))])
    @test Matrix(slope([3.0, 4.0])) ≈ [0.6 0.8]
    shapes = callback((A, v) -> v .+ size(A), "shapes", ((0, 3), 2), (2,))
    @test Matrix(shapes(casadi.DM(0, 3), [4.0, 2.0])) == [4.0; 5.0;;]
end

@testset "derivatives of any order from a chain of Julia functions" begin
    M = CallbackModels
    curve = callback(M.curve, "curve", (1,), (3,); jacobian = (M.curve1, M.curve2, M.curve3))
    t = MX.sym("t")
    y = curve(2 * t)
    orders = [y, jacobian(y, t), jacobian(jacobian(y, t), t), jacobian(jacobian(jacobian(y, t), t), t)]
    f = CasADiCodegen.Function("f", [t], orders)
    tv = 0.3
    expected = [M.curve([2tv]), 2 * M.curve1([2tv]), 4 * M.curve2([2tv]), 8 * M.curve3([2tv])]
    @test all(casadi.nonzeros(r) ≈ e for (r, e) in zip(f(casadi.DM(tv)), expected))
    @test all(emitted(f, [zeros(3) for _ in 1:4], ([tv],)) .≈ expected)
    # The chain ends: one more derivative has no function.
    short = callback(M.curve, "short", (1,), (3,); jacobian = M.curve1)
    @test_throws casadi.SwigError jacobian(jacobian(short(t), t), t)
    # A written module calls each function of the chain by its name.
    text = sprint(io -> generate_julia(f, io; module_name = :Gen))
    @test occursin("checked(Main.CallbackModels.curve3,", text)

    # Two arguments: the second function gives one block per pair of a first block and an argument.
    pull = callback(M.pull, "pull", (2, 1), (2,); jacobian = (M.pull1, M.pull2))
    r, m = MX.sym("r", 2), MX.sym("m")
    z = pull(r, m)
    h = CasADiCodegen.Function("h", [r, m], [jacobian(jacobian(z, r), r), jacobian(jacobian(z, r), m), jacobian(jacobian(z, m), r)])
    rv, mv = [0.4, -1.1], [2.5]
    full(x) = M.pull(x[1:2], x[3:3])
    H = ForwardDiff.jacobian(x -> vec(ForwardDiff.jacobian(full, x)), [rv; mv])    # rows: vec of the 2 by 3 Jacobian
    got = emitted(h, [zeros(8), zeros(4), zeros(4)], (rv, mv))
    @test reshape(got[1], 4, 2) ≈ H[1:4, 1:2] && got[2] ≈ H[1:4, 3] && reshape(got[3], 2, 2) ≈ H[5:6, 1:2]
    # The backend gives the same second derivatives.
    auto = callback(M.pull, "auto", (2, 1), (2,); jacobian = ADTypes.AutoForwardDiff())
    za = auto(r, m)
    ha = CasADiCodegen.Function("ha", [r, m], [jacobian(jacobian(za, r), r), jacobian(jacobian(za, r), m), jacobian(jacobian(za, m), r)])
    @test all(emitted(ha, [zeros(8), zeros(4), zeros(4)], (rv, mv)) .≈ got)
end

@testset "scalar code around Julia functions" begin
    M = CallbackModels
    curve = callback(M.curve, "curve", (1,), (3,); jacobian = (M.curve1, M.curve2))
    mix = callback(M.blend, "blend", ((2, 3), 3), (2, 1); jacobian = M.blend1)
    x, t, A = MX.sym("x", 3), MX.sym("t"), MX.sym("A", 2, 3)
    c = curve(2 * t)
    y = LinearAlgebra.dot(c, x) * x + sin.(c) + mix(A, curve(t) + x)[2] * x
    f = CasADiCodegen.Function("f", [x, t, A], [y, jacobian(y, vcat(x, t)), mix(A, x)[1]])
    xv, tv, Av = DRAG_X, [0.3], [1.0 2.0 3.0; -1.0 0.5 2.0]
    expected = casadi_nonzeros(f(casadi.DM(xv), casadi.DM(tv), casadi.DM(Av)))
    blank() = [zeros(length(e)) for e in expected]
    # One function with local variables by default; matrix code with `expand = false` or when it is split.
    code(; kwargs...) = string(build_function(f; nonzeros = true, kwargs...))
    @test !occursin("workspace", code()) && occursin("checked", code())
    @test occursin("workspace", code(; expand = false)) && occursin("workspace", code(; chunk_size = 5))
    for kwargs in ((;), (; expand = false), (; chunk_size = 5))
        @test all(emitted(f, blank(), (xv, tv, vec(Av)); kwargs...) .≈ expected)
    end
    # No allocation in place and with static arrays.
    g, g! = build_function(f; expression = Val{false})
    out = (zeros(3), zeros(3, 4), zeros(2))
    static_arguments = (SVector{3}(xv), SVector{1}(tv), SMatrix{2,3}(Av))
    run(g, a) = g(a...)
    g!(out, (xv, tv, Av)); r = run(g, static_arguments)
    @test all(vec(a) ≈ e && vec(collect(b)) ≈ e for (a, b, e) in zip(out, r, expected))
    @test (@allocated g!(out, (xv, tv, Av))) == 0
    @test (@allocated run(g, static_arguments)) == 0
    # Other number types pass through the Julia functions.
    J = ForwardDiff.jacobian(v -> emitted(f, [similar(v, length(e)) for e in expected], (v, tv, vec(Av)))[1], xv)
    @test vec(J) ≈ expected[2][1:9]
    # A written module calls the functions by name.
    text = sprint(io -> generate_julia(f, io; module_name = :Gen))
    @test occursin("checked(Main.CallbackModels.curve1,", text) && occursin("const NWORK = 0", text)
    @test occursin("import StaticArrays\n", text)
    src = Module()
    Base.include_string(src, text)
    @test all(Base.invokelatest((r, a) -> src.Gen.f_nonzeros!(r, a), blank(), (xv, tv, vec(Av))) .≈ expected)
    # The Julia function keeps its own checks in every kind of code.
    guarded = callback(M.guarded, "guarded", (1,), (1,))
    h = CasADiCodegen.Function("h", [t], [guarded(t) + t])
    for kwargs in ((;), (; expand = false))
        @test emitted(h, [zeros(1)], ([0.5],); kwargs...)[1] == [1.5]
        @test_throws DomainError emitted(h, [zeros(1)], ([2.0],); kwargs...)
    end
end

@testset "every form of the code calls the Julia function" begin
    drag = callback(CallbackModels.drag, "drag", (3,), (2,); jacobian = CallbackModels.drag_jacobian)
    v = MX.sym("v", 3)
    f = CasADiCodegen.Function("f", [v], [drag(v), jacobian(drag(v), v)])
    expected = [CallbackModels.drag(DRAG_X), vec(CallbackModels.drag_jacobian(DRAG_X))]
    mod = Module()
    Core.eval(mod, build_function(f; nonzeros = true))
    @test Base.invokelatest((r, a) -> mod.f!(r, a), [zeros(2), zeros(6)], (DRAG_X,)) == expected
    text = sprint(io -> generate_julia(f, io; module_name = :Gen))
    @test occursin("checked(Main.CallbackModels.drag,", text) && occursin("checked(Main.CallbackModels.drag_jacobian,", text)
    unit = callback(LinearAlgebra.normalize, "unit", (3,), (3,))
    text = sprint(io -> generate_julia(CasADiCodegen.Function("u", [v], [unit(v)]), io))
    @test occursin("import LinearAlgebra", text) && occursin("checked(LinearAlgebra.normalize,", text)
end

# The work vector of matrix code and of split code belongs to the task. The Julia function gives
# way to the other tasks between a write to the work vector and the read of it, so that a vector
# that the tasks share would hold the numbers of another call.
@testset "tasks do not share the work vector" begin
    pause = callback(v -> (yield(); 2 .* v), "pause", (3,), (3,))
    v = MX.sym("v", 3)
    a = sin.(v)
    f = CasADiCodegen.Function("f", [v], [3 * a + casadi.times(pause(a), a)])
    inputs = [DRAG_X .+ k for k in 1:8]
    for kwargs in ((; expand = false), (; chunk_size = 2))
        @test occursin("workspace", string(build_function(f; nonzeros = true, kwargs...)))
        g = build_function(f; nonzeros = true, expression = Val{false}, kwargs...)
        tasks = [@async g([zeros(3)], (x,))[1] for x in inputs]
        @test all(map(fetch, tasks) .≈ [3 .* sin.(x) .+ 2 .* sin.(x) .^ 2 for x in inputs])
    end
end

@testset "limits of callbacks are named" begin
    v = MX.sym("v", 3)
    anonymous = callback(v -> 2 .* v, "anonymous", (3,), (3,))
    f = CasADiCodegen.Function("f", [v], [anonymous(v)])
    @test emitted(f, [zeros(3)], (DRAG_X,))[1] == 2 .* DRAG_X
    @test_throws "named function" generate_julia(f, IOBuffer())
    short = callback(v -> [1.0], "short", (3,), (2,))
    @test_throws DimensionMismatch emitted(CasADiCodegen.Function("s", [v], [short(v)]), [zeros(2)], (DRAG_X,))
    plain = CasADiCodegen.Function(CasADiCodegen.Codegen.Front.callback(PlainCallback(), "plain"))
    s = MX.sym("s")
    # A callback made with the function of the front end has no record: generated code cannot call it.
    @test_throws "callback that this package did not make" emitted(CasADiCodegen.Function("p", [s], [2 * plain(s)]), [zeros(1)], ([1.5],))
    @test_throws ArgumentError callback(sin, "bad name", (1,), (1,))
    @test_throws ArgumentError callback(sin, "shape", ((1, 2, 3),), (1,))
end

@testset "results of another number or length are refused by CasADi and by the code" begin
    v = MX.sym("v", 3)
    evaluated(result, sizes) = (c = callback(_ -> result, "c", (3,), sizes); CasadiFunction("f", [v], [c(v)]))
    for (result, sizes, message) in (([2.0], (3,), "result 1 needs 3 elements, got 1"), ([1.0, 2.0], (3,), "result 1 needs 3 elements, got 2"),
                                     (([1.0], [2.0]), (1,), "needs 1 result, got 2"))
        f = evaluated(result, sizes)
        @test_throws message f(casadi.DM(ones(3)))
        @test_throws message build_function(f; expression = Val{false})[1](ones(3))
    end
    # A number is a result with one element.
    f = evaluated(2.5, (1,))
    @test Float64(f(casadi.DM(ones(3)))) == 2.5 && only(build_function(f; expression = Val{false})[1](ones(3))) == 2.5
end

@testset "arguments and results without elements keep their place" begin
    v, z = MX.sym("v", 2), MX.sym("z", 0)
    outer(v, z) = (Float64[], [2v[1] * v[2], v[2]])
    outer1(v, z) = (zeros(0, 2), zeros(0, 0), [2v[2] 2v[1]; 0.0 1.0], zeros(2, 0))
    @testset "$kind" for (kind, derivative) in (("Julia function", outer1), ("backend", ADTypes.AutoForwardDiff()))
        c = callback(outer, "outer", (2, 0), ((0, 2), 2); jacobian = derivative)
        y = c(v, z)[2]
        f = CasadiFunction("f", [v, z], [y, jacobian(y, v)])
        expected = ([12.0, 4.0], [8.0 3.0; 0.0 1.0])
        @test Tuple(casadi_nonzeros(f(casadi.DM([1.5, 4.0]), casadi.DM(0, 1)))) == (expected[1], vec(expected[2]))
        for options in ((;), (; expand = false), (; force_SA = true))
            g = build_function(f; expression = Val{false}, options...)[1]
            @test g([1.5, 4.0], Float64[]) == expected
        end
    end
    # Each function of a chain returns one block per pair, a block without elements too.
    outer2(v, z) = (zeros(0, 2), zeros(0, 0), zeros(0, 2), zeros(0, 0),
                    [0.0 2.0; 0.0 0.0; 2.0 0.0; 0.0 0.0], zeros(4, 0), zeros(0, 2), zeros(0, 0))
    for derivative in ((outer1, outer2), ADTypes.AutoForwardDiff())
        y = callback(outer, "twice", (2, 0), ((0, 2), 2); jacobian = derivative)(v, z)[2]
        h = CasadiFunction("h", [v, z], [jacobian(jacobian(y[1], v), v)])
        @test build_function(h; expression = Val{false})[1]([1.5, 4.0], Float64[]) == [0.0 2.0; 2.0 0.0]
    end
end

@testset "a Julia function in a branch runs only when the branch is selected" begin
    runs = Ref(0)
    counted = callback(v -> (runs[] += 1; [v[1]^2, v[2]]), "counted", (2,), (2,))
    a, c = MX.sym("a", 2), MX.sym("c")
    f = CasADiCodegen.Function("f", [c, a], [casadi.if_else(c > 0, counted(a), 2 * a, true)])
    g = build_function(f; nonzeros = true, expression = Val{false})
    @test g([zeros(2)], ([0.0], [3.0, 4.0])) == [[6.0, 8.0]]
    @test runs[] == 0
    @test g([zeros(2)], ([1.0], [3.0, 4.0])) == [[9.0, 4.0]]
    @test runs[] == 1
end

# A runtime generated function is found again by the content of its code, and the content
# of two closures over equal arrays is equal.
@testset "two Julia functions with equal captured values stay apart" begin
    x = MX.sym("x", 1)
    f(p) = CasadiFunction("f", [x], [callback(v -> p[1] .* v, "law", (1,), (1,))(x)])
    for options in ((;), (; expand = false), (; nonzeros = true), (; force_SA = true))
        value(g) = options == (; nonzeros = true) ? g((zeros(1),), ([1.0],))[1] : g[1]([1.0])
        p, q = [1.0], [1.0]
        g, h = (build_function(f(r); expression = Val{false}, options...) for r in (p, q))
        q[1] = 5.0
        @test value(g) == [1.0]
        @test value(h) == [5.0]
    end
end

# Regression: a call took the sensitivities that an earlier call had left. The right side reads data
# that changes between two calls, and the last arguments of the integrator show which data it used.
@testset "sensitivities of an earlier call are not used again" begin
    rate, failing = Ref(1.0), Ref(false)
    decay = callback(v -> [-rate[] * v[1]], "decay", (1,), (1,); jacobian = v -> fill(-rate[], 1, 1))
    guard = callback(v -> failing[] ? error("the guard fails") : [v[1]], "guard", (1,), (1,))
    x, x0 = MX.sym("x", 1), MX.sym("x0", 1)
    F = integrator("F", Vern9(), Dict("x" => x, "ode" => decay(x)), 0.0, 1.0; abstol = 1e-12, reltol = 1e-12)
    # The state at one point and the Jacobian at another: no Jacobian takes the record of the state.
    apart = emitted_form(CasadiFunction("apart", [x0], [F(x0), jacobian(F(2 * x0), x0)]))
    # A call that throws between the integration of the state and the use of its sensitivities.
    guarded = emitted_form(CasadiFunction("guarded", [x0], [guard(F(x0)), jacobian(F(x0), x0)]))
    value(g, v) = g([zeros(1), zeros(1)], ([v],))[2][1]
    @test value(apart, 1.0) ≈ 2exp(-1.0) rtol = 1e-9
    failing[] = true
    @test_throws "the guard fails" value(guarded, 0.7)
    failing[] = false
    rate[] = 3.0
    @test value(apart, 0.5) ≈ 2exp(-3.0) rtol = 1e-9
    @test value(guarded, 0.7) ≈ exp(-3.0) rtol = 1e-9
end

# Regression: a generated function that a callback calls dropped the results that the outer call had kept for its sensitivities.
@testset "a nested call keeps the integrations of the outer call" begin
    runs = Ref(0)
    law = callback(v -> (runs[] += 1; [-v[1]]), "law", (1,), (1,); jacobian = v -> fill(-1.0, 1, 1))
    x, x0 = MX.sym("x", 1), MX.sym("x0", 1)
    F = integrator("F", Vern9(), Dict("x" => x, "ode" => law(x)), 0.0, 1.0; abstol = 1e-12, reltol = 1e-12)
    paired = emitted_form(CasadiFunction("paired", [x0], [F(x0), jacobian(F(x0), x0)]))
    failing = Ref(false)
    inner = callback(v -> (y = paired([zeros(1), zeros(1)], ([v[1]],))[1]; failing[] ? error("the inner call fails") : y), "inner", (1,), (1,))
    outer = emitted_form(CasadiFunction("outer", [x0], [F(x0), inner(2 * x0), jacobian(F(x0), x0)]))
    results = [zeros(1) for _ in 1:3]
    counted(f, n) = (runs[] = 0; f(results[1:n], ([0.7],)); runs[])
    one = counted(paired, 2)
    @test counted(outer, 3) <= 2.5 * one                     # two integrations: the outer call has one, and the inner call one
    @test reduce(vcat, results) ≈ [0.7, 1.4, 1.0] .* exp(-1.0) rtol = 1e-9
    failing[] = true
    @test_throws "the inner call fails" counted(outer, 3)
    failing[] = false
    @test counted(outer, 3) <= 2.5 * one
end

# y = [a x1 x2, x2^2 + z] with a sparse z; the Jacobian is a callback too.
struct Quadratic <: Callback; a::Float64; buffered::Bool; end
struct QuadraticJacobian <: Callback; a::Float64; buffered::Bool; end
const QuadraticType = Union{Quadratic,QuadraticJacobian}
const CORNER = casadi.Sparsity.triplet(2, 2, [1], [0])            # one nonzero, in the lower left corner
casadi.get_n_in(::Quadratic) = 2
casadi.get_n_in(::QuadraticJacobian) = 3
casadi.get_sparsity_in(::QuadraticType, i) = i == 1 ? CORNER : casadi.Sparsity.dense(2, 1)
casadi.get_sparsity_out(::Quadratic, i) = casadi.Sparsity.dense(2, 1)
casadi.get_n_out(::QuadraticJacobian) = 2
casadi.get_sparsity_out(::QuadraticJacobian, i) = i == 0 ? casadi.Sparsity.upper(2) : casadi.Sparsity.triplet(2, 4, [1], [1])
casadi.has_eval_buffer(q::QuadraticType) = q.buffered
casadi.eval_(q::Quadratic, arg) = (x = casadi.nonzeros(arg[1]); [[q.a * x[1] * x[2], x[2]^2 + casadi.nonzeros(arg[2])[1]]])
casadi.eval_buffer(q::Quadratic, arg, res) = ((x, z) = arg; res[1] .= (q.a * x[1] * x[2], x[2]^2 + z[1]); 0)
casadi.has_jacobian(::Quadratic) = true
casadi.get_jacobian(q::Quadratic, name, names_in, names_out, options) = callback(QuadraticJacobian(q.a, q.buffered), name, options)
casadi.eval_(q::QuadraticJacobian, arg) = (x = casadi.nonzeros(arg[1]); [[q.a*x[2] q.a*x[1]; 0.0 2x[2]], [0.0 0 0 0; 0 1 0 0]])
function casadi.eval_buffer(q::QuadraticJacobian, arg, res)       # CasADi gives `nothing` for a result that nothing reads
    x = arg[1]
    res[1] === nothing || (res[1] .= (q.a * x[2], q.a * x[1], 2x[2]))
    res[2] === nothing || (res[2] .= 1)
    0
end

struct FailingCallback <: Callback; buffered::Bool; value::Any; end
casadi.has_eval_buffer(c::FailingCallback) = c.buffered
casadi.eval_(c::FailingCallback, arg) = c.value
casadi.eval_buffer(c::FailingCallback, arg, res) = c.value

@testset "object of a subtype of Callback, buffered = $buffered" for buffered in (false, true)
    x, z = MX.sym("x", 2), MX.sym("z", CORNER)
    q = callback(Quadratic(3.0, buffered), "q")
    y = q(2x, z)
    f = CasadiFunction("f", [x, z], [y, jacobian(y, x), jacobian(y, z)])
    X, Z = [0.7, -1.3], [0.4]
    expected = [casadi.nonzeros(r) for r in f(casadi.DM(X), casadi.DM(CORNER, Z))]
    @test expected[1] ≈ [3 * 4 * X[1] * X[2], 4X[2]^2 + Z[1]]
    for expand in (true, false)
        out = [zeros(length(e)) for e in expected]
        emitted_form(f; expand)(out, (X, Z))
        @test out ≈ expected
    end
    @test_throws "named function" generate_julia(f, IOBuffer())
    values = emitted_form(CasadiFunction("v", [x, z], [y]))
    along(t) = (out = [zeros(typeof(t), 2)]; values(out, ([t, -1.3 * one(t)], Z)); out[1])
    if buffered
        @test ForwardDiff.derivative(along, X[1]) ≈ [12 * X[2], 0.0]
    else
        @test_throws "define eval_buffer" ForwardDiff.derivative(along, X[1])
    end
end

@testset "wrong results of a Callback object are errors" begin
    s = MX.sym("s")
    call(buffered, value, name = "wrong") = (c = callback(FailingCallback(buffered, value), name);
        emitted(CasadiFunction("f", [s], [c(s)]), [zeros(1)], ([1.5],))[1])
    @test_throws "failed with the code 3" call(true, 3)
    @test_throws "must return an integer" call(true, nothing)
    @test_throws "must return an integer" call(true, 0.5)
    @test call(true, 0.0) == [0.0]                           # CasADi takes it as success
    @test_throws "must return a vector with one entry per result" call(false, 2.0)
    @test_throws "must return a vector with one entry per result" call(false, (2.0,))
    @test_throws "must return 1 results, got 2" call(false, [1.0, 2.0])
    @test_throws "result 1 must have the size (1, 1), got (2, 1)" call(false, [[1.0, 2.0]])
    # Regression: the size of a result without nonzeros was not compared, and a BigFloat was rounded.
    empty = CasADiCodegen.Codegen.CallbackObject("empty", FailingCallback(false, [zeros(3)]), false, casadi.Sparsity[], [casadi.Sparsity(2, 2)])
    @test_throws "result 1 must have the size (2, 2), got (3, 1)" empty()
    scalar = casadi.Sparsity.dense(1, 1)
    one_result = CasADiCodegen.Codegen.CallbackObject("scalar", FailingCallback(false, [2.0]), false, [scalar], [scalar])
    @test one_result([1.0f0]) == one_result([1]) == [2.0]
    @test_throws "define eval_buffer" one_result([big(1.0)])
end

"The exponential of a small matrix as a Taylor series, for any number type."
function series_exponential(A)
    result = term = one(A)
    for k in 1:40
        term = term * A / k
        result += term
    end
    result
end

"The solution of the periodic Lyapunov equations from the linear system for all elements of all matrices."
function periodic_reference(As, Vs)
    K, N = length(As), length(As[1])
    T = promote_type(eltype(As[1]), eltype(Vs[1]))
    system, right = Matrix{T}(LinearAlgebra.I, N * K, N * K), zeros(T, N * K)
    for k in 1:K
        next = mod1(k + 1, K)
        system[(next-1)*N+1:next*N, (k-1)*N+1:k*N] .-= kron(As[k], As[k])
        right[(next-1)*N+1:next*N] .= vec(Vs[k] + Vs[k]') ./ 2
    end
    system \ right
end

@testset "expm" begin
    wave(n) = sin.((1:n) .* (1:n)' .+ 0.3)
    # One size of matrix for each approximant and for the squarings.
    for largest in (0.005, 0.1, 0.5, 1.5, 4.0, 60.0)
        A = MX.sym("A", 3, 3)
        X = largest * wave(3) / LinearAlgebra.opnorm(wave(3), 1)
        @test emitted(CasadiFunction("f", [A], [CasADiCodegen.expm(A)]), [zeros(9)], (vec(X),))[1] ≈ vec(exp(X)) rtol = 1e-13
    end
    A, t = MX.sym("A", 3, 3), MX.sym("t")
    z, point = [vec(A); t], [vec(wave(3)); 0.9]
    weights = cos.(reshape(1.0:9, 3, 3))
    Y = CasADiCodegen.expm(A, t)
    scalar = casadi.dot(MX(DM(weights)), Y)
    reference(z) = series_exponential(reshape(z[1:9], 3, 3) * z[10])
    f = CasadiFunction("f", [A, t], [Y, jacobian(Y, z), gradient(scalar, z), hessian(scalar, z)[1]])
    expected = (reference(point), ForwardDiff.jacobian(z -> vec(reference(z)), point), ForwardDiff.gradient(z -> sum(weights .* reference(z)), point),
                ForwardDiff.hessian(z -> sum(weights .* reference(z)), point))
    split_point = (point[1:9], point[10:10])
    out = map(e -> zeros(length(e)), collect(expected))
    emitted_form(f)(out, split_point)
    @test all(splat((a, b) -> isapprox(a, vec(b); rtol = 1e-12)), zip(out, expected))
    # The Julia function takes dual numbers, and the call allocates nothing after the first one.
    values = emitted_form(CasadiFunction("v", [A, t], [Y]))
    at(z) = (out = [similar(z, 9)]; values(out, (z[1:9], z[10:10])); out[1])
    @test ForwardDiff.jacobian(at, point) ≈ expected[2]
    out = [zeros(9)]
    measure(g, out, arg) = @allocated g(out, arg)
    measure(values, out, split_point)
    @test measure(values, out, split_point) == 0
    values(out, (fill(NaN, 9), [1.0]))
    @test all(isnan, out[1])
end

@testset "high derivatives of expm" begin
    # A Padé approximant of a low degree has the right value here, but not the right high derivatives.
    a = MX.sym("a")
    derivatives = accumulate((y, _) -> jacobian(y, a), 1:7; init = CasADiCodegen.expm(a))
    f = emitted_form(CasadiFunction("f", [a], [vcat(derivatives...)]))
    for x in (0.0, 0.0107, 1.77, 4.7)
        out = [zeros(7)]
        f(out, ([x],))
        @test out[1] ≈ fill(exp(x), 7) rtol = 1e-12
    end
end

@testset "expm of a badly scaled matrix" begin
    # exp(D * M / D) = D * exp(M) / D, for the matrix `M` of ones with exp(M) = I + (e^3 - 1) / 3 * M.
    scales = [1.0, 1e-5, 1e-10]
    X = scales ./ scales'
    expected = X .* (Matrix(LinearAlgebra.I, 3, 3) .+ (exp(3) - 1) / 3)
    A = MX.sym("A", 3, 3)
    out = emitted(CasadiFunction("f", [A], [CasADiCodegen.expm(A), casadi.densify(casadi.jtimes(casadi.vec(CasADiCodegen.expm(A)), casadi.vec(A), casadi.vec(A)))]),
                  [zeros(9), zeros(9)], (vec(X),))
    @test all(isapprox.(out[1], vec(expected); rtol = 1e-13))
    # The derivative in the direction A is A * exp(A).
    @test all(isapprox.(out[2], vec(X .* exp(3)); rtol = 1e-13))
end

@testset "expm of a matrix of numbers" begin
    t = MX.sym("t")
    A = [0.2 -1.0; 0.7 0.1]
    weights = [1.0 2.0; -0.5 3.0]
    Y = CasADiCodegen.expm(A, t)
    slope = jacobian(vec(Y), t)
    f = CasadiFunction("f", [t], [Y, slope, jacobian(slope, t), gradient(casadi.dot(MX(DM(weights)), Y), t)])
    X = exp(0.9A)
    out = emitted(f, [zeros(4), zeros(4), zeros(4), zeros(1)], ([0.9],))
    @test all(splat(≈), zip(out, (vec(X), vec(A * X), vec(A * A * X), [sum(weights .* (A * X))])))
    # Numbers alone give numbers.
    @test Matrix(CasADiCodegen.expm(DM(A), 0.9)) ≈ X
    # A source file holds the calls.
    P = CasADiCodegen.dplesol(Y / 4, Matrix(1.0LinearAlgebra.I, 2, 2))
    text = sprint(io -> generate_julia(CasadiFunction("f", [t], [Y, P]), io; module_name = :Gen))
    src = Module(:MatrixSource)
    Base.include_string(src, text)
    out = [zeros(4), zeros(4)]
    Base.invokelatest(src.Gen.f!, out, ([0.9],))
    @test out[1] ≈ vec(X) && out[2] ≈ periodic_reference([X / 4], [[1.0 0.0; 0.0 1.0]])
end

@testset "dplesol with $K matrices of size $n" for (K, n) in ((1, 3), (2, 2))
    As, Vs = [0.6 * sin.((1:n) .* (1:n)' .+ k) for k in 1:K], [cos.((1:n) .+ 2 * (1:n)' .+ k) for k in 1:K]
    A, V = [MX.sym("A$k", n, n) for k in 1:K], [MX.sym("V$k", n, n) for k in 1:K]
    joined(list) = reduce(vcat, map(vec, list))
    P, z, point = joined(CasADiCodegen.dplesol(A, V)), joined([A; V]), joined([As; Vs])
    weights = sin.(1.0:n^2*K)
    scalar = casadi.dot(MX(DM(weights)), P)
    f = CasadiFunction("f", [A; V], [P, jacobian(P, z), gradient(scalar, z), casadi.densify(hessian(scalar, z)[1])])
    matrices(z) = [reshape(z[(k-1)*n^2+1:k*n^2], n, n) for k in 1:2K]
    reference(z) = periodic_reference(matrices(z)[1:K], matrices(z)[K+1:2K])
    expected = (reference(point), ForwardDiff.jacobian(reference, point), ForwardDiff.gradient(z -> weights' * reference(z), point),
                ForwardDiff.hessian(z -> weights' * reference(z), point))
    out = map(e -> zeros(length(e)), collect(expected))
    emitted_form(f)(out, Tuple(map(vec, [As; Vs])))
    @test all(splat((a, b) -> isapprox(a, vec(b); rtol = 1e-11)), zip(out, expected))
    values = emitted_form(CasadiFunction("v", [A; V], [P]))
    at(z) = (out = [similar(z, n^2 * K)]; values(out, Tuple(map(vec, matrices(z)))); out[1])
    @test ForwardDiff.jacobian(at, point) ≈ expected[2]
    # An unstable product has a solution, too.
    @test at([4 .* joined(As); joined(Vs)]) ≈ periodic_reference(4 .* As, Vs)
end

@testset "wrong arguments of expm and dplesol are errors" begin
    a, s = MX.sym("a", 2, 2), SX.sym("s", 2, 2)
    @test_throws ArgumentError CasADiCodegen.expm(s)
    @test_throws "square matrix" CasADiCodegen.expm(MX.sym("b", 2, 3))
    @test_throws "scalar t" CasADiCodegen.expm(a, MX.sym("t", 2))
    @test_throws ArgumentError CasADiCodegen.dplesol(s, s)
    @test_throws "at least one" CasADiCodegen.dplesol([], [])
    @test_throws "one V for each A" CasADiCodegen.dplesol([a], [a, a])
    @test_throws "one size" CasADiCodegen.dplesol(a, MX.sym("b", 3, 3))
    # No solution exists for A = 1.
    @test !isfinite(Float64(CasADiCodegen.dplesol(1.0, 1.0)))
end
