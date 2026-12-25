# Right sides that switch on the state: the check of an integrator for operations whose
# derivatives miss the jump of the STM at the switching time, and the smooth helpers.
include("ode_helpers.jl")
using StaticArrays: SVector
using CasADiCodegen: Solvers, Solver, smooth_step, smooth_sign, smooth_abs, smooth_max, smooth_min
const K = CasADiCodegen.Codegen

"A model `x'' = u` whose `u` is the expression `law(x, b, t)`, with the parameter `b`."
function switched(law; quad = nothing)
    x, b, t = SX.sym("x", 2), SX.sym("b"), SX.sym("t")
    model = Dict{String,Any}("x" => x, "p" => b, "t" => t, "ode" => vcat(x[2], law(x, b, t)))
    quad === nothing || (model["quad"] = quad(x))
    model
end

@testset "an integrator warns about a switch on the state" begin
    on_state = switched((x, b, t) -> casadi.if_else(x[1] < 1, SX(1.0), b * x[1]))
    @test_logs (:warn, r"integrator \"F\".*OP_LT: 1 jump") integrator("F", Vern9(), on_state, 0.0, 2.0; TIGHT...)
    @test_throws ArgumentError integrator("F", Vern9(), on_state, 0.0, 2.0; nonsmooth = :error, TIGHT...)
    @test_throws ArgumentError integrator("F", Vern9(), on_state; nonsmooth = :sometimes, TIGHT...)
    # A switch at a fixed time, one on the parameters only, and a guard of an equality do not move with the state.
    @test_logs integrator("F", Vern9(), switched((x, b, t) -> casadi.if_else(t < 1, SX(1.0), b)), 0.0, 2.0; TIGHT...)
    @test_logs integrator("F", Vern9(), switched((x, b, t) -> casadi.if_else(b < 1, SX(1.0), b)), 0.0, 2.0; TIGHT...)
    @test_logs integrator("F", Vern9(), switched((x, b, t) -> casadi.if_else(x[1] == 0, SX(0.0), 1 / x[1])), 0.0, [1.0, 2.0]; TIGHT...)
    # A kink leaves the first derivatives right.
    kinked = switched((x, b, t) -> b; quad = x -> abs(x[1]))
    @test_logs (:warn, r"\"quad\".*OP_FABS: 1 kink.*order 2") integrator("F", Vern9(), kinked; TIGHT...)
end

@testset "a replaced integrator of CasADi warns in generated code" begin
    x, b = MX.sym("x", 2), MX.sym("b")
    model = Dict("x" => x, "p" => b, "ode" => vcat(x[2], casadi.if_else(x[1] < 1, MX(1.0), b)))
    native = integrator("bounce", "cvodes", model, 0.0, 2.0)
    f = CasADiCodegen.Function("f", [x, b], [native(x, MX(0, 1), b, MX(), MX(), MX(), MX())[1]])
    ode = Solver(Vern9(); TIGHT...)
    @test_logs (:warn, r"integrator \"bounce\"") match_mode = :any K.algorithm(f; expand = false, solvers = Solvers(; ode))
    @test_logs K.algorithm(f; expand = false, solvers = Solvers(; ode, nonsmooth = :ignore))
    @test_throws ArgumentError K.algorithm(f; expand = false, solvers = Solvers(; ode, nonsmooth = :error))
end

@testset "nonsmooth_operations finds the switches on chosen inputs" begin
    x, p = SX.sym("x", 2), SX.sym("p")
    inner = CasADiCodegen.Function("inner", [x, p], [casadi.sign(x[1]) + casadi.fmin(p, SX(2.0)) * x[2]], ["x", "p"], ["r"])
    X, P = MX.sym("x", 2), MX.sym("p")
    outer = CasADiCodegen.Function("outer", [X, P], [inner(X, P)], ["x", "p"], ["r"])
    @test CasADiCodegen.nonsmooth_operations(outer; inputs = ["x"]) == [:OP_SIGN => 1]
    @test CasADiCodegen.nonsmooth_operations(outer; inputs = [1], expand = false) == [:OP_SIGN => 1]
    @test sort(CasADiCodegen.nonsmooth_operations(outer)) == [:OP_FMIN => 1, :OP_SIGN => 1]
    # One input by itself, by name or by place.
    @test CasADiCodegen.nonsmooth_operations(outer; inputs = "x") == CasADiCodegen.nonsmooth_operations(outer; inputs = 1) == [:OP_SIGN => 1]
    @test_throws ArgumentError CasADiCodegen.nonsmooth_operations(outer; inputs = ["y"])
    # Regression: a short-circuit if_else counted twice in the matrix scan, at its comparison and at its Switch.
    a = MX.sym("a")
    ff = CasADiCodegen.Function("ff", [a], [casadi.if_else(a[1] > 0, 2a, 3a, true)])
    A = MX.sym("A", 1, 3)
    mapped = CasADiCodegen.Function("g", [A], [casadi.map(ff, 3)(A)])
    @test CasADiCodegen.nonsmooth_operations(mapped; expand = false) == [:OP_LT => 1]
end

@testset "smooth helpers, $kind" for kind in (:tanh, :algebraic)
    width = 1e-3
    @test smooth_step(0.0, width; kind) == 0.5 && smooth_abs(0.0, width; kind) == 0.0 && smooth_max(0.7, 0.7, width; kind) == 0.7
    s = range(-1, 1; length = 4001)
    @test maximum(abs.(smooth_abs.(s, width; kind) .- abs.(s))) <= 0.31 * width
    @test smooth_sign(1.0, width; kind) ≈ 1 atol = (kind === :tanh ? 1e-12 : 1e-6)
    @test smooth_min(-0.3, 0.4, width; kind) ≈ -0.3 atol = width
    # Symbolic expressions with a symbolic width, evaluated by CasADi, give the numbers.
    @testset "$T" for T in (SX, MX)
        a, b, w = T.sym("a"), T.sym("b"), T.sym("w")
        values = [smooth_step(a, w; kind), smooth_sign(a, w; kind), smooth_abs(a, w; kind), smooth_max(a, b, w; kind), smooth_min(a, 0.2, w; kind)]
        f = CasADiCodegen.Function("f", [a, b, w], values)
        expected = [smooth_step(0.3, 0.1; kind), smooth_sign(0.3, 0.1; kind), smooth_abs(0.3, 0.1; kind), smooth_max(0.3, -0.5, 0.1; kind), smooth_min(0.3, 0.2, 0.1; kind)]
        @test reduce(vcat, casadi_eval(f, 0.3, -0.5, 0.1)) ≈ expected rtol = 1e-14
    end
end

@testset "smooth helpers: derivative and contracts" begin
    @test ForwardDiff.derivative(s -> smooth_step(s, 0.01), 0.0) ≈ 1 / (2 * 0.01)
    @test_throws ArgumentError smooth_step(0.1, 0.0)
    @test_throws ArgumentError smooth_sign(0.1, 0.1; kind = :cubic)
end

# A switched right side with `modes`: the thrust m of x'' = m is +1 where S = 1 - x > 0 and -1
# beyond. The integrator finds each switch as an event, so the derivatives have the jump of the
# STM at the switching time. Oracle: the closed form with one switch, differentiated by ForwardDiff.
"The state at the time `T` from z = (x0, v0) with x0 < 1, with one switch where x reaches 1."
function bang(z, T)
    x0, v0 = z
    vs = sqrt(v0^2 + 2 * (1 - x0))
    τ = T - (vs - v0)
    [1 + vs * τ - τ^2 / 2, vs - τ]
end
"The double integrator with the mode `m` as its thrust, and its switching function."
function thrust_model(; written = m -> m)
    x, m = SX.sym("x", 2), SX.sym("m")
    Dict{String,Any}("x" => x, "ode" => vcat(x[2], written(m))), m => 1 - x[1]
end

@testset "modes: fixed times, the jump of the STM, the initial mode" begin
    model, modes = thrust_model()
    F = @test_logs integrator("F", Vern9(), model, 0.0, 2.0; modes, switches = 2, TIGHT...)
    @test [casadi.name_out(F, j) for j in 0:casadi.n_out(F)-1] == ["xf"]
    x0 = MX.sym("x0", 2)
    xf = F(x0)
    f = build_function(CasADiCodegen.Function("f", [x0], [xf, jacobian(xf, x0)]); nonzeros = true, expression = Val{false})
    emitted(v) = (res = [zeros(2), zeros(4)]; f(res, (v,)); res)
    z = [0.0, 0.0]
    stm = ForwardDiff.jacobian(v -> bang(v, 2.0), z)
    @test closeto(emitted(z), [bang(z, 2.0), vec(stm)], 1e-9)
    @test maximum(abs, stm - [1 2; 0 1]) > 0.1                  # the product of the flows without the jump
    # The second derivatives, from CasADi, which differentiates the same graph as the generated code.
    hessian = CasADiCodegen.Function("hessian", [x0], [jacobian(jacobian(xf[1], x0), x0)])
    @test closeto(casadi_eval(hessian, z), [vec(ForwardDiff.hessian(v -> bang(v, 2.0)[1], z))], 1e-9)
    # Beyond the surface the mode is -1; on the surface, the mode whose flow leaves it.
    @test closeto(emitted([1.5, 1.0])[1:1], [[1.5, -1.0]], 1e-9)
    @test closeto(emitted([1.0, 2.0])[1:1], [[3.0, 0.0]], 1e-9)
    # Dual numbers through the generated code take the derivatives of the event times too.
    if EXHAUSTIVE
        g = build_function(CasADiCodegen.Function("g", [x0], [xf]); nonzeros = true, expression = Val{false})
        final(v) = (res = [zeros(eltype(v), 2)]; g(res, (v,)); res[1])
        @test isapprox(ForwardDiff.jacobian(final, z), stm; atol = 1e-8)
    end
end

@testset "modes: free times, switch times, the bound and a vector of times" begin
    model, modes = thrust_model(written = m -> casadi.if_else(m > 0, SX(1.0), SX(-1.0)))   # a test of the mode does not warn
    G = @test_logs integrator("G", Vern9(), model; modes, switches = 1, switch_times = true, TIGHT...)
    @test [casadi.name_out(G, j) for j in 0:casadi.n_out(G)-1] == ["xf", "ts", "ns"]
    x0, tf = MX.sym("x0", 2), MX.sym("tf")
    out = G(x0, MX(0.0), tf)
    g = CasADiCodegen.Function("g", [x0, tf], [out[1], out[2], out[3], jacobian(out[2], x0)])
    switch_time(v) = sqrt(v[2]^2 + 2 * (1 - v[1])) - v[2]
    z = [0.0, 0.0]
    @test closeto(ode_emitted(g, (z, [2.0])), [bang(z, 2.0), [sqrt(2)], [1.0], ForwardDiff.gradient(switch_time, z)], 1e-9)
    # Over [0, 6] the state crosses x = 1 twice, more than the bound.
    @test_throws "raise switches" ode_emitted(g, (z, [6.0]))
    # A vector of times, on both sides of t0, carries the mode from one time to the next.
    H = integrator("H", Vern9(), model, 0.0, [2.0, 0.5, -0.5, 1.0]; modes, switches = 2, TIGHT...)
    h = CasADiCodegen.Function("h", [x0], [H(x0)])
    @test closeto(ode_emitted(h, (z,)), [[bang(z, 2.0); [0.125, 0.5]; [0.125, -0.5]; [0.5, 1.0]]], 1e-9)
end

@testset "modes: a sliding arc, the user's events, and the contracts" begin
    # x' = 1/2 - m with S = x: from x = 1 the flow reaches 0, and beyond it points back.
    y, n = SX.sym("y"), SX.sym("n")
    slide = integrator("slide", Vern9(), Dict("x" => y, "ode" => 0.5 - n), 0.0, 4.0; modes = n => y, switches = 3, TIGHT...)
    y0 = MX.sym("y0")
    @test_throws "slide" ode_emitted(CasADiCodegen.Function("s", [y0], [slide(y0)]), ([1.0],))
    # Two switching functions on one surface change their sign at the same time: both modes switch there.
    # From rest, z'' = 1 to z = 1 at the time sqrt(2), and z'' = -1 after it.
    z, w = SX.sym("z", 2), SX.sym("w", 2)
    twice = integrator("twice", Vern9(), Dict("x" => z, "ode" => vcat(z[2], (w[1] + w[2]) / 2)), 0.0, 2.0;
                       modes = w => vcat(1 - z[1], 1 - z[1]), switches = 2, TIGHT...)
    z0 = MX.sym("z0", 2)
    both = CasADiCodegen.Function("t", [z0], [twice(z0), casadi.jacobian(twice(z0), z0)])
    @test closeto(casadi_eval(both, [0.0, 0.0]), [[4 * sqrt(2) - 4, 2 * sqrt(2) - 2], [3 - 2 * sqrt(2), -sqrt(2), 2 * sqrt(2) - 2, -1.0]], 1e-8)
    # An event function of the user beside the switch, at v = -1/2 after it. The integration ends
    # there, before the transition of the user, and the results are those without modes.
    model, modes = thrust_model()
    x = model["x"]
    model["zero"], model["transition"] = x[2] + 0.5, vcat(x[1], -x[2])
    E = integrator("E", Vern9(), model; modes, switches = 2, TIGHT...)
    @test [casadi.name_out(E, j) for j in 0:casadi.n_out(E)-1] == ["xf", "te"]
    x0 = MX.sym("x0", 2)
    out = E(x0, MX(0.0), MX(10.0))
    τ = sqrt(2) + 0.5
    @test closeto(ode_emitted(CasADiCodegen.Function("e", [x0], [out[1], out[2]]), ([0.0, 0.0],)),
                  [[1 + sqrt(2) * τ - τ^2 / 2, -0.5], [2 * sqrt(2) + 0.5]], 1e-9)
    # With `terminal = false` the transition turns v to +1/2, and the integration goes on to tf
    # through a second switch, at 3√2 + 1 with v = -√2. The next crossing of v = -1/2, after
    # the event that `events` counts, has no effect.
    W = integrator("W", Vern9(), model; modes, switches = 3, terminal = false, switch_times = true, TIGHT...)
    @test [casadi.name_out(W, j) for j in 0:casadi.n_out(W)-1] == ["xf", "te", "ts", "ns"]
    rest = 5 - 3 * sqrt(2)                                  # from the second switch to tf = 6
    @test closeto(ode_emitted(CasADiCodegen.Function("w", [x0], collect(W(x0, MX(0.0), MX(6.0)))), ([0.0, 0.0],)),
                  [[1 - sqrt(2) * rest + rest^2 / 2, rest - sqrt(2)], [2 * sqrt(2) + 0.5], [sqrt(2), 3 * sqrt(2) + 1, 6.0], [2.0]], 1e-9)
    # The mode is a symbol of its own, the surface does not depend on it, and the bound needs modes.
    m, n2 = x[1], SX.sym("n")
    plain = Dict("x" => x, "ode" => vcat(x[2], SX(1.0)))
    @test_throws ArgumentError integrator("bad", Vern9(), plain, 0.0, 1.0; modes = m => 1 - x[1], switches = 1, TIGHT...)
    @test_throws ArgumentError integrator("bad", Vern9(), plain, 0.0, 1.0; modes = n2 => 1 - x[1] + n2, switches = 1, TIGHT...)
    @test_throws ArgumentError integrator("bad", Vern9(), plain, 0.0, 1.0; switches = 1, TIGHT...)
    @test_throws ArgumentError integrator("bad", Vern9(), plain, 0.0, [1.0]; modes = n2 => 1 - x[1], switches = 1, switch_times = true, TIGHT...)
end

# Regression: after a switch the next search for an event started next to the root it had just
# passed, with the step of earlier calls, so a search could stop short of its final time and lose
# a switch, or give a wrong Jacobian, depending on the calls before it. Oracle: a central difference.
@testset "modes: a call does not depend on the calls before it" begin
    x, a, t, m = SX.sym("x", 2), SX.sym("a"), SX.sym("t"), SX.sym("m", 2)
    model = Dict{String,Any}("x" => x, "p" => a, "t" => t, "ode" => vcat(x[2] + 0.1 * m[2], a * m[1]),
                             "quad" => m[1] * x[1]^2 + m[2] * x[2] * a)
    F = integrator("B", Vern9(), model, 0.0, 3.0; modes = m => vcat(0.1 * t - x[1], x[2] - 0.5), switches = 8, TIGHT...)
    x0, p = MX.sym("x0", 2), MX.sym("a")
    out = F(x0, p)
    y = vcat(out[1], out[2])
    # CasADi evaluates the graph that the generated code runs, with the same solvers, at a smaller cost of compilation.
    g = CasADiCodegen.Function("g", [x0, p], [y, jacobian(y, vcat(x0, p))])
    call(v) = casadi_eval(g, v[1:2], v[3])
    h, base = 1e-5, [-0.1, 0.2, 1.0]
    for v in (base, base + [1e-4, 0, 0], base, base + [0, 1e-4, 0], base)
        jac = call(v)[2]
        central = reduce(hcat, [(call(v + h * e)[1] - call(v - h * e)[1]) / 2h for e in eachcol([1.0 0 0; 0 1 0; 0 0 1])])
        @test isapprox(reshape(jac, 3, 3), central; rtol = 1e-6, atol = 1e-6)
    end
    # The same model with the modes as states and the switches written as events of the user: 8 events in each call.
    X, b, τ = SX.sym("X", 4), SX.sym("a"), SX.sym("t")
    n, M = X[1:2], X[3:4]
    S = vcat(0.1 * τ - n[1], n[2] - 0.5)
    hand = Dict{String,Any}("x" => X, "p" => b, "t" => τ, "ode" => vcat(n[2] + 0.1 * M[2], b * M[1], SX(0.0), SX(0.0)),
                            "zero" => casadi.times(M, S), "transition" => hcat(vcat(n, -M[1], M[2]), vcat(n, M[1], -M[2])))
    H = integrator("H", Vern9(), hand; direction = -1, events = 9, exact = false, TIGHT...)
    events(v) = only(last(casadi_eval(H, [v[1:2]; sign(-v[1]); sign(v[2] - 0.5)], v[3], 0.0, 3.0)))
    @test [events(v) for v in (base, base + [1e-4, 0, 0], base + [1e-4, 0, 0], base, base + [0, 1e-4, 0], base)] == fill(8.0, 6)
end

# The graph transform `smoothed`: each switch on the chosen inputs becomes a smooth form of
# width ε. Oracles: the smooth model written by hand, and the original model away from switches.
using CasADiCodegen: smoothed

"The values of the expressions `values` of the symbols `symbols` at the numbers `point`."
evaluated(symbols, values, point...) = reduce(vcat, casadi_eval(CasADiCodegen.Function("e", symbols, values), point...))

@testset "smoothed replaces switches by smooth forms" begin
    x, q, w = SX.sym("x"), SX.sym("q"), SX.sym("w")
    S = x^2 - 0.5
    signs = [smoothed(casadi.if_else(S > 0, SX(1.0), SX(-1.0)), w), smoothed(sign(S), w), smoothed(sign(S), w; kind = :algebraic)]
    s = 0.7^2 - 0.5
    @test evaluated([x, w], signs, 0.7, 0.03) ≈ [tanh(s / 0.03), tanh(s / 0.03), s / hypot(s, 0.03)] rtol = 1e-14
    # Nested switches converge to the original away from their surfaces.
    nested = casadi.if_else(casadi.logic_and(q > 0, S > 0), casadi.fmin(casadi.fmax(2 * S, SX(0.0)), SX(1.0)), SX(0.0))
    @test abs(evaluated([x, q, w], [smoothed(nested, w)], 0.8, 0.3, 1e-6)[1] - 2 * (0.8^2 - 0.5)) < 1e-6
    # The soft condition is exactly 0 far from the surface, so a branch that is NaN there stays out.
    @test isfinite(evaluated([x, w], [smoothed(casadi.if_else(x > 0, sqrt(x), SX(0.0)), w)], -1.0, 1e-3)[1])
end

# Regression, issue #4: MX folds a product with an `if_else_zero` node into a new node, so
# the inner `if_else` of a nested one stayed a switch on a soft condition.
@testset "smoothed of a nested if_else, $T" for T in (SX, MX)
    l, w = T.sym("l"), T.sym("w")
    e = casadi.if_else(l > 1, T(-1.0), casadi.if_else(l < -1, T(1.0), T(0.0)))
    f = CasADiCodegen.Function("f", [l], [e])
    # The table of `smoothed`: if_else(c, a, b) becomes c a + (1 - c) b.
    function by_hand(lv, wv)
        c1, c2 = smooth_step(lv - 1, wv), smooth_step(-1 - lv, wv)
        -c1 + (1 - c1) * c2
    end
    points = ((0.0, 1.0), (-3.0, 1.0), (-1.0, 0.5), (2.0, 2.0))
    @test [only(evaluated([l, w], [smoothed(e, w)], p...)) for p in points] ≈ [by_hand(p...) for p in points] rtol = 1e-14
    @test [only(reduce(vcat, casadi_eval(smoothed(f), p...))) for p in points] ≈ [by_hand(p...) for p in points] rtol = 1e-14
end

@testset "smoothed keeps shared subexpressions" begin
    x, p = SX.sym("x", 2), SX.sym("p")
    e = sign(x[1] - p)
    f = CasADiCodegen.Function("f", [x, p], [e * (x[2] + k) for k in 1:50])
    @test casadi.n_instructions(smoothed(f)) < 2 * casadi.n_instructions(f)
end

@testset "smoothed keeps switches off the chosen inputs, and refuses a test of a soft value" begin
    x, y, p, w = SX.sym("x", 2), SX.sym("y"), SX.sym("p"), SX.sym("w")
    r = sqrt(x[1]^2 + x[2]^2)
    guarded = casadi.if_else(r == 0, SX(0.0), x[1] / r) + sign(p)       # an equality, and a switch on p only
    @test evaluated([x, p, w], [smoothed(guarded, w; inputs = x)], [0.0, 0.0], 0.5, 1.0) == [1.0]
    floored = CasADiCodegen.Function("g", [x], [floor(x[1]) + abs(x[2])])
    @test CasADiCodegen.nonsmooth_operations(smoothed(floored)) == [:OP_FLOOR => 1]
    @test_throws ArgumentError smoothed(casadi.if_else((x[1] > 0) + (y > 0), SX(1.0), SX(-1.0)), w)
    @test_throws ArgumentError smoothed((x[1] > 0) * (y > 0) == 1, w)
    @test_throws ArgumentError smoothed(sign(x[1]), MX.sym("w"))
    @test_throws ArgumentError smoothed(CasADiCodegen.Function("g", [x, w], [sign(x[1])], ["x", "width"], ["r"]))
end

# Regression: an element index that is a smoothed value was truncated, so the element of the other side was read.
@testset "smoothed refuses a soft value as an element index" begin
    x, v, w = MX.sym("x"), MX.sym("v", 2), MX.sym("w")
    condition = x > 0
    @test_throws "OP_GETNONZEROS_PARAM" smoothed(casadi.get_nz(v, false, condition), w)
    @test_throws "OP_FIND" smoothed(casadi.find(condition * v), w)
    changed(value, place) = (y = 1 * v; casadi.set_nz(y, value, false, place); y)
    @test_throws "OP_SETNONZEROS_PARAM" smoothed(changed(x, condition), w)
    # A soft value that is read or written at a plain index stays allowed.
    k = MX.sym("k")
    @test evaluated([x, v, k, w], [smoothed(changed(abs(x), k), w; inputs = x)], -1.0, [10.0, 20.0], 1.0, 1e-3) == [10.0, 1.0]
    read = smoothed(casadi.get_nz(condition * v, false, k), w; inputs = x)
    @test evaluated([x, v, k, w], [read], 1.0, [10.0, 20.0], 1.0, 1e-3) == [20.0]
end

@testset "smoothed of an MX function with a call" begin
    xs, ps = SX.sym("x", 2), SX.sym("p")
    inner = CasADiCodegen.Function("inner", [xs, ps], [sign(xs[1]) * ps + xs[2]])
    x, p = MX.sym("x", 2), MX.sym("p")
    f = CasADiCodegen.Function("f", [x, p], [casadi.if_else(x[2] < p, inner(x, p), MX(0.0)), abs(x[1])], ["x", "p"], ["a", "b"])
    g = smoothed(f)
    @test casadi.name(g) == "f_smoothed" && [casadi.name_in(g, i) for i in 0:2] == ["x", "p", "width"] && [casadi.name_out(g, j) for j in 0:1] == ["a", "b"]
    expanded = smoothed(casadi.expand(f))
    point = ([0.2, -0.1], 0.3, 0.1)
    @test reduce(vcat, casadi_eval(g, point...)) ≈ reduce(vcat, casadi_eval(expanded, point...)) rtol = 1e-14
    @test isempty(CasADiCodegen.nonsmooth_operations(g))
    # CasADi accepts no two underscores in a row, in the name of `f` or of a function that it calls.
    a = SX.sym("a")
    named = CasADiCodegen.Function("f_", [p], [CasADiCodegen.Function("inner_", [a], [sign(a)])(p)])
    @test casadi.name(smoothed(named)) == "f_smoothed"
    # The expression form of MX.
    w = MX.sym("w")
    @test evaluated([x, w], [smoothed(abs(x[1]), w)], [0.2, 0.0], 0.1) ≈ [0.2 * tanh(2)] rtol = 1e-14
end

# Continuation in the width: each solve starts from the root of the one before.
using SimpleNonlinearSolve: SimpleNewtonRaphson

@testset "natural_continuation follows the root as the width falls" begin
    z, w = SX.sym("z"), SX.sym("width")
    R = CasADiCodegen.Function("r", [z, w], [smooth_abs(z - 1, w) - 0.5], ["z", "width"], ["r"])
    problem = SciMLBase.NonlinearProblem(SciMLBase.NonlinearFunction(R), [3.0], [1.0])
    path = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1, 0.01, 1e-3]; parameter = 1, abstol = 1e-12)
    @test first.(path) == [1.0, 0.1, 0.01, 1e-3] && abs(last(path).second.u[1] - 1.5) < 1e-6
    named = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1, 0.01, 1e-3]; parameter = :width, abstol = 1e-12)
    @test last(named).second.u == last(path).second.u
    @test last(CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1]; parameter = "width", abstol = 1e-12)).second.u ==
          last(CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1]; parameter = :width, abstol = 1e-12)).second.u
end

@testset "natural_continuation tries intermediate values" begin
    # Newton on tanh((z - 1)/ε) = 1/2 diverges from a start more than about ε from the root.
    z, w = SX.sym("z"), SX.sym("width")
    R = CasADiCodegen.Function("r", [z, w], [smooth_sign(z - 1, w) - 0.5], ["z", "width"], ["r"])
    problem = SciMLBase.NonlinearProblem(SciMLBase.NonlinearFunction(R), [1.5], [1.0])
    path = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1]; parameter = 1, abstol = 1e-12)
    @test length(path) > 2 && first(last(path)) == 0.1 && SciMLBase.successful_retcode(last(path).second)
    @test last(path).second.u[1] ≈ 1 + 0.1 * atanh(0.5) rtol = 1e-12
    stopped = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [1.0, 0.1]; parameter = 1, halvings = 0)
    @test first.(stopped) == [1.0, 0.1] && !SciMLBase.successful_retcode(last(stopped).second)
    @test_throws ArgumentError CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), Float64[]; parameter = 1)
    tupled = SciMLBase.NonlinearProblem((u, q) -> u .- q[1], [1.0], (1.0,))
    @test_throws ArgumentError CasADiCodegen.natural_continuation(tupled, SimpleNewtonRaphson(), [0.5]; parameter = 1)
end

@testset "natural_continuation keeps the number type of the parameter" begin
    for p in (Float32[1], SVector{1}(1.0f0))
        problem = SciMLBase.NonlinearProblem((u, q) -> u .- q[1], [0.0], p)
        path = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [0.1]; parameter = 1)
        value, solution = only(path)
        @test value == Float64(0.1f0) == solution.prob.p[1] && solution.prob.p isa typeof(p)
        @test solution.u[1] ≈ value
    end
end

@testset "natural_continuation: intermediate values of very large and very small parameters" begin
    # The residual has no real root, so each solve fails and the values are those of the attempts.
    function requested(start, target)
        values = Float64[]
        residual(u, q) = (q[1] in values || push!(values, q[1]); u .^ 2 .+ 1)
        problem = SciMLBase.NonlinearProblem(residual, [0.0], [start])
        path = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), [target]; parameter = 1, halvings = 2)
        @test !SciMLBase.successful_retcode(last(path).second) && first(last(path)) == last(values)
        values
    end
    @test requested(1e200, 1e220) ≈ [1e220, 1e210, 1e205]
    @test requested(1e-200, 1e-220) ≈ [1e-220, 1e-210, 1e-205]
    @test requested(-1.5e308, -1.0e308) ≈ [-1.0e308, -1.25e308, -1.375e308]
    @test requested(1.0, nextfloat(1.0)) == [nextfloat(1.0)]
end

@testset "smoothed of a mapped function and of conditions with structural zeros" begin
    x, w, Y = MX.sym("x", 3), MX.sym("w"), MX.sym("Y", 3, 2)
    f = CasadiFunction("f", [x], [casadi.if_else(x[1] > x[2], x, 2x)])
    points = [0.4 -0.3; 0.1 0.2; 5.0 7.0]
    smooth = evaluated([Y, w], [smoothed(casadi.map(f, 2)(Y), w)], points, 1e-3)
    @test reshape(smooth, 3, 2) ≈ points .* [1 2] rtol = 1e-14
    # CasADi projects the condition to the pattern of the sparse operand.
    s = MX.sym("s", casadi.triplet(casadi.Sparsity, 2, 2, [0, 1], [0, 1]))
    values = [0.2 0; 0 0.9]
    @test evaluated([s, w], [casadi.densify(smoothed(casadi.if_else(s < 0.5, s, 2s), w))], values, 1e-3) ≈ [0.2, 0, 0, 1.8] rtol = 1e-14
end

@testset "smoothed of a map of another function than an SX or MX function" begin
    x, w = MX.sym("x"), MX.sym("w")
    f = CasadiFunction("f", [x], [x * abs(x)])
    pair, Y = casadi.map(f, 2), MX.sym("Y", 1, 4)
    points = [-1.0 2.0 -3.0 4.0]
    for nested in (casadi.map(f, 4, "thread", 2), casadi.map(pair, 2))
        @test evaluated([Y, w], [smoothed(nested(Y), w)], points, 1e-3) ≈ vec(points .* abs.(points)) rtol = 1e-14
        @test isempty(CasADiCodegen.nonsmooth_operations(CasadiFunction("s", [Y, w], [smoothed(nested(Y), w)])))
    end
    # A solver stays as it is, as in a call without `map`; the switch around it is rewritten.
    z = MX.sym("z")
    root = casadi.rootfinder("root", "newton", CasadiFunction("r", [z, x], [z - x]))
    mapped = smoothed(abs(casadi.map(root, 4)(MX(zeros(1, 4)), Y)), w)
    @test CasADiCodegen.nonsmooth_operations(CasadiFunction("s", [Y, w], [mapped]); expand = false) == []
end

# CasADi writes each block of a concatenated result with an instruction of its own.
@testset "smoothed of an MX function with a concatenated result" begin
    x, u = MX.sym("x", 2), MX.sym("u", 2)
    casadi_results(f, args...) = (r = f(map(casadi.DM, args)...); r isa casadi.DM ? [r] : r)
    value(f, args...) = casadi.nonzeros(casadi.densify(only(casadi_results(smoothed(f), args...))))
    blocks = CasadiFunction("blocks", [x], [CasADiCodegen.vcat(x[2], -abs(x[1]))])
    @test value(blocks, [1.0, 3.0], 1e-3) ≈ [3, -1] rtol = 1e-14
    square = CasadiFunction("square", [x], [reshape(CasADiCodegen.vcat(abs(x), 2x), 2, 2)])
    @test value(square, [-1.0, 3.0], 1e-3) ≈ [1, 3, -2, 6] rtol = 1e-14
    row = CasadiFunction("row", [x], [reshape(abs(x), 1, 2)])
    @test size(only(casadi_results(smoothed(row), [-1.0, 3.0], 1e-3))) == (1, 2)
    diagonal = CasadiFunction("diagonal", [x], [casadi.diagcat([abs(x[1]), x[2]])])
    @test value(diagonal, [-1.0, 3.0], 1e-3) ≈ [1, 0, 0, 3] rtol = 1e-14
    # The caller switches on a block that is not the last one of the callee.
    partial = CasadiFunction("partial", [x], [CasADiCodegen.vcat(2x[1], MX(2.0))])
    caller = CasadiFunction("caller", [u], [CasADiCodegen.vcat(abs(partial(u)[1]), blocks(u))])
    @test value(caller, [-1.0, 3.0], 1e-3) ≈ [2, 3, -1] rtol = 1e-14
    @test isempty(CasADiCodegen.nonsmooth_operations(smoothed(caller)))
    s = MX.sym("s")
    step = CasadiFunction("step", [s, u], [s + abs(u[1]), CasADiCodegen.vcat(abs(s), u[2])])
    states = casadi_results(smoothed(casadi.mapaccum(step, 3)), [1.0], [-1.0 2 -3; 4 5 6], 1e-3)
    @test casadi.nonzeros(states[1]) ≈ [2, 4, 7] rtol = 1e-14
    @test casadi.nonzeros(states[2]) ≈ [1, 4, 2, 5, 4, 6] rtol = 1e-14
end

@testset "smooth_max and smooth_min with a large or an infinite operand" begin
    for kind in (:tanh, :algebraic)
        @test CasADiCodegen.smooth_min(1.234, 1e20, 1e-3; kind) == 1.234
        @test CasADiCodegen.smooth_max(-1e20, 1.234, 1e-3; kind) == 1.234
    end
    @test CasADiCodegen.smooth_min(1.0, Inf, 0.1) == 1.0
    @test ForwardDiff.derivative(x -> CasADiCodegen.smooth_max(x, -Inf, 0.1), 2.0) == 1.0
    @testset "$T" for T in (SX, MX)
        x, bound, w = T.sym("x"), T.sym("bound"), T.sym("w")
        r = CasADiCodegen.smoothed(min(x, bound), w)
        f = CasadiFunction("f", [x, bound, w], [r, casadi.gradient(r, x)])
        @test dense_values.(f(1.234, Inf, 1e-3)) == ([1.234], [1.0])
    end
end

@testset "smoothed conditions, $T" for T in (SX, MX)
    x, y, w = T.sym("x"), T.sym("y"), T.sym("w")
    at(e, values...) = dense_values(CasadiFunction("f", [x, y, w], [e])(values...))
    # The condition on x is exactly 1, so the branch that is NaN stays out for each y.
    either = CasADiCodegen.smoothed(casadi.if_else(casadi.logic_or(x > 0, y > 0), T(1.0), sqrt(-x)), w)
    @test all(only(at(either, 5.0, v, 0.1)) == 1 for v in -0.5:0.025:0.5)
    # Only the chosen operand of copysign becomes smooth.
    by_magnitude = CasADiCodegen.smoothed(casadi.copysign(x, y), w; inputs = x)
    @test only(at(by_magnitude, 2.0, -0.01, 0.1)) ≈ -2
    by_sign = CasADiCodegen.smoothed(casadi.copysign(y, x), w; inputs = x)
    @test only(at(by_sign, 2.0, -0.01, 0.1)) ≈ 0.01
    # Copies of a condition, and a condition beside a constant or a test of a kept input.
    ones_zeros(n) = (T(ones(n)), T(zeros(n)))
    copies = CasADiCodegen.smoothed(casadi.if_else(casadi.repmat(x > 0, 1, 3), T(ones(1, 3)), T(zeros(1, 3))), w)
    @test at(copies, 0.0, 0.0, 0.1) == fill(0.5, 3)
    beside = CasADiCodegen.smoothed(casadi.if_else(vcat(x > 0, T(1.0), y > 0), ones_zeros(3)...), w; inputs = x)
    @test at(beside, 0.0, 1.0, 0.1) == [0.5, 1, 1]
end

@testset "smoothed keeps the default values and the differentiability of the inputs, $T" for T in (SX, MX)
    x, p = T.sym("x"), T.sym("p")
    f = CasadiFunction("f", [x, p], [abs(x) * p], ["x", "p"], ["r"], Dict("default_in" => [0.0, 2.0], "is_diff_in" => [true, false]))
    g = CasADiCodegen.smoothed(f)
    @test dense_values(g(Dict("x" => casadi.DM(3.0), "width" => casadi.DM(1e-3)))["r"]) == [6]
    @test [casadi.is_diff_in(g, i) for i in 0:2] == [true, false, true]
end

@testset "smoothed keeps atan2 and a B-spline, $T" for T in (SX, MX)
    x = T.sym("x")
    g = CasADiCodegen.smoothed(CasadiFunction("f", [x], [atan(abs(x), -1 + 0 * x)]))
    @test only(dense_values(g(2.0, 1e-9))) ≈ atan(2.0, -1.0)
    T === MX || return
    spline = casadi.interpolant("spline", "bspline", [collect(0.0:3.0)], [0.0, 1.0, 4.0, 2.0], Dict("degree" => [1]))
    h = CasADiCodegen.smoothed(CasadiFunction("h", [x], [abs(x) + spline(x)]))
    @test only(dense_values(h(1.5, 1e-9))) ≈ 4.0
end

@testset "nonsmooth_operations: calls of SX functions, indices and derivatives" begin
    counts(r, v; kwargs...) = CasADiCodegen.nonsmooth_operations(CasadiFunction("f", [v], [r]); kwargs...)
    kinds(r, v) = [(s.op, s.kind) for s in CasADiCodegen.Codegen.nonsmooth_findings(CasadiFunction("f", [v], [r]))]
    s, x, X = SX.sym("s"), MX.sym("x"), MX.sym("X", 2)
    inner = CasadiFunction("inner", [s], [abs(s) * s + sign(s)], Dict("never_inline" => true))
    outer = CasadiFunction("outer", [s], [inner(s) + 1.0], Dict("never_inline" => true))
    @test counts(inner(s) + 1.0, s) == counts(outer(x), x) == [:OP_FABS => 1, :OP_SIGN => 1]
    # An element index is a jump, which counts once when a floor gives it.
    table = MX(casadi.DM([1.0, 2.0, 4.0]))
    @test kinds(casadi.get_nz(table, false, x), x) == [(:OP_GETNONZEROS_PARAM, :jump)]
    @test kinds(casadi.get_nz(table, false, floor(x) + 1), x) == [(:OP_FLOOR, :jump)]
    # The expansion turns the index of a switch into equality tests.
    branches = [CasadiFunction("b$k", [s], [SX(k)]) for k in 1:3]
    switch = casadi.conditional(casadi.Function, "switch", branches[1:2], branches[3])
    @test counts(switch(x, x), x) == counts(switch(x, x), x; expand = false) == [:Switch => 1]
    @test counts(switch(floor(x), x), x) == [:OP_FLOOR => 1]
    # The derivative of a kink is a jump.
    lut = casadi.interpolant("lut", "linear", [[0.0, 1.0, 2.0]], [0.0, 1.0, 4.0])
    @test kinds(casadi.jacobian(lut(x), x), x) == [(:LinearInterpolant, :jump)]
    @test any(==(:jump) ∘ last, kinds(casadi.jacobian(casadi.mmax(vcat(x, 1)), x), x))
    # Bug: the branch cut of atan2 and the knots of a B-spline of degree 1 gave no finding.
    @test kinds(atan(X[1], X[2]), X) == [(:OP_ATAN2, :jump)]
    @test kinds(atan(s, 2.0), s) == [(:OP_ATAN2, :jump)]
    line(degree) = casadi.bspline(x, MX(casadi.DM([0.0, 1.0, 4.0, 2.0, 3.0])), [[zeros(degree); collect(range(0.0, 1.0, 6 - degree)); ones(degree)]], [degree], 1)
    @test kinds(line(1), x) == [(:OP_BSPLINE, :kink)]
    @test kinds(casadi.jacobian(line(1), x), x) == [(:OP_BSPLINE, :jump)]
    @test isempty(kinds(line(2), x)) && kinds(casadi.jacobian(line(2), x), x) == [(:OP_BSPLINE, :kink)]
    for inline in (false, true), degree in 1:3
        spline = casadi.interpolant("spline", "bspline", [collect(0.0:5.0)], [0.0, 1.0, 4.0, 2.0, 1.0, 3.0], Dict("degree" => [degree], "inline" => inline))
        @test kinds(spline(x), x) == (degree == 1 ? [(:BSplineInterpolant, :kink)] : [])
    end
    # A table that is flat except at one point.
    bump = zeros(6, 6); bump[5, 5] = 1.0
    X2 = MX.sym("X2", 2)
    for inline in (false, true), (degree, found) in ([1, 1] => 1, [3, 1] => 1, [3, 3] => 0)
        surface = casadi.interpolant("surface", "bspline", [collect(0.0:5.0), collect(0.0:5.0)], vec(bump), Dict("degree" => degree, "inline" => inline))
        @test length(kinds(surface(X2), X2)) == found
    end
    # A condition that is an element of a vector counts once.
    chosen = casadi.if_else((X > 0)[1], X[1], 2 * X[1], true)
    @test counts(chosen, X; expand = false) == [:OP_LT => 1]
end
