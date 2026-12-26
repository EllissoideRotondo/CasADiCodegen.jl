# The variational equations against exact solutions and against derivatives of the flow.
import ChainRulesCore, ForwardDiff, SciMLBase, SparseArrays
using OrdinaryDiffEqVerner: Vern9

ending(v, x0, p, t; options...) = variational_parts(v, SciMLBase.solve(SciMLBase.ODEProblem(v, x0, (0.0, t), p; options...), Vern9();
                                                                abstol = 1e-13, reltol = 1e-13).u[end])

@testset "x' = p x^2 has a known solution" begin
    x, p = SX.sym("x"), SX.sym("p")
    v = variational(CasADiCodegen.Function("f", [x, p], [p * x^2]); order = 2, parameters = true)
    solution(q) = q[1] / (1 - q[2] * q[1] * 0.8)        # before the pole, at the time 0.8
    q = [0.5, 1.2]
    r = ending(v, q[1:1], q[2:2], 0.8)
    @test r.x[1] ≈ solution(q)
    @test vec(r.stm) ≈ ForwardDiff.gradient(solution, q) rtol = 1e-10
    @test r.stt[1, :, :] ≈ ForwardDiff.hessian(solution, q) rtol = 1e-10
end

@testset "a coupled system of $T with parameters and time" for T in (SX, MX)
    x, p, t = T.sym("x", 3), T.sym("p", 2), T.sym("t")
    right(x, p, t) = [p[1] * x[2] * x[3] + t, -x[1] * x[3]^2, p[2] * sin(x[1]) * x[2] + p[1] * p[2]]
    f = CasADiCodegen.Function("f", [x, p, t], [vcat(right(x, p, t)...)])
    v = variational(f; order = 2, parameters = true)
    x0, p0 = [0.3, -0.7, 0.5], [1.1, 0.4]
    r = ending(v, x0, p0, 1.5)
    @test size(r.stm) == (3, 5) && size(r.stt) == (3, 5, 5) && casadi.numel_in(v.f, 0) == 3 * (1 + 5 + 15)
    # The reference is the derivative of a solution with fixed steps, by dual numbers.
    function endpoint(q; steps = 400, h = 1.5 / steps)
        x, p = q[1:3], q[4:5]
        for i in 0:steps-1
            s = i * h
            a = right(x, p, s); b = right(x + h / 2 * a, p, s + h / 2)
            c = right(x + h / 2 * b, p, s + h / 2); d = right(x + h * c, p, s + h)
            x += h / 6 * (a + 2b + 2c + d)
        end
        x
    end
    q = [x0; p0]
    @test r.x ≈ endpoint(q) rtol = 1e-8
    @test r.stm ≈ ForwardDiff.jacobian(endpoint, q) rtol = 1e-8
    @test all(isapprox(r.stt[i, :, :], ForwardDiff.hessian(q -> endpoint(q)[i], q); rtol = 1e-7) for i in 1:3)
    # The directions of the state alone, and the first order alone, are parts of the same result.
    states = ending(variational(f; order = 2), x0, p0, 1.5)
    @test states.stm ≈ r.stm[:, v.states] && states.stt ≈ r.stt[:, v.states, v.states]
    first_order = ending(variational(f), x0, p0, 1.5)
    @test keys(first_order) == (:x, :stm) && first_order.stm ≈ states.stm
end

@testset "problems, saved states and names" begin
    x, p = SX.sym("x", 2), SX.sym("p")
    # The arguments have the names of the new function's own, and its name ends in an underscore.
    f = CasADiCodegen.Function("f_", [x, p], [vcat(x[2], -p * x[1])], ["dz", "z"], ["dx"])
    v = variational(f; parameters = true)
    @test (v.states, v.parameters) == (1:2, 3:3) && isempty(variational(f).parameters)
    exact(t) = [cos(2t) sin(2t)/2; -2sin(2t) cos(2t)]
    for options in ((;), (; jac = true, sparse = true))
        problem = SciMLBase.ODEProblem(v, [1.0, 0.0], (0, 1), [4.0]; options...)
        @test (problem.f.jac === nothing) == isempty(options)
        solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-12, reltol = 1e-12, saveat = 0.5)
        @test all(((r, t),) -> r.stm[:, v.states] ≈ exact(t), zip(variational_parts.(v, solution.u), solution.t))
    end
    autonomous = variational(CasADiCodegen.Function("g", [x], [-x]))
    @test ending(autonomous, [1, 2], Float64[], 1.0).stm ≈ [exp(-1) 0; 0 exp(-1)]
    @test_throws "1 parameters; got 0" SciMLBase.ODEProblem(v, [1.0, 0.0], (0.0, 1.0))
end

@testset "wrong use" begin
    x, p = SX.sym("x", 2), SX.sym("p")
    f = CasADiCodegen.Function("f", [x], [-x])
    @test_throws "must be 1 or 2" variational(f; order = 3)
    @test_throws "parameter argument" variational(f; parameters = true)
    @test_throws "2 elements of the state" variational(CasADiCodegen.Function("g", [x, p], [x[1] * p]))
    @test_throws "with one result" variational(CasADiCodegen.Function("g", [x], [x, x]))
    @test_throws "must have 2 elements" CasADiCodegen.variational_state(variational(f), [1.0])
    @test_throws "one element" variational(CasADiCodegen.Function("g", [x, p, SX.sym("t", 2)], [x * p]))
    @test_throws "at least one element" variational(CasADiCodegen.Function("g", [SX.sym("x", 0)], [SX(0, 1)]))
    # The indices of this state are 2:7.
    @test_throws "offset arrays" variational_parts(variational(f), view(zeros(8), Base.IdentityUnitRange(2:7)))
end

# CasADi takes the derivatives that these options disable as zero in a call of an MX function.
@testset "disabled derivatives of $T" for T in (SX, MX)
    x, p = T.sym("x"), T.sym("p")
    marked(option, values) = CasADiCodegen.Function("f", [x, p], [p * x], Dict(option => values))
    @test_throws "is_diff_in" variational(marked("is_diff_in", [false, true]))
    @test_throws "is_diff_out" variational(marked("is_diff_out", [false]))
    f = marked("is_diff_in", [true, false])
    @test_throws "is_diff_in" variational(f; parameters = true)
    @test ending(variational(f), [3.0], [2.0], 0.5).stm[1] ≈ exp(1)
end

# Bug: CasADi takes the derivative through such a call as zero, and the result had it without an error.
@testset "disabled derivatives of a called function" begin
    x, p = MX.sym("x"), MX.sym("p")
    called(option, values) = CasadiFunction("called", [x, p], [p * x], Dict(option => values, "never_inline" => true))
    outer(inner, a, b) = CasadiFunction("outer", [x, p], [inner(a, b) + x])
    @test_throws "\"called\"" variational(outer(called("is_diff_in", [false, true]), x, p))
    @test_throws "\"called\"" variational(outer(called("is_diff_out", [false]), x, p))
    by_state = outer(called("is_diff_in", [true, false]), x, p)
    @test_throws "by the parameters" variational(by_state; parameters = true)
    @test ending(variational(by_state), [3.0], [2.0], 0.5).stm[1] ≈ exp(1.5)
    # The disabled argument does not depend on the state.
    @test ending(variational(outer(called("is_diff_in", [false, true]), p, p)), [3.0], [2.0], 0.5).stm[1] ≈ exp(0.5)
    # Bugs of the check: an element that does not depend on the state, in a matrix with others that do, and a comparison.
    X = MX.sym("X", 2)
    stacked = CasadiFunction("stacked", [X, p], [vcat(called("is_diff_in", [false, true])(2 * vcat(X, p)[3], X[1]), X[2])])
    @test variational(stacked) isa CasADiCodegen.Codegen.Variational
    guarded = CasadiFunction("guarded", [x, p], [casadi.if_else(called("is_diff_in", [false, false])(x, p) > 0, -x, -2x)])
    @test ending(variational(guarded), [3.0], [2.0], 0.5).stm[1] ≈ exp(-0.5)
    # Two levels of calls.
    middle = CasadiFunction("middle", [x, p], [2 * called("is_diff_in", [false, true])(x, p)], Dict("never_inline" => true))
    @test_throws "\"called\"" variational(outer(middle, x, p))
end

# Bugs: a disabled derivative inside a solver gave a zero, and an argument whose derivative is zero was refused.
@testset "disabled derivatives inside a solver and by a constant argument" begin
    x, p, z = MX.sym("x"), MX.sym("p"), MX.sym("z")
    square = CasadiFunction("square", [x], [x^2], Dict("is_diff_in" => [false], "never_inline" => true))
    solved(a, b) = casadi.rootfinder("R", "newton", CasadiFunction("g", [z, x, p], [z^3 + z - square(a) - b]))
    @test_throws "\"square\"" variational(CasadiFunction("f", [x, p], [-solved(x, p)(1.0, x, p)]))
    by_state = CasadiFunction("f", [x, p], [-solved(p, x)(1.0, x, p)])
    @test variational(by_state) isa CasADiCodegen.Codegen.Variational
    @test_throws "by the parameters" variational(by_state; parameters = true)
    integral = casadi.integrator("I", "rk", Dict("x" => z, "p" => p, "ode" => square(p) - z), 0, 1)
    @test_throws "\"square\"" ChainRulesCore.rrule(CasADiCodegen.differentiable(CasadiFunction("f", [p], [integral(Dict{String,Any}("x0" => 1.0, "p" => p))["xf"]])), 2.0)[2](1.0)
    product = CasadiFunction("product", [x, p], [x * p], Dict("is_diff_in" => [true, false], "never_inline" => true))
    for (argument, value) in ((casadi.if_else(x > 1, 2.0, 1.0), 2.0), (x > 1, 1.0), (floor(x), 2.0), (sign(x) + 2, 3.0))
        @test ending(variational(CasadiFunction("f", [x, p], [-product(x, argument)])), [2.5], [0.0], 1e-3).stm[1] ≈ exp(-value * 1e-3)
    end
end
