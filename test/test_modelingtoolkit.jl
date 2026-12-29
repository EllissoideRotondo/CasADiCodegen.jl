# Compiled ModelingToolkit.jl systems as CasADi functions and as `CasADiCodegen.Models.System`.
import ModelingToolkit as MTK
import OrdinaryDiffEqRosenbrock, OrdinaryDiffEqVerner, SciMLBase
using CasADiCodegen: Models
using ModelingToolkit: @variables, @parameters, @brownians, t_nounits as t, D_nounits as D
using SciMLBase: solve

const TOLERANCES = (abstol = 1e-10, reltol = 1e-10)

"The parameter values of the ModelingToolkit problem `prob`, in the order of the CasADi function."
parameter_values(sys, prob) = reduce(vcat, (vec(collect(prob.ps[p])) for p in MTK.parameters(sys)); init = Float64[])

"The right side of the ModelingToolkit problem `prob` at the state `u`."
reference(prob, u, time) = prob.f(u, prob.p, time)

function oscillator(; name)
    @variables q(t)[1:2] energy(t) force(t)
    @parameters k[1:2] m = 2.0 half = m / 2
    # `force` depends on `energy`, so the observed equations build on each other.
    MTK.System([D(q[1]) ~ q[2], D(q[2]) ~ force / m, energy ~ half * q[2]^2 + k[1] * q[1]^2 / 2,
                force ~ -k[1] * q[1] - k[2] * energy * sin(t)], t; name)
end

@testset "ODE with a subsystem, observed variables, arrays and a bound parameter" begin
    @variables x(t)
    part = oscillator(name = :part)
    sys = MTK.mtkcompile(MTK.System([D(x) ~ part.energy - x], t; systems = [part], name = :model))
    prob = MTK.ODEProblem(sys, [x => 0.1, part.q => [1.0, 0.5], part.k => [3.0, 0.2]], (0.0, 2.0))
    p = parameter_values(sys, prob)
    f = casadi_function("f", sys)
    u = [0.3, -0.4, 0.8]
    @test vec(only(casadi_eval(f, u, p, 0.7))) ≈ reference(prob, u, 0.7)

    model = Models.System(sys)
    names = Symbol.(casadi.name.(Models.unknowns(model)))
    @test Set(names) == Set([:x, :part_q_1, :part_q_2])
    @test isempty(Models.algebraic(model))
    # The states and the parameters keep the order of ModelingToolkit when no state is algebraic.
    solution = solve(SciMLBase.ODEProblem(model, prob.u0, (0.0, 2.0), p), OrdinaryDiffEqVerner.Vern7(); TOLERANCES...)
    expected = solve(prob, OrdinaryDiffEqVerner.Vern7(); TOLERANCES...)
    @test solution[:x][end] ≈ expected[x][end] rtol = 1e-7
    @test solution[:part_energy][end] ≈ expected[part.energy][end] rtol = 1e-7
end

@testset "DAE after the index reduction of ModelingToolkit" begin
    @variables x(t) y(t) T(t)
    @parameters g L
    sys = MTK.mtkcompile(MTK.System([D(D(x)) ~ T * x, D(D(y)) ~ T * y - g, x^2 + y^2 ~ L^2], t; name = :pendulum))
    # ModelingToolkit makes `x` algebraic, which is singular at x = 0, reached after 0.4.
    # Consistent values at rest: the second derivative of the constraint gives T = g y / L^2.
    start = [x => 0.6, y => -0.8, D(x) => 0.0, D(y) => 0.0, T => -0.8 * 9.81]
    prob = MTK.ODEProblem(sys, [start; g => 9.81; L => 1.0], (0.0, 0.4); build_initializeprob = false)
    noinit = SciMLBase.NoInit()
    expected = solve(prob, OrdinaryDiffEqRosenbrock.Rodas5P(); initializealg = noinit, TOLERANCES...)
    u0, p = prob.u0, parameter_values(sys, prob)
    f = casadi_function("f", sys)
    # The differential and the algebraic equations alternate, so an order of its own would show here.
    u = [0.3, 0.4, 0.5, 0.6, 0.7]
    @test vec(only(casadi_eval(f, u, p, 0.0))) ≈ reference(prob, u, 0.0)
    rhs = SciMLBase.ODEFunction(f; mass_matrix = MTK.calculate_massmatrix(sys))
    solution = solve(SciMLBase.ODEProblem(rhs, u0, (0.0, 0.4), p), OrdinaryDiffEqRosenbrock.Rodas5P(); initializealg = noinit, TOLERANCES...)
    @test solution.u[end] ≈ expected.u[end] rtol = 1e-7

    model = Models.System(sys)
    @test Models.differentiation_index(model) == 1
    nx = length(MTK.unknowns(sys)) - length(Models.algebraic(model))
    F = integrator("F", "idas", Dict(model), 0.0, 0.4, Dict("abstol" => 1e-10, "reltol" => 1e-10))
    unknown_names = [casadi.name(s) for s in Models.unknowns(model)]
    values = Dict("x" => expected[x], "y" => expected[y], "T" => expected[T], "x_t" => expected[D(x)], "y_t" => expected[D(y)])
    first_values = [values[n][1] for n in unknown_names]
    result = F(Dict("x0" => casadi.DM(first_values[1:nx]), "z0" => casadi.DM(first_values[nx+1:end]), "p" => casadi.DM(p)))
    @test casadi.nonzeros(result["xf"]) ≈ [values[n][end] for n in unknown_names[1:nx]] rtol = 1e-6
end

# `complete` compiles nothing, so the constraint is still that of index 3.
@testset "the index that a completed system still has is reduced" begin
    @variables x(t) y(t) vx(t) vy(t) T(t)
    @parameters g
    sys = MTK.complete(MTK.System([D(x) ~ vx, D(y) ~ vy, D(vx) ~ T * x, D(vy) ~ T * y - g, 0 ~ x^2 + y^2 - 1], t; name = :pendulum))
    model = Models.System(sys)
    @test Models.differentiation_index(model) == 3
    @test casadi.name.(Models.algebraic(model)) == ["T"]
    # The reduced system passes x = 0. The energy gives the speed at the angle where the pendulum is.
    problem = SciMLBase.ODEProblem(model, [0.6, -0.8, 0.0, 0.0, -0.8 * 9.81], (0.0, 1.0), [9.81])
    solution = solve(problem, OrdinaryDiffEqRosenbrock.Rodas5P(); TOLERANCES...)
    @test SciMLBase.successful_retcode(solution) && solution[:x][end] < -0.5
    @test solution[:vx][end]^2 + solution[:vy][end]^2 ≈ -2 * 9.81 * (solution[:y][end] + 0.8) atol = 1e-6
end

@testset "a system without a CasADi form is refused: $part" for (part, build) in [
    "not compiled" => (x, a, B) -> MTK.System([D(x) ~ -a * x], t; name = :s),
    "no time variable" => (x, a, B) -> MTK.mtkcompile(MTK.System([0 ~ a^2 - x], [x], [a]; name = :s)),
    "events" => (x, a, B) -> MTK.mtkcompile(MTK.System([D(x) ~ -a * x], t; continuous_events = [[x ~ 0.5] => [x ~ 1.0]], name = :s)),
    "noise" => (x, a, B) -> MTK.mtkcompile(MTK.System([D(x) ~ -a * x + B], t; name = :s)),
    "constraints" => (x, a, B) -> MTK.mtkcompile(MTK.System([D(x) ~ -a * x], t; costs = [x], name = :s)),
]
    @variables x(t) z
    @parameters a
    @brownians B
    sys = build(part == "no time variable" ? z : x, a, B)
    @test_throws part casadi_function("f", sys)
end

@testset "a parameter that is not a number is refused" begin
    @variables x(t)
    @parameters (h::Function)(..)
    sys = MTK.mtkcompile(MTK.System([D(x) ~ h(x)], t; name = :s))
    @test_throws "not a number" casadi_function("f", sys)
end
