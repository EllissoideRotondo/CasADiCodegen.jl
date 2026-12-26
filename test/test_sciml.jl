# CasADi functions as the functions of SciML problems, with their derivatives.
include("ode_helpers.jl")
import ForwardDiff
import SciMLBase
using OrdinaryDiffEqVerner: Vern9
using SimpleNonlinearSolve: SimpleNewtonRaphson, SimpleGaussNewton
using SpecialFunctions: erf
using SparseArrays: SparseMatrixCSC, nnz, findnz
using LinearAlgebra: triu, Diagonal
using StaticArrays: SVector, SMatrix

@testset "ODEFunction from a CasADi function" begin
    dae = two_body()
    t = SX.sym("t")
    rhs = CasADiCodegen.Function("rhs", [dae["x"], dae["p"], t], [dae["ode"] * (1 + 0 * t)])
    f = SciMLBase.ODEFunction(rhs)
    @test SciMLBase.isinplace(f)
    du, J, P = zeros(4), zeros(4, 4), zeros(4, 1)
    f(du, ODE_X0, ODE_MU, 0.0)
    r3 = (ODE_X0[1]^2 + ODE_X0[2]^2)^1.5
    @test du ≈ [ODE_X0[3], ODE_X0[4], -ODE_X0[1] / r3, -ODE_X0[2] / r3]
    f.jac(J, ODE_X0, ODE_MU, 0.0)
    @test J ≈ ForwardDiff.jacobian(u -> (d = zeros(eltype(u), 4); f(d, u, ODE_MU, 0.0); d), ODE_X0)
    f.paramjac(P, ODE_X0, ODE_MU, 0.0)
    @test vec(P) ≈ [0.0, 0.0, -ODE_X0[1] / r3, -ODE_X0[2] / r3]
    # The out-of-place Jacobians return new matrices.
    @test f.jac(ODE_X0, ODE_MU, 0.0) == J && f.paramjac(ODE_X0, ODE_MU, 0.0) == P
    @test (@allocated f(du, ODE_X0, ODE_MU, 0.0)) == 0 && (@allocated f.jac(J, ODE_X0, ODE_MU, 0.0)) == 0
    # A solver takes it, and gives the state of the integrator of this package.
    problem = SciMLBase.ODEProblem(f, ODE_X0, (0.0, 3.0), ODE_MU)
    solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-13, reltol = 1e-13)
    @test closeto([solution.u[end]], casadi_eval(two_body_integrator(), ODE_X0, ODE_MU), 1e-10)
    # Functions of the state alone, and of the state and the parameters; other keywords go to ODEFunction.
    x = SX.sym("x", 2)
    g = SciMLBase.ODEFunction(CasADiCodegen.Function("g", [x], [vcat(x[2], -x[1])]); jac_prototype = zeros(2, 2))
    @test g.jac_prototype == zeros(2, 2) && g.paramjac === nothing
    d2 = zeros(2)
    g(d2, [1.0, 2.0], nothing, 0.0)
    @test d2 == [2.0, -1.0]
    k = SX.sym("k")
    h = SciMLBase.ODEFunction(CasADiCodegen.Function("h", [x, k], [x * k]); jac = false)
    @test h.jac === nothing
    @test_throws ArgumentError SciMLBase.ODEFunction(CasADiCodegen.Function("w", [x], [x[1]]))                 # not the size of the state
    @test_throws ArgumentError SciMLBase.ODEFunction(CasADiCodegen.Function("w", [x, k, SX.sym("t"), SX.sym("s")], [x]))           # too many arguments
end

@testset "Jacobians for parameters in a tuple" begin
    x, p = SX.sym("x", 2), SX.sym("p", 2)
    f = SciMLBase.ODEFunction(CasADiCodegen.Function("f", [x, p], [vcat(p[1] * x[1]^2, p[2] * x[2])]))
    u = [1.0, 2.0]
    third = big(1) / 3
    for q in ((third, 2 * third), (third, 2.0), (a = third, b = 2.0))
        J = f.jac(u, q, 0.0)
        @test eltype(J) == BigFloat && J[1, 1] == 2 * third && J[2, 2] == q[2]
    end
    @test f.jac(u, (1, 2), 0.0) == [2.0 0.0; 0.0 2.0]
    @test ForwardDiff.derivative(a -> f.jac(u, (a, 1.0), 0.0)[1, 1], 0.5) == 2.0
end

@testset "NonlinearFunction from a CasADi function" begin
    z, b = SX.sym("z", 2), SX.sym("b", 2)
    f = SciMLBase.NonlinearFunction(CasADiCodegen.Function("r", [z, b], [vcat(z[1]^3 + z[2], z[2] * 2) - b]))
    r, J = zeros(2), zeros(2, 2)
    f(r, [1.0, 2.0], [0.5, 1.0])
    @test r == [2.5, 3.0]
    f.jac(J, [1.0, 2.0], [0.5, 1.0])
    @test J == [3.0 1.0; 0.0 2.0] && f.jac([1.0, 2.0], [0.5, 1.0]) == J
    solution = SciMLBase.solve(SciMLBase.NonlinearProblem(f, [1.0, 1.0], [9.0, 2.0]), SimpleNewtonRaphson(); abstol = 1e-12)
    @test solution.u ≈ [2.0, 1.0]
    @test_throws ArgumentError SciMLBase.NonlinearFunction(CasADiCodegen.Function("w", [z], [casadi.transpose(z)]))
end

@testset "sparse = true gives the Jacobian a sparse prototype" begin
    # A chain: each derivative depends on the state and its neighbors, so the Jacobian is tridiagonal.
    n = 6
    x, k, t = SX.sym("x", n), SX.sym("k"), SX.sym("t")
    field(s) = vcat([k * (j > 1 ? x[j-1] : 0.0) - 2 * x[j]^2 + (j < n ? x[j+1] : 0.0) * s for j in 1:n]...)
    rhs = CasADiCodegen.Function("chain", [x, k, t], [field(t)])
    u, p, Jd = collect(1.0:n), [0.5], zeros(n, n)
    SciMLBase.ODEFunction(rhs).jac(Jd, u, p, 1.0)
    f = SciMLBase.ODEFunction(rhs; sparse = true)
    J = copy(f.jac_prototype)
    @test J isa SparseMatrixCSC && nnz(J) == 3n - 2
    f.jac(J, u, p, 1.0)
    @test J == Jd && (@allocated f.jac(J, u, p, 1.0)) == 0
    Jo = f.jac(u, p, 1.0)
    @test Jo isa SparseMatrixCSC && Jo == Jd
    D = fill(NaN, n, n)
    f.jac(D, u, p, 1.0)
    @test D == Jd                               # a dense matrix gets the same values
    # The residual of a nonlinear problem, here the right side at t = 1.
    residual = CasADiCodegen.Function("r", [x, k], [field(1.0)])
    g = SciMLBase.NonlinearFunction(residual; sparse = true)
    Jg = copy(g.jac_prototype)
    g.jac(Jg, u, p)
    @test Jg isa SparseMatrixCSC && Jg == Jd
    @test_throws ArgumentError SciMLBase.ODEFunction(rhs; sparse = true, jac = false)
    @test_throws ArgumentError SciMLBase.NonlinearFunction(residual; sparse = true, jac_prototype = J)
end

@testset "products with the Jacobians of a right side and of a residual" begin
    # A right side whose Jacobians by the state and by the parameters are neither symmetric nor square.
    x, q, t = SX.sym("x", 3), SX.sym("q", 2), SX.sym("t")
    field(q, t) = vcat(q[1] * x[2] * x[3], sin(x[1]) + q[2] * t, x[1] * x[3]^2 * q[1])
    value = field(q, t)
    u, p, v = [0.4, -1.2, 0.7], [1.5, -0.3], [0.2, 1.0, -0.6]
    @testset "$(length(arguments)) arguments" for (arguments, e) in (([x], field(p, 0.8)), ([x, q], field(q, 0.8)), ([x, q, t], value))
        rhs, with_p = CasADiCodegen.Function("rhs", arguments, [e]), length(arguments) >= 2
        f = SciMLBase.ODEFunction(rhs; jvp = true, vjp = true, vjp_p = with_p)
        J, out = f.jac(u, p, 0.8), fill(NaN, 3)
        f.jvp(out, v, u, p, 0.8)
        @test out ≈ J * v
        f.vjp(out, v, u, p, 0.8)
        @test out ≈ J' * v
        @test (@allocated f.jvp(out, v, u, p, 0.8)) == 0 && (@allocated f.vjp(out, v, u, p, 0.8)) == 0
        g = SciMLBase.ODEFunction(rhs; inplace = false, jvp = true, vjp = true)
        us, vs, ps = SVector{3}(u), SVector{3}(v), SVector{2}(p)
        @test g.jvp(vs, us, ps, 0.8) isa SVector{3,Float64} && g.jvp(vs, us, ps, 0.8) ≈ J * v && g.vjp(vs, us, ps, 0.8) ≈ J' * v
        with_p || continue
        by_p = fill(NaN, 2)
        f.vjp_p(by_p, v, u, p, 0.8)
        @test by_p ≈ f.paramjac(u, p, 0.8)' * v
    end
    plain = SciMLBase.ODEFunction(CasADiCodegen.Function("rhs", [x, q, t], [value]))
    @test plain.jvp === plain.vjp === plain.vjp_p === nothing
    @test_throws "vjp_p = true needs" SciMLBase.ODEFunction(CasADiCodegen.Function("g", [x], [x]); vjp_p = true)
    # With AutoSpecialize the type of a product does not depend on the model.
    auto(e) = SciMLBase.ODEFunction(CasADiCodegen.Function("a", [x, q, t], [e]); specialize = SciMLBase.AutoSpecialize, jvp = true)
    @test typeof(auto(value).jvp) === typeof(auto(2 * value).jvp)
    # A residual with more equations than unknowns: the two products have different sizes.
    residual = CasADiCodegen.Function("r", [x, q], [vcat(x[1]^2 - q[1], x[2] * x[3], x[1] + x[2] * q[2], cos(x[3]))])
    r = SciMLBase.NonlinearFunction(residual; jvp = true, vjp = true)
    J, w, Jv, Jw = r.jac(u, p), [1.0, -0.5, 0.3, 2.0], zeros(4), zeros(3)
    r.jvp(Jv, v, u, p); r.vjp(Jw, w, u, p)
    @test Jv ≈ J * v && Jw ≈ J' * w
end

@testset "inplace = false gives functions of static arrays" begin
    u, k, t = SX.sym("u", 2), SX.sym("k"), SX.sym("t")
    rhs = CasADiCodegen.Function("osc", [u, k, t], [vcat(u[2], -k * u[1] + 0.1 * t)])
    f, g = SciMLBase.ODEFunction(rhs; inplace = false), SciMLBase.ODEFunction(rhs)
    us, ks = SVector(1.0, 0.5), SVector(4.0)
    du, J, P = zeros(2), zeros(2, 2), zeros(2, 1)
    g(du, us, ks, 0.3); g.jac(J, us, ks, 0.3); g.paramjac(P, us, ks, 0.3)
    @test !SciMLBase.isinplace(f) && f(us, ks, 0.3) isa SVector{2,Float64} && f(us, ks, 0.3) == du
    @test f.jac(us, ks, 0.3) isa SMatrix{2,2,Float64} && f.jac(us, ks, 0.3) == J
    @test f.paramjac(us, ks, 0.3) isa SMatrix{2,1,Float64} && f.paramjac(us, ks, 0.3) == P   # one parameter: still a matrix
    final(fun, u0) = SciMLBase.solve(SciMLBase.ODEProblem(fun, u0, (0.0, 2.0), ks), Vern9(); abstol = 1e-12, reltol = 1e-12).u[end]
    @test final(f, us) isa SVector{2,Float64} && isapprox(final(f, us), final(g, collect(us)); rtol = 1e-10)
    # One state: the Jacobian is a 1x1 matrix, as the implicit solvers need.
    x = SX.sym("x")
    decay = SciMLBase.ODEFunction(CasADiCodegen.Function("decay", [x, k], [-k * x^2]); inplace = false)
    @test decay.jac(SVector(2.0), ks, 0.0) === SMatrix{1,1}(-16.0)
    z = SX.sym("z", 2)
    r = SciMLBase.NonlinearFunction(CasADiCodegen.Function("r", [z, k], [vcat(z[1]^2 - k, z[2] - z[1])]); inplace = false)
    @test SciMLBase.solve(SciMLBase.NonlinearProblem(r, SVector(1.0, 1.0), ks), SimpleNewtonRaphson(); abstol = 1e-12).u ≈ SVector(2.0, 2.0)
    @test_throws ArgumentError SciMLBase.ODEFunction(rhs; inplace = false, sparse = true)
    # A Jacobian of 33 by 33 states is above the limit of static arrays.
    v = SX.sym("v", 33)
    @test_throws ArgumentError SciMLBase.ODEFunction(CasADiCodegen.Function("big", [v], [-v]); inplace = false)
end

@testset "matrix code of a mapped kernel" begin
    # A chain of springs: one kernel for the force of a link, mapped over the links.
    a, b, k = SX.sym("a", 2), SX.sym("b", 2), SX.sym("k")
    link = CasADiCodegen.Function("link", [a, b, k], [k * (b - a) * (1 - 1 / casadi.norm_2(b - a))])
    n = 12
    x, stiffness = MX.sym("x", 2n), MX.sym("k")
    points = hcat(MX(2, 1), casadi.reshape(x, 2, n))
    pulls = casadi.map(link, n)(points[:, 1:n], points[:, 2:n+1], casadi.repmat(stiffness, 1, n))
    rhs = CasADiCodegen.Function("chain", [x, stiffness], [casadi.vec(hcat(pulls[:, 2:n], MX(2, 1)) - pulls)])
    u = [1.1 * k + 0.1 * sin(k) for k in 1:2n]
    values(f) = (du = zeros(2n); J = copy(f.jac_prototype); f(du, u, [3.0], 0.0); f.jac(J, u, [3.0], 0.0); (du, J))
    du, J = values(SciMLBase.ODEFunction(rhs; sparse = true))
    dv, K = values(SciMLBase.ODEFunction(rhs; sparse = true, expand = false))
    @test dv ≈ du && K ≈ J && findnz(K)[1:2] == findnz(J)[1:2]
    # The kernel is a function of the code only without expansion.
    mktempdir() do directory
        SciMLBase.ODEFunction(rhs; jac = false, paramjac = false, expand = false, cache = directory)
        sources = [read(joinpath(root, file), String) for (root, _, files) in walkdir(directory) for file in files if endswith(file, ".jl")]
        @test any(contains("link!(w)"), sources)
    end
end

@testset "keywords of the code and of the specialization" begin
    u, k = SX.sym("u", 3), SX.sym("k")
    rhs = CasADiCodegen.Function("chain", [u, k], [vcat(k * u[2] - u[1]^2, u[3] * u[1], sin(u[2]) - k)])
    reference, du, dv = SciMLBase.ODEFunction(rhs), zeros(3), zeros(3)
    reference(du, [1.0, 2.0, 3.0], [0.5], 0.0)
    @test_throws ArgumentError reference(zeros(2), [1.0, 2.0, 3.0], [0.5], 0.0)   # the inline code keeps its checks
    # Split code computes the same values.
    split = SciMLBase.ODEFunction(rhs; split_above = 1, chunk_size = 2, optlevel = 1)
    split(dv, [1.0, 2.0, 3.0], [0.5], 0.0)
    @test dv == du
    @test_throws ArgumentError SciMLBase.ODEFunction(rhs; optlevel = 4)
    @test_throws ArgumentError SciMLBase.NonlinearFunction(rhs; optlevel = 4)
    @test_throws ArgumentError SciMLBase.OptimizationFunction(CasADiCodegen.Function("c", [u], [u[1] + u[2]]); optlevel = 4)
    # With the cache on disk, the code is a package in the given directory.
    mktempdir() do directory
        cached = SciMLBase.ODEFunction(rhs; jac = false, paramjac = false, cache = directory)
        dv .= 0
        Base.invokelatest(cached, dv, [1.0, 2.0, 3.0], [0.5], 0.0)   # the code is newer than this test set
        @test dv == du && !isempty(readdir(directory))
    end
    auto = SciMLBase.ODEFunction(rhs; specialize = SciMLBase.AutoSpecialize)
    @test SciMLBase.specialization(auto) === SciMLBase.AutoSpecialize
    problem = SciMLBase.ODEProblem(auto, [1.0, 2.0, 3.0], (0.0, 0.1), [0.5])
    @test SciMLBase.solve(problem, Vern9(); abstol = 1e-12, reltol = 1e-12).u[end] ≈
          SciMLBase.solve(SciMLBase.remake(problem; f = reference), Vern9(); abstol = 1e-12, reltol = 1e-12).u[end]
end

@testset "OptimizationFunction from CasADi functions" begin
    x, p = SX.sym("x", 3), SX.sym("p", 2)
    objective = CasADiCodegen.Function("cost", [x, p], [p[1] * x[1]^2 * x[2] + sin(x[3]) * p[2]])
    constraints = CasADiCodegen.Function("cons", [x, p], [vcat(x[1] * x[2] * x[3] - p[1], x[1]^2 + x[3]^2)])
    f = SciMLBase.OptimizationFunction(objective, constraints)
    xv, pv = [1.0, 2.0, 0.5], [3.0, 4.0]
    cost(u) = pv[1] * u[1]^2 * u[2] + sin(u[3]) * pv[2]
    cons(u) = [u[1] * u[2] * u[3] - pv[1], u[1]^2 + u[3]^2]
    @test f.f(xv, pv) ≈ cost(xv)
    G, H, c, J, L = zeros(3), zeros(3, 3), zeros(2), zeros(2, 3), zeros(3, 3)
    f.grad(G, xv, pv)
    @test G ≈ ForwardDiff.gradient(cost, xv)
    f.hess(H, xv, pv)
    @test H ≈ ForwardDiff.hessian(cost, xv)
    f.cons(c, xv, pv)
    @test c ≈ cons(xv)
    f.cons_j(J, xv, pv)
    @test J ≈ ForwardDiff.jacobian(cons, xv)
    each = [zeros(3, 3), zeros(3, 3)]
    f.cons_h(each, xv, pv)
    @test each[1] ≈ ForwardDiff.hessian(u -> cons(u)[1], xv) && each[2] ≈ ForwardDiff.hessian(u -> cons(u)[2], xv)
    @test (@allocated f.f(xv, pv)) == 0 && (@allocated f.grad(G, xv, pv)) == 0 && (@allocated f.cons_h(each, xv, pv)) == 0
    # Each derivative also has an out-of-place method.
    @test f.grad(xv, pv) == G && f.hess(xv, pv) == H && f.cons(xv, pv) == c && f.cons_j(xv, pv) == J && f.cons_h(xv, pv) == each
    # The dense form has no Hessian of the Lagrange function.
    @test f.lag_h === nothing
    # No constraints, and no parameters.
    alone = SciMLBase.OptimizationFunction(CasADiCodegen.Function("c", [x], [sum(x[i]^2 for i in 1:3)]))
    @test alone.f(xv, nothing) ≈ sum(abs2, xv) && alone.cons === nothing && alone.cons_h === nothing
    alone.hess(L, xv, nothing)
    @test L ≈ 2.0 * [1 0 0; 0 1 0; 0 0 1]
    @test_throws ArgumentError SciMLBase.OptimizationFunction(CasADiCodegen.Function("w", [x], [x]))                        # not a scalar
    @test_throws ArgumentError SciMLBase.OptimizationFunction(objective, CasADiCodegen.Function("w", [SX.sym("y", 2), p], [p]))  # another unknown
    # hess = false: no derivative of the second order, for a solver of the first order.
    # No parameters for a model with an empty parameter argument, and no constraint rows.
    none, z0 = SX.sym("none", 0), [0.4, -0.2, 1.1]
    energy0 = CasADiCodegen.Function("cost", [x, none], [x[1]^2 * x[2] + x[3]])
    for sparse in (false, true), rows in (0, 2)
        limits = CasADiCodegen.Function("limits", [x, none], [rows == 0 ? SX(0, 1) : [x[1] * x[2]; x[3]^2]])
        free = SciMLBase.OptimizationFunction(energy0, limits; sparse, lag_h = false)
        for q in (SciMLBase.NullParameters(), Float64[])
            @test free.f(z0, q) ≈ 0.4^2 * -0.2 + 1.1
            @test free.cons_h(z0, q) == (rows == 0 ? [] : [[0 1 0; 1 0 0; 0 0 0], [0 0 0; 0 0 0; 0 0 2]])
        end
    end
    lagrange = SciMLBase.OptimizationFunction(energy0, CasADiCodegen.Function("limits", [x, none], [x[1] * x[2]]); sparse = true)
    stored = [zeros(length(lagrange.lag_hess_prototype.nzval)) for _ in 1:2]
    lagrange.lag_h(stored[1], z0, 1.0, [2.0], SciMLBase.NullParameters())
    lagrange.lag_h(stored[2], z0, 1.0, [2.0], Float64[])
    @test stored[1] == stored[2] && any(!=(0), stored[1])
    firstorder = SciMLBase.OptimizationFunction(objective, constraints; hess = false)
    @test firstorder.hess === nothing && firstorder.cons_h === nothing
    firstorder.grad(G, xv, pv)
    @test G ≈ ForwardDiff.gradient(cost, xv)
    @testset "products with the Hessian and with the Jacobian of the constraints" begin
        y, a = SX.sym("y", 3), SX.sym("a")
        energy = CasADiCodegen.Function("cost", [y, a], [a * y[1]^2 * y[2] + exp(y[3]) * y[1]])
        limits = CasADiCodegen.Function("cons", [y, a], [vcat(y[1] * y[2], a * y[3]^2)])
        g = SciMLBase.OptimizationFunction(energy, limits; hv = true, cons_jvp = true, cons_vjp = true)
        at, q, v, w, n3, n2 = [0.3, 1.1, -0.4], [2.0], [1.0, -2.0, 0.5], [0.7, -1.3], zeros(3), zeros(2)
        g.hv(n3, at, v, q); g.cons_jvp(n2, at, v, q)
        @test n3 ≈ g.hess(at, q) * v && n2 ≈ g.cons_j(at, q) * v
        g.cons_vjp(n3, at, w, q)
        @test n3 ≈ g.cons_j(at, q)' * w
        @test_throws "need constraints" SciMLBase.OptimizationFunction(energy; cons_jvp = true)
    end
    @testset "sparse" begin
        sparse = SciMLBase.OptimizationFunction(objective, constraints; sparse = true)
        # The prototypes have the patterns of CasADi, and the functions write their stored values.
        Hs, Js = copy(sparse.hess_prototype), copy(sparse.cons_jac_prototype)
        @test Hs isa SparseMatrixCSC && nnz(Hs) == 4 && nnz(Js) == 5
        sparse.hess(Hs, xv, pv)
        sparse.cons_j(Js, xv, pv)
        @test Hs ≈ ForwardDiff.hessian(cost, xv) && Js ≈ ForwardDiff.jacobian(cons, xv)
        @test sparse.hess(xv, pv) isa SparseMatrixCSC && sparse.hess(xv, pv) == Hs
        # lag_h writes the upper triangle of σ∇²f + Σμ∇²g, in the order of the stored values of lag_hess_prototype.
        σ, μ = 0.5, [2.0, -3.0]
        lagrange = ForwardDiff.hessian(u -> σ * cost(u) + μ' * cons(u), xv)
        P = sparse.lag_hess_prototype
        @test P isa SparseMatrixCSC && all(i <= j for (i, j, _) in zip(findnz(P)...))
        h = zeros(nnz(P))
        sparse.lag_h(h, xv, σ, μ, pv)
        @test SparseMatrixCSC(P.m, P.n, P.colptr, P.rowval, h) ≈ triu(lagrange)
        @test (@allocated sparse.lag_h(h, xv, σ, μ, pv)) == 0 && (@allocated sparse.cons_j(Js, xv, pv)) == 0
        # With lag_h there are no Hessians of the constraints; without it they are sparse.
        @test sparse.cons_h === nothing
        each = SciMLBase.OptimizationFunction(objective, constraints; sparse = true, lag_h = false)
        Hc = copy.(each.cons_hess_prototype)
        each.cons_h(Hc, xv, pv)
        @test each.lag_h === nothing && Hc[2] ≈ ForwardDiff.hessian(u -> cons(u)[2], xv) && nnz(Hc[2]) == 2
        @test_throws "lag_h = true needs sparse = true and hess = true" SciMLBase.OptimizationFunction(objective, constraints; lag_h = true)
        # A prototype of the user would replace the pattern into which the code writes.
        @test_throws "makes the prototypes itself" SciMLBase.OptimizationFunction(objective, constraints; sparse = true, hess_prototype = Hs)
    end
end

# A solver object of CasADi holds a problem: its equations and its data. The
# constructors of the SciML problems take the object, so that the user solves
# the problem with a solver of the SciML ecosystem.
using OrdinaryDiffEqRosenbrock: Rodas5P
const CC = CasADiCodegen.casadi

# The tests check the problems, not the code of the solver, which AutoSpecialize compiles once for all of them.
# The set still takes more than 15 s, because each callback and each mass matrix compiles a solver of its own,
# and each inner set is the one case of its behavior.
const AUTO = (; specialize = SciMLBase.AutoSpecialize)

@testset "ODEProblem from an integrator of CasADi" begin
    x, p, t, c = MX.sym("x", 2), MX.sym("p"), MX.sym("t"), MX.sym("c")
    dae = Dict("x" => x, "p" => p, "t" => t, "ode" => -p * x * t, "quad" => x[1])
    exact(x0, rate, time) = x0 .* exp(-rate * time^2 / 2)
    @testset "$plugin" for plugin in ("cvodes", "rk")
        rule = CC.integrator("rule", plugin, dae, 0.5, [1.0, 2.0])
        problem = SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7]; AUTO...)
        @test SciMLBase.specialization(problem.f) === SciMLBase.AutoSpecialize && !haskey(problem.kwargs, :specialize)
        @test problem.tspan == (0.5, 2.0) && problem.u0 == [0.4, -0.3, 0.0] && problem.p == [1.7]
        @test problem.kwargs[:saveat] == [1.0, 2.0]
        # The tolerances of a solver of CasADi with a variable step are those of the problem.
        @test (plugin == "cvodes") == haskey(problem.kwargs, :abstol)
        # The problem is the same code for both plugins, so one solve shows the numbers.
        plugin == "cvodes" || continue
        @test problem.kwargs[:abstol] == 1e-8 && problem.kwargs[:reltol] == 1e-6
        solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-13, reltol = 1e-13)
        @test length(solution.u) == 2
        shift(time) = exact([0.4, -0.3], 1.7, time) ./ exp(-1.7 * 0.5^2 / 2)
        @test solution.u[1][1:2] ≈ shift(1.0) rtol = 1e-10
        @test solution.u[2][1:2] ≈ shift(2.0) rtol = 1e-10
        # The last state is the quadrature, which CasADi returns as `qf`: the integral of the first state.
        integral = 0.4 * exp(1.7 / 8) * sqrt(pi / 3.4) * (erf(2 * sqrt(0.85)) - erf(0.5 * sqrt(0.85)))
        @test solution.u[2][3] ≈ integral rtol = 1e-10
        # The Jacobians of the right side are generated code.
        J = zeros(3, 3)
        problem.f.jac(J, [0.4, -0.3, 0.0], [1.7], 2.0)
        @test J == [-3.4 0 0; 0 -3.4 0; 1 0 0]
    end
    @testset "controls of one interval are parameters" begin
        rule = CC.integrator("rule", "cvodes", Dict("x" => x, "p" => p, "u" => c, "ode" => -p * x + c), 0.0, 1.0)
        problem = SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7]; u = [0.5], abstol = 1e-12, AUTO...)
        @test problem.p == [1.7, 0.5] && problem.kwargs[:abstol] == 1e-12
        @test SciMLBase.specialization(SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7]; u = [0.5]).f) === SciMLBase.FullSpecialize   # the default
        @test_throws "the controls must have 1 number" SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7])
        @test_throws "the initial state must have 2 numbers" SciMLBase.ODEProblem(rule, [0.4], [1.7]; u = [0.5])
    end
    # One control per interval between the output times: the right side jumps at each output time.
    @testset "controls of several intervals change at the output times" begin
        grid = CC.integrator("rule", "cvodes", Dict("x" => x, "p" => p, "u" => c, "ode" => -p * x + c), 0.0, [1.0, 2.5])
        problem = SciMLBase.ODEProblem(grid, [0.4, -0.3], [1.7]; u = [0.5, -0.2], AUTO...)
        arc(start, control, span) = start .* exp(-1.7 * span) .+ control / 1.7 * (1 - exp(-1.7 * span))
        first_state = arc([0.4, -0.3], 0.5, 1.0)
        # The second solve starts from the first control again.
        for pass in 1:2
            solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-13, reltol = 1e-13)
            @test length(solution.u) == 2
            @test solution.u[1] ≈ first_state rtol = 1e-10
            @test solution.u[2] ≈ arc(first_state, -0.2, 1.5) rtol = 1e-10
        end
        # A callback of the user runs after the change of the controls, so it sees the control of the new interval.
        seen = Float64[]
        record = SciMLBase.DiscreteCallback((_, t, _) -> t == 1.0, i -> push!(seen, i.p[2]); save_positions = (false, false))
        solution = SciMLBase.solve(SciMLBase.ODEProblem(grid, [0.4, -0.3], [1.7]; u = [0.5, -0.2], callback = record, AUTO...), Vern9(); abstol = 1e-13, reltol = 1e-13)
        @test seen == [-0.2]
        @test solution.u[2] ≈ arc(first_state, -0.2, 1.5) rtol = 1e-10
        @test_throws "the controls must have 2 numbers" SciMLBase.ODEProblem(grid, [0.4, -0.3], [1.7]; u = [0.5])
        # Controls of another type of number: only `Float64` was accepted.
        final(u) = SciMLBase.solve(SciMLBase.ODEProblem(grid, [0.4, -0.3], [1.7]; u, AUTO...), Vern9(); abstol = 1e-12, reltol = 1e-12).u[end]
        @test final(Float32[0.5, -0.25]) ≈ arc(first_state, -0.25, 1.5) rtol = 1e-10
        decay = exp(-1.7 * 1.5)
        @test ForwardDiff.jacobian(final, [0.5, -0.2]) ≈ repeat([decay * (1 - exp(-1.7)) (1 - decay)] / 1.7, 2) rtol = 1e-9
    end
    # Bug: the interval of the controls followed the number of the changes, not the time. The state is the integral of the control.
    @testset "the time gives the interval of the controls" begin
        y = MX.sym("y")
        problem(times, u; options...) = SciMLBase.ODEProblem(CC.integrator("sum", "cvodes", Dict("x" => y, "u" => c, "ode" => c), 0.0, times), [0.0]; u, AUTO..., options...)
        reached(problem; options...) = reduce(vcat, SciMLBase.solve(problem, Vern9(); options...).u)
        @test reached(problem([0.0, 0.5, 1.0], [1.0, 10.0, 100.0]))[end] ≈ 55.0
        @test reached(problem([0.5, 0.5, 1.0], [1.0, 10.0, 100.0]))[end] ≈ 50.5
        half = problem([0.5, 1.0], [1.0, 10.0])
        @test reached(half; tstops = [0.25]) ≈ [0.5, 5.5]
        @test reached(problem([0.5, 1.0], [1.0, 10.0]; tstops = [0.25])) ≈ [0.5, 5.5]
        @test reached(SciMLBase.remake(half; tspan = (0.7, 1.0)))[end] ≈ 3.0
        @test reached(SciMLBase.remake(half; tspan = (1.0, 0.0)); saveat = [0.0])[end] ≈ -5.5
    end
    # Bug: the algebraic states kept the values of the last control, and the solver stopped at its check of them. The next
    # solve then checked its initial state with the last control.
    @testset "a change of the controls moves the algebraic states" begin
        y, z = MX.sym("y"), MX.sym("z")
        rule = CC.integrator("rule", "idas", Dict("x" => y, "z" => z, "u" => c, "ode" => -0.7y + z, "alg" => z - c - 0.1y), 0.0, [0.5, 1.0, 1.5])
        problem = SciMLBase.ODEProblem(rule, [1.0]; z0 = [1.1], u = [1.0, -2.0, 0.5], AUTO...)
        for pass in 1:2
            solution = SciMLBase.solve(problem, Rodas5P(); abstol = 1e-10, reltol = 1e-10)
            state = 1.0
            for (k, control) in enumerate([1.0, -2.0, 0.5])
                # y' = -0.6 y + c
                state = state * exp(-0.3) + control / 0.6 * (1 - exp(-0.3))
                @test solution.u[k][1] ≈ state atol = 1e-8
            end
            @test solution.u[end][2] ≈ 0.5 + 0.1state atol = 1e-8
        end
    end
    # Bug: a solve that stopped inside an interval left the controls of that interval in the parameters of the problem.
    @testset "each solve has its own controls" begin
        y, z = MX.sym("y"), MX.sym("z")
        rule = CC.integrator("rule", "idas", Dict("x" => y, "z" => z, "u" => c, "ode" => -0.7y + z, "alg" => z - c - 0.1y), 0.0, [0.5, 1.0, 1.5])
        problem = SciMLBase.ODEProblem(rule, [1.0]; z0 = [1.1], u = [1.0, -2.0, 0.5], AUTO...)
        tolerances = (; abstol = 1e-10, reltol = 1e-10)
        expected = SciMLBase.solve(problem, Rodas5P(); tolerances...).u
        stepped = SciMLBase.init(problem, Rodas5P(); tolerances...)
        SciMLBase.step!(stepped, 1.2, true)
        @test stepped.p == [0.5] && problem.p == [1.0]
        @test SciMLBase.solve(problem, Rodas5P(); tolerances...).u == expected
        # The other solve changed nothing in the first one.
        SciMLBase.solve!(stepped)
        @test stepped.sol.u[end] ≈ expected[end] atol = 1e-8
        # A later start, with the parameters and the algebraic state of its interval.
        later = SciMLBase.remake(problem; tspan = (0.7, 1.5), u0 = [1.0, -1.9], p = [-2.0])
        first_solve = SciMLBase.solve(later, Rodas5P(); tolerances...)
        @test SciMLBase.successful_retcode(first_solve)
        @test SciMLBase.solve(later, Rodas5P(); tolerances...).u == first_solve.u
    end
    @testset "algebraic states give a mass matrix" begin
        z = MX.sym("z")
        # z = p x1 at each time, so that x1' = -z is a decay with the rate p.
        rule = CC.integrator("rule", "idas", Dict("x" => x, "z" => z, "p" => p, "ode" => vcat(-z, x[1]), "alg" => z - p * x[1]), 0.0, 1.0)
        problem = SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7]; z0 = [0.68], AUTO...)
        @test problem.u0 == [0.4, -0.3, 0.68]
        @test problem.f.mass_matrix == [1 0 0; 0 1 0; 0 0 0]
        solution = SciMLBase.solve(problem, Rodas5P(); abstol = 1e-11, reltol = 1e-11)
        final = 0.4 * exp(-1.7)
        @test solution.u[end] ≈ [final, -0.3 + 0.4 * (1 - exp(-1.7)) / 1.7, 1.7 * final] rtol = 1e-8
        @test_throws "the algebraic states must have 1 number" SciMLBase.ODEProblem(rule, [0.4, -0.3], [1.7])
        # With an event: x doubles when z = r x falls to 0.55, and the algebraic state follows the jump.
        y = MX.sym("y")
        doubling = CC.Function("transition", Dict("x" => y, "post_x" => 2y), CC.event_in(), CC.event_out())
        refill = CC.integrator("refill", "idas", Dict("x" => y, "z" => z, "p" => p, "ode" => -z, "alg" => z - p * y, "zero" => z - 0.55), 0.0, [0.4, 1.0, 1.6],
                               Dict("transition" => doubling))
        solution = SciMLBase.solve(SciMLBase.ODEProblem(refill, [1.0], [1.1]; z0 = [1.1], AUTO...), Rodas5P(); abstol = 1e-11, reltol = 1e-11)
        expected = [refilled(t, 1.0, 1.1) for t in (0.4, 1.0, 1.6)]
        @test reduce(vcat, solution.u) ≈ vec([expected 1.1 * expected]') rtol = 1e-7
    end
    @testset "an event function and its transition give a callback" begin
        y, e, g = MX.sym("y", 2), MX.sym("e"), MX.sym("g")
        jump = CC.Function("transition", Dict("x" => y, "p" => e, "post_x" => vcat(y[1], -e * y[2])), CC.event_in(), CC.event_out())
        dae = Dict("x" => y, "p" => e, "u" => g, "ode" => vcat(y[2], -g), "quad" => y[2]^2, "zero" => y[1])
        ball = CC.integrator("ball", "cvodes", dae, 0.0, [0.6, 1.4, 2.5], Dict("transition" => jump))
        problem = SciMLBase.ODEProblem(ball, [1.5, 2.0], [0.8]; u = [9.81, 5.0, 12.0], AUTO...)
        solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-13, reltol = 1e-13)
        finals, sums = ball_reference([1.5, 2.0], 0.8, [9.81, 5.0, 12.0], [0.6, 1.4, 2.5])
        @test reduce(vcat, solution.u) ≈ vec([reshape(finals, 2, 3); sums']) rtol = 1e-9
        # Regression: the integrators of one problem shared the marks of the events, so solves in several tasks failed.
        # Steps of two integrators in turn show it on one thread: a contact of one set the mark of the other.
        starts = ([0.05, 0.0], [0.3, 0.0])
        alone = [SciMLBase.solve(SciMLBase.remake(problem; u0 = [start; 0.0]), Vern9(); abstol = 1e-10, reltol = 1e-10).u[end] for start in starts]
        both = [SciMLBase.init(SciMLBase.remake(problem; u0 = [start; 0.0]), Vern9(); abstol = 1e-10, reltol = 1e-10) for start in starts]
        for _ in 1:10_000
            running = filter(i -> i.t < 2.5, both)
            isempty(running) && break
            SciMLBase.step!(argmin(i -> i.t, running))
        end
        @test [i.u for i in both] == alone
        # Dual numbers in the initial state, the parameter and the controls, through the times of the contacts.
        # The derivative of a contact time from OrdinaryDiffEq has an error of up to 1e-5, also without this package.
        last_state(v) = SciMLBase.solve(SciMLBase.ODEProblem(ball, v[1:2], v[3:3]; u = v[4:6], AUTO...), Vern9(); abstol = 1e-12, reltol = 1e-12).u[end]
        reference(v) = ((ends, integrals) = ball_reference(v[1:2], v[3], v[4:6], [0.6, 1.4, 2.5]); [ends[5:6]; integrals[3]])
        at = [1.5, 2.0, 0.8, 9.81, 5.0, 12.0]
        @test ForwardDiff.jacobian(last_state, at) ≈ ForwardDiff.jacobian(reference, at) rtol = 1e-4
    end
    # Regression: a rebound shorter than one step of the solver was missed, and the ball fell through the ground.
    @testset "a rebound shorter than a step" begin
        s, c = MX.sym("s", 3), MX.sym("c")
        leave = CC.Function("transition", Dict("x" => s, "p" => c, "post_x" => vcat(s[1], casadi.if_else(s[3] < 0.5, c, 4.0), s[3] + 1)),
                            CC.event_in(), CC.event_out())
        dae = Dict("x" => s, "p" => c, "ode" => vcat(s[2], MX(-9.81), MX(0)), "zero" => s[1])
        ball = CC.integrator("ball", "cvodes", dae, 0.0, 1.0, Dict("transition" => leave))
        ended(start, speed) = SciMLBase.solve(SciMLBase.ODEProblem(ball, start, [speed]; AUTO...), Vern9(); abstol = 1e-12, reltol = 1e-12).u[end]
        up(t, speed) = [speed * t - 9.81 * t^2 / 2, speed - 9.81 * t]
        for speed in (0.5, 0.05, 0.005)
            second = sqrt(2 / 9.81) + 2 * speed / 9.81
            @test ended([1.0, 0.0, 0.0], speed) ≈ [up(1 - second, 4.0); 2] rtol = 1e-7
        end
        # From the ground with the speed 0.01: one contact, then the speed 4.95.
        @test ended([0.0, 0.01, 0.0], 4.95) ≈ [up(1 - 2 * 0.01 / 9.81, 4.95); 1] rtol = 1e-7
    end
    @test_throws "is not an integrator of CasADi" SciMLBase.ODEProblem(CasADiCodegen.Function("f", [x], [2x]), [0.4, -0.3])
end

@testset "ODEProblem from a DaeBuilder" begin
    # x'' = -w + z + u with w = k x and 0 = z - 2x, that is x'' = -(k - 2) x + u.
    dae = CC.DaeBuilder("spring")
    x, v, z = (CC.add(dae, n, "local", "continuous") for n in ("x", "v", "z"))
    k, u = CC.add(dae, "k", "parameter", "tunable"), CC.add(dae, "u", "input", "continuous")
    w = CC.add(dae, "w", "local", "continuous")
    CC.eq(dae, w, k * x)
    CC.eq(dae, CC.der(dae, x), v)
    CC.eq(dae, CC.der(dae, v), -w + z + u)
    CC.eq(dae, MX(0.0), z - 2x)
    foreach(((n, value),) -> CC.set_start(dae, n, value), ("x" => 1.0, "z" => 2.0, "k" => 3.0, "u" => 0.5))
    problem = SciMLBase.ODEProblem(dae, (0.0, 1.0))
    @test problem.u0 == [1.0, 0.0, 2.0] && problem.p == [3.0, 0.5]
    @test problem.f.mass_matrix == [1 0 0; 0 1 0; 0 0 0]
    solution = SciMLBase.solve(problem, Rodas5P(); abstol = 1e-11, reltol = 1e-11)
    @test solution[:x][end] ≈ 0.5 + 0.5 * cos(1.0) rtol = 1e-8
    @test solution[:z][end] ≈ 2 * solution[:x][end] rtol = 1e-8
    @test SciMLBase.SymbolicIndexingInterface.observed(problem, :z)(problem.u0, problem.p, 0.0) == 2.0
    # The time span of the DaeBuilder is the default; CasADi leaves it unset.
    @test_throws "set the start and stop times" SciMLBase.ODEProblem(dae)
    CC.set_start_time(dae, 0.0)
    CC.set_stop_time(dae, 2.0)
    @test SciMLBase.ODEProblem(dae).tspan == (0.0, 2.0)
    # Regression: a constant without a value made the right side NaN with no error.
    decay = CC.DaeBuilder("decay_")
    y, c = CC.add(decay, "y", "local", "continuous"), CC.add(decay, "c", "local", "constant")
    CC.eq(decay, CC.der(decay, y), c - y)
    @test_throws "give each constant its value" SciMLBase.ODEProblem(decay, (0.0, 1.0))
    CC.when(decay, y > 0.5, String[])
    @test_throws "when equations" SciMLBase.ODEProblem(decay, (0.0, 1.0))
end

@testset "NonlinearProblem from a rootfinder of CasADi" begin
    a, x, b = MX.sym("a"), MX.sym("x", 2), MX.sym("b", 2)
    residual = CasADiCodegen.Function("r", [a, x, b], [x * a, x .^ 2 - a * b])
    @testset "$plugin" for plugin in ("newton", "kinsol", "fast_newton")
        finder = CC.rootfinder("finder", plugin, residual, Dict("implicit_input" => true, "implicit_output" => true))
        # The parameters are the other arguments of the rootfinder, in their order.
        problem = SciMLBase.NonlinearProblem(finder, [3.0, 1.0], [2.0], [8.0, 0.5])
        @test problem.u0 == [3.0, 1.0] && problem.p == [2.0, 8.0, 0.5]
        solution = SciMLBase.solve(problem, SimpleNewtonRaphson(); abstol = 1e-13)
        @test solution.u ≈ [4.0, 1.0]
        @test solution.u ≈ Vector{Float64}(CC.nonzeros(finder(CC.DM(2.0), CC.DM([3.0, 1.0]), CC.DM([8.0, 0.5]))[2])) rtol = 1e-7
        J = zeros(2, 2)
        problem.f.jac(J, [3.0, 1.0], [2.0, 8.0, 0.5])
        @test J == [6.0 0; 0 2.0]
    end
    finder = CC.rootfinder("finder", "newton", residual, Dict("implicit_input" => true, "implicit_output" => true))
    @test_throws "the other arguments must have the sizes (1, 2)" SciMLBase.NonlinearProblem(finder, [3.0, 1.0], [2.0])
    @test_throws "is not a rootfinder of CasADi" SciMLBase.NonlinearProblem(residual, [3.0, 1.0])
end

@testset "OptimizationProblem from a solver of CasADi" begin
    v, q = MX.sym("v", 2), MX.sym("q")
    solver = CC.nlpsol("solver", "ipopt", Dict("x" => v, "p" => q, "f" => (v[1] - q)^2 + v[2]^2 + v[1] * v[2], "g" => v[1] + v[2]))
    problem = SciMLBase.OptimizationProblem(solver, [0.1, 0.2], [0.3]; lbx = [-5.0, -5.0], ubx = [5.0, 5.0], lbg = [1.0], ubg = [1.0])
    @test problem.u0 == [0.1, 0.2] && problem.p == [0.3]
    @test problem.lb == [-5.0, -5.0] && problem.ub == [5.0, 5.0] && problem.lcons == [1.0] && problem.ucons == [1.0]
    cost(u) = (u[1] - 0.3)^2 + u[2]^2 + u[1] * u[2]
    @test problem.f.f([0.1, 0.2], [0.3]) ≈ cost([0.1, 0.2])
    G, c, J = zeros(2), zeros(1), zeros(1, 2)
    problem.f.grad(G, [0.1, 0.2], [0.3])
    @test G ≈ ForwardDiff.gradient(cost, [0.1, 0.2])
    problem.f.cons(c, [0.1, 0.2], [0.3])
    problem.f.cons_j(J, [0.1, 0.2], [0.3])
    @test c ≈ [0.3] && J == [1.0 1.0]
    # At the solution the gradient of the objective is along that of the constraint: v = (0.8, 0.2) for q = 0.3.
    problem.f.grad(G, [0.8, 0.2], [0.3])
    @test G[1] ≈ G[2]
    # The bounds of CasADi when none are given: no bound on the unknowns, and none on the constraints.
    free = SciMLBase.OptimizationProblem(solver, [0.1, 0.2], [0.3])
    @test free.lb === nothing && free.ub === nothing && free.lcons == [-Inf] && free.ucons == [Inf]
    # No parameters and no constraints.
    plain = SciMLBase.OptimizationProblem(CC.nlpsol("plain", "ipopt", Dict("x" => v, "f" => CC.sumsqr(v - 1))), [0.1, 0.2])
    @test plain.f.f([1.0, 3.0], plain.p) ≈ 4.0 && plain.lcons === nothing && plain.f.cons === nothing
    # Parameters that are a sparse matrix are its nonzeros: every number of them was refused.
    w = MX.sym("w", CC.Sparsity.lower(2))
    lower = CC.nlpsol("lower", "ipopt", Dict("x" => v, "p" => w, "f" => CC.sumsqr(CC.mtimes(w, v) - MX([1.0, 2.0])), "g" => CC.mtimes(w, v)))
    value = zeros(2)
    for sparse in (false, true)
        fit = SciMLBase.OptimizationProblem(lower, [0.1, 0.2], [1.0, 0.5, 2.0]; sparse)
        @test fit.f.f([3.0, 1.0], fit.p) ≈ 4 + 1.5^2
        fit.f.grad(G, [3.0, 1.0], fit.p)
        @test G ≈ [2 * 2 + 1.5, 4 * 1.5]
        fit.f.cons(value, [3.0, 1.0], fit.p)
        @test value ≈ [3.0, 3.5]
    end
    @test_throws "the parameters must have 3 numbers" SciMLBase.OptimizationProblem(lower, [0.1, 0.2], [1.0, 0.5, 0.0, 2.0])
    # sparse = true reaches the SciML function.
    sparse = SciMLBase.OptimizationProblem(solver, [0.1, 0.2], [0.3]; sparse = true)
    @test sparse.f.cons_jac_prototype isa SparseMatrixCSC && nnz(sparse.f.lag_hess_prototype) == 3
    @test_throws "the unknowns must have 2 numbers" SciMLBase.OptimizationProblem(solver, [0.1], [0.3])
    @test_throws "is not a solver of CasADi for optimization problems" SciMLBase.OptimizationProblem(CasADiCodegen.Function("f", [v], [2v]), [0.1, 0.2])
end

@testset "OptimizationProblem from an Opti object" begin
    opti = CC.Opti()
    z, a = variable(opti, 2), parameter(opti)
    CC.minimize(opti, (z[1] - a)^2 + z[2]^2)
    subject_to(opti, z[1] + z[2] >= 1)
    subject_to(opti, z[1] <= 3)
    # Julia lowers -1 <= z <= 4 to &&, which needs a Bool; bounded gives the constraint with two bounds.
    subject_to(opti, bounded([-1.0, -2.0], z, [4.0, 5.0]))
    CC.set_value(opti, a, CC.DM(0.25))
    CC.set_initial(opti, z, CC.DM([2.0, 1.5]))
    problem = SciMLBase.OptimizationProblem(opti; sparse = true)
    # The initial values, the values of the parameters and the bounds of the constraints come from the Opti object.
    @test (problem.u0, problem.p, problem.lcons, problem.ucons) == ([2.0, 1.5], [0.25], [1.0, -Inf, -1.0, -2.0], [Inf, 3.0, 4.0, 5.0])
    c = zeros(4)
    problem.f.cons(c, [2.0, 1.5], [0.25])
    @test problem.f.f([2.0, 1.5], [0.25]) ≈ 1.75^2 + 1.5^2 && c == [3.5, 2.0, 2.0, 1.5]
    unset = CC.Opti()
    w, b = variable(unset), parameter(unset)
    CC.minimize(unset, (w - b)^2)
    @test_throws "give each parameter its value" SciMLBase.OptimizationProblem(unset)
end

"The right side of an ODE on a matrix state, written in place for numbers of any type."
function heat!(du, u, p, t)
    n = size(u, 1)
    for j in axes(u, 2), i in 1:n
        left = i > 1 ? u[i-1, j] : zero(eltype(u))
        right = i < n ? u[i+1, j] : zero(eltype(u))
        du[i, j] = p[1] * (left - 2u[i, j] + right) + p[2] * sin(t) * u[i, j]^2
    end
end

@testset "traced_function of a SciML problem" begin
    u0, p = reshape(collect(1.0:6.0) ./ 7, 3, 2), [0.5, 2.0]
    original = SciMLBase.ODEProblem(heat!, u0, (0.0, 1.0), p)
    f = SciMLBase.ODEFunction(CasADiCodegen.traced_function("heat", original); jac = false, paramjac = false)
    du, expected = zeros(6), similar(u0)
    f(du, vec(u0), p, 0.3)
    heat!(expected, u0, p, 0.3)
    @test du ≈ vec(expected)
    # A nonlinear problem out of place has no time.
    nonlinear = SciMLBase.NonlinearProblem{false}((z, q) -> z .^ 2 .- q, [1.0, 1.0], [4.0, 9.0])
    residual = CasADiCodegen.traced_function("square", nonlinear)
    @test CC.n_in(residual) == 2 && build_function(residual; expression = Val{false})[1]([2.0, 1.0], [4.0, 9.0]) ≈ [0.0, -8.0]
end

function rober!(du, u, p, t)
    y₁, y₂, y₃ = u
    k₁, k₂, k₃ = p
    du[1] = -k₁ * y₁ + k₃ * y₂ * y₃
    du[2] = k₁ * y₁ - k₂ * y₂^2 - k₃ * y₂ * y₃
    du[3] = k₂ * y₂^2
    nothing
end

@testset "traced_problem keeps the data and the names of the problem" begin
    names = SciMLBase.SymbolCache([:y₁, :y₂, :y₃], [:k₁, :k₂, :k₃], :t)
    original = SciMLBase.ODEProblem(SciMLBase.ODEFunction(rober!; sys = names), [1.0, 0.0, 0.0], (0.0, 100.0), (0.04, 3e7, 1e4); saveat = 25.0)
    problem = CasADiCodegen.traced_problem("rober", original; AUTO...)
    @test problem.u0 == original.u0 && problem.tspan == original.tspan && problem.p == [0.04, 3e7, 1e4]
    u, J = [0.5, 0.25, 0.25], zeros(3, 3)
    problem.f.jac(J, u, problem.p, 0.0)
    @test J ≈ ForwardDiff.jacobian(v -> (d = zeros(eltype(v), 3); rober!(d, v, original.p, 0.0); d), u)
    # Each row of the sparse Jacobian holds the states of its terms: 3 + 3 + 1 nonzeros.
    @test nnz(CasADiCodegen.traced_problem("rober", original; sparse = true).f.jac_prototype) == 7
    solution = SciMLBase.solve(problem, Rodas5P(); abstol = 1e-8, reltol = 1e-8)
    @test solution.t == 0:25:100 && solution[:y₂] == solution[2, :]
    @test SciMLBase.remake(problem; p = [:k₁ => 0.08]).p[1] == 0.08
end

@testset "traced_problem of a matrix state, a mass matrix and a nonlinear problem" begin
    u0, p = reshape(collect(1.0:6.0) ./ 7, 3, 2), [0.5, 2.0]
    heat = CasADiCodegen.traced_problem("heat", SciMLBase.ODEProblem(heat!, u0, (0.0, 1.0), p); jac = false)
    du, expected = similar(u0), similar(u0)
    heat.f(du, u0, p, 0.3)
    heat!(expected, u0, p, 0.3)
    @test heat.u0 == u0 && du ≈ expected
    # x' = -x + z, 0 = z - x^2: the mass matrix stays, so that x' = x^2 - x.
    algebraic!(du, u, p, t) = (du[1] = -u[1] + u[2]; du[2] = u[2] - u[1]^2)
    original = SciMLBase.ODEProblem(SciMLBase.ODEFunction(algebraic!; mass_matrix = Diagonal([1.0, 0.0])), [0.5, 0.25], (0.0, 1.0))
    dae = CasADiCodegen.traced_problem("dae", original; AUTO...)
    @test dae.f.mass_matrix == Diagonal([1.0, 0.0])
    x = SciMLBase.solve(dae, Rodas5P(); abstol = 1e-10, reltol = 1e-10).u[end][1]
    @test x ≈ 1 / (1 + exp(1.0)) rtol = 1e-7
    nonlinear = CasADiCodegen.traced_problem("square", SciMLBase.NonlinearProblem{false}((z, q) -> z .^ 2 .- q, [1.0, 1.0], [4.0, 9.0]))
    @test SciMLBase.solve(nonlinear, SimpleNewtonRaphson()).u ≈ [2.0, 3.0]
end

@testset "names of the CasADi symbols in the solution" begin
    x, v, k, τ = SX.sym("x"), SX.sym("v"), SX.sym("k"), SX.sym("τ")
    rhs = CasADiCodegen.Function("oscillator", [vcat(x, v), k, τ], [vcat(v, -k * x), (v^2 + k * x^2) / 2], ["u", "k", "τ"], ["du", "energy"])
    problem = SciMLBase.ODEProblem(SciMLBase.ODEFunction(rhs), [1.0, 0.0], (0.0, 1.0), [4.0])
    solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-12, reltol = 1e-12)
    @test solution[:v] == solution[2, :]
    # A further result of the function is an observed variable with the name of that result.
    @test solution[:energy] ≈ fill(2.0, length(solution.t)) rtol = 1e-9
    @test solution(0.5; idxs = :energy) ≈ 2.0 rtol = 1e-9
    remade = SciMLBase.remake(problem; p = [:k => 9.0], u0 = [:v => 1.0])
    @test (remade.u0, remade.p) == ([1.0, 1.0], [9.0])
    # The elements of an MX symbol have the name of the symbol and their index from 0, as CasADi names those of an SX symbol.
    z, q = MX.sym("z", 2), MX.sym("q")
    root = SciMLBase.solve(SciMLBase.NonlinearProblem(SciMLBase.NonlinearFunction(CasADiCodegen.Function("r", [z, q], [z .^ 2 - q])), [1.0, 1.0], [4.0]), SimpleNewtonRaphson())
    @test root[:z_1] ≈ 2.0
    # Names that occur twice give no names; a system of the user is kept.
    twice = CasADiCodegen.Function("twice", [vcat(x, v), SX.sym("x")], [vcat(v, -x)])
    @test SciMLBase.ODEFunction(twice).sys === nothing
    observed_twice = CasADiCodegen.Function("observed_twice", [vcat(x, v), SX.sym("x")], [vcat(v, -x), x^2])
    @test_throws "need distinct names" SciMLBase.ODEFunction(observed_twice)
    @test SciMLBase.ODEFunction(rhs; sys = SciMLBase.SymbolCache([:a, :b], [:c], :s)).sys isa SciMLBase.SymbolCache
    # Bug: `observed` of a state name threw on a function without further results, which
    # `observe_state` of DynamicalSystemsBase.jl calls for a state, as ModelingToolkit allows.
    plain = SciMLBase.ODEProblem(SciMLBase.ODEFunction(CasADiCodegen.Function("plain", [vcat(x, v), k, τ], [vcat(v, -k * x)])), [1.0, 2.0], (0.0, 1.0), [4.0])
    @test SciMLBase.SymbolicIndexingInterface.observed(plain, :v)([3.0, 5.0], [4.0], 0.0) == 5.0
    # A parameter symbol of several elements, here the values of an interpolant, is also one
    # parameter with its name (bug: the parameters of `vcat(s, w)` had no names).
    w, s, t = MX.sym("w", 12), MX.sym("s"), MX.sym("t")
    data = CasADiCodegen.Function("data", [MX.sym("y"), vcat(s, w), t], [s * casadi.interpolant("table", "linear", [collect(0.0:11.0)], 1)(t, w)])
    problem = SciMLBase.ODEProblem(SciMLBase.ODEFunction(data; paramjac = false), [0.0], (0.0, 11.0), [2.0; ones(12)])
    @test problem.ps[:w] == ones(12) && problem.ps[:w_11] == 1.0 && problem.ps[:s] == 2.0
    # Bug: CasADi has no derivative by the values of a `linear` interpolant, and `paramjac` had zeros for it.
    @test_throws "(\"table\") disable the derivatives by the parameters; pass `paramjac = false`" SciMLBase.ODEFunction(data)
    # Bug: `remake` wrote the vector and then the former value of each element, in the order of a Dict.
    remade = SciMLBase.remake(problem; p = [:w => [zeros(11); 1.0]])
    @test remade.p == [2.0; zeros(11); 1.0] && isapprox(SciMLBase.solve(remade, Vern9(); tstops = [10.0]).u[end][1], 1.0; rtol = 1e-10)
end

# Bug: an empty parameter argument with a problem without parameters threw on `length(::NullParameters)`.
@testset "a function of the time without parameters" begin
    y, t = SX.sym("y"), SX.sym("t")
    forced = CasADiCodegen.Function("forced", [y, SX(0, 1), t], [cos(t) - y, y^2])
    problem = SciMLBase.ODEProblem(SciMLBase.ODEFunction(forced), [0.0], (0.0, 1.0))
    solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-12, reltol = 1e-12)
    @test solution.u[end][1] ≈ (cos(1) + sin(1) - exp(-1)) / 2 rtol = 1e-9
    @test solution[:o1][end] ≈ solution.u[end][1]^2
    static = SciMLBase.ODEFunction(forced; inplace = false)
    @test static.f(SVector(1.0), SciMLBase.NullParameters(), 0.0) == SVector(0.0)
end

@testset "NonlinearFunction of more equations than unknowns" begin
    # Three lines through (2, 1): a least-squares problem with a residual of zero.
    z = SX.sym("z", 2)
    lines = CasADiCodegen.Function("lines", [z], [vcat(z[1] - 2z[2], z[1] + z[2] - 3, z[1]^2 - z[2] - 3)])
    f = SciMLBase.NonlinearFunction(lines)
    @test length(f.resid_prototype) == 3
    @test f.jac([2.0, 1.0], nothing) == [1.0 -2.0; 1.0 1.0; 4.0 -1.0]
    solution = SciMLBase.solve(SciMLBase.NonlinearLeastSquaresProblem(f, [1.0, 0.0]), SimpleGaussNewton(); abstol = 1e-12)
    @test solution.u ≈ [2.0, 1.0]
end

@testset "initialization of an ODEFunction" begin
    # D(x) = -x, 0 = total - x - y: x is differential, y algebraic.
    x, y, total, y0, t = SX.sym("x"), SX.sym("y"), SX.sym("total"), SX.sym("y0"), SX.sym("t")
    u, p = vcat(x, y), vcat(total, y0)
    rhs = CasADiCodegen.Function("rhs", [u, p, t], [vcat(-x, total - x - y)])
    mass = Diagonal([1.0, 0.0])
    newton = SciMLBase.OverrideInit(; nlsolve = SimpleNewtonRaphson())
    # The condition y = y0 fixes the algebraic state, and initialization solves for the differential one.
    fixed_y = CasADiCodegen.Function("fixed_y", [u, p, t], [y - y0])
    f = SciMLBase.ODEFunction(rhs; mass_matrix = mass, initialization = fixed_y)
    problem = SciMLBase.ODEProblem(f, [0.0, 0.0], (0.0, 1.0), [4.0, 1.0])
    initial = CasADiCodegen.initialization_problem(problem)
    @test initial isa SciMLBase.NonlinearProblem && initial.u0 == [0.0, 0.0]
    @test SciMLBase.solve(initial, SimpleNewtonRaphson()).u ≈ [3.0, 1.0]
    solution = SciMLBase.solve(problem, Rodas5P(); initializealg = newton, abstol = 1e-10, reltol = 1e-10)
    @test solution.u[end] ≈ [3exp(-1), 4 - 3exp(-1)] rtol = 1e-8
    # A target of the condition is a parameter, which a change of the problem moves.
    problem.ps[:y0] = 2.0
    @test SciMLBase.solve(problem, Rodas5P(); initializealg = newton).u[1] ≈ [2.0, 2.0]
    # Regression: `remake` rebuilds the initialization data of SciMLBase, which then ignored the new state and parameters.
    @test SciMLBase.solve(SciMLBase.remake(problem; p = [5.0, 1.5]), Rodas5P(); initializealg = newton).u[1] ≈ [3.5, 1.5]
    # A solved parameter is an unknown of the initialization, and the solution has its value.
    fixed_xy = CasADiCodegen.Function("fixed_xy", [u, p, t], [vcat(x - 1, y - y0)])
    g = SciMLBase.ODEFunction(rhs; mass_matrix = mass, initialization = fixed_xy, solved_parameters = [:total])
    solution = SciMLBase.solve(SciMLBase.ODEProblem(g, [0.0, 0.0], (0.0, 1.0), [0.0, 2.0]), Rodas5P(); initializealg = newton)
    @test SciMLBase.successful_retcode(solution) && solution.ps[:total] ≈ 3.0 && solution.u[1] ≈ [1.0, 2.0]
    # More conditions than unknowns give a least-squares problem, which fails when they disagree.
    over = CasADiCodegen.Function("over", [u, p, t], [vcat(x - 1, y - y0)])
    h = SciMLBase.ODEFunction(rhs; mass_matrix = mass, initialization = over)
    gauss = SciMLBase.OverrideInit(; nlsolve = SimpleGaussNewton())
    consistent = SciMLBase.ODEProblem(h, [0.0, 0.0], (0.0, 1.0), [4.0, 3.0])
    @test CasADiCodegen.initialization_problem(consistent) isa SciMLBase.NonlinearLeastSquaresProblem
    @test SciMLBase.successful_retcode(SciMLBase.solve(consistent, Rodas5P(); initializealg = gauss))
    inconsistent = SciMLBase.remake(consistent; p = [4.0, 2.0])
    @test SciMLBase.solve(inconsistent, Rodas5P(); initializealg = gauss).retcode == SciMLBase.ReturnCode.InitialFailure
    # With AutoSpecialize, other conditions give a function of the same type, for which the solver is compiled already.
    auto(conditions) = SciMLBase.ODEFunction(rhs; mass_matrix = mass, initialization = conditions, specialize = SciMLBase.AutoSpecialize)
    @test typeof(auto(fixed_y)) == typeof(auto(CasADiCodegen.Function("fixed_x", [u, p, t], [x - y0])))
    @test_throws "the arguments of" SciMLBase.ODEFunction(rhs; initialization = CasADiCodegen.Function("w", [u], [x]))
    @test_throws "not a parameter" SciMLBase.ODEFunction(rhs; initialization = fixed_y, solved_parameters = [:x])
    # Without a mass matrix: a steady state of the Lotka-Volterra system, where a condition on the derivatives calls the right side.
    a, b = SX.sym("a"), SX.sym("b")
    lotka = CasADiCodegen.Function("lotka", [vcat(a, b)], [vcat(1.5a - a * b, -3b + a * b)])
    steady = CasADiCodegen.Function("steady", [vcat(a, b)], [lotka(vcat(a, b))])
    for inplace in (true, false)
        k = SciMLBase.ODEFunction(lotka; inplace, initialization = steady)
        start = inplace ? [2.0, 1.0] : SVector(2.0, 1.0)
        solution = SciMLBase.solve(SciMLBase.ODEProblem(k, start, (0.0, 1.0)), Vern9(); initializealg = newton)
        @test solution.u[1] ≈ [3.0, 1.5] && solution.u[1] isa typeof(start)
    end
end

@testset "SDEFunction and SDEProblem from CasADi functions" begin
    # Drift and noise of two states, with the parameters a and b and the time.
    x, y, a, b, t = SX.sym("x"), SX.sym("y"), SX.sym("a"), SX.sym("b"), SX.sym("t")
    u, p = vcat(x, y), vcat(a, b)
    drift = CasADiCodegen.Function("drift", [u, p, t], [vcat(a * (y - x), x * y - t)])
    diagonal = CasADiCodegen.Function("diagonal", [u, p, t], [vcat(b * x, b * y)])
    u0, p0, s = [1.0, 2.0], [3.0, 0.5], 0.25
    # A column of noise is diagonal noise: one Wiener process per state.
    f = SciMLBase.SDEFunction(drift, diagonal)
    du, dg, J = zeros(2), zeros(2), zeros(2, 2)
    f(du, u0, p0, s); f.g(dg, u0, p0, s); f.jac(J, u0, p0, s)
    @test (du, dg, J) == ([3.0, 1.75], [0.5, 1.0], [-3.0 3.0; 2.0 1.0])
    problem = SciMLBase.SDEProblem(drift, diagonal, u0, (0.0, 1.0), p0)
    @test problem.noise_rate_prototype === nothing && problem.ps[:b] == 0.5
    # A matrix of noise has one column per Wiener process; the problem gets its prototype, dense or sparse.
    o = casadi.SX(1, 1)                              # a structural zero
    matrix = CasADiCodegen.Function("matrix", [u, p, t], [[b * x o 0.1; o b * y t]])
    G = [0.5 0.0 0.1; 0.0 1.0 0.25]
    dense = SciMLBase.SDEProblem(drift, matrix, u0, (0.0, 1.0), p0)
    @test dense.noise_rate_prototype == zeros(2, 3)
    D = fill(NaN, 2, 3)
    dense.f.g(D, u0, p0, s)
    @test D == G && dense.f.g(u0, p0, s) == G
    sparse = SciMLBase.SDEProblem(drift, matrix, u0, (0.0, 1.0), p0; sparse = true)
    prototype = sparse.noise_rate_prototype
    @test prototype isa SparseMatrixCSC && nnz(prototype) == 4 && sparse.f.jac_prototype isa SparseMatrixCSC
    # A sparse matrix of another pattern, as `zero` of the prototype in the caches of a solver, takes that of the noise.
    for S in (copy(prototype), zero(prototype))
        sparse.f.g(S, u0, p0, s)
        @test S == G && nnz(S) == 4
    end
    # Out of place, the noise is a static vector or matrix.
    static = SciMLBase.SDEProblem(drift, matrix, SVector(1.0, 2.0), (0.0, 1.0), p0; inplace = false)
    @test static.noise_rate_prototype isa SMatrix{2,3} && static.f.g(static.u0, p0, s) == G
    @test SciMLBase.SDEFunction(drift, diagonal; inplace = false).g(SVector(1.0, 2.0), p0, s) === SVector(0.5, 1.0)
    @test_throws "the arguments of" SciMLBase.SDEFunction(drift, CasADiCodegen.Function("w", [u], [x]))
    @test_throws "rows" SciMLBase.SDEFunction(drift, CasADiCodegen.Function("w", [u, p, t], [vcat(x, y, t)]))
end

@testset "DiscreteFunction and ImplicitDiscreteFunction from CasADi functions" begin
    # The map u⁺ = f(u, p, t) of two states, with the parameter a and the time, and the observed total.
    x, y, a, t = SX.sym("x"), SX.sym("y"), SX.sym("a"), SX.sym("t")
    step = CasADiCodegen.Function("step", [vcat(x, y), a, t], [vcat(a * x * y, x + t), x + y], ["u", "a", "t"], ["next", "total"])
    u0, p0, s = [2.0, 3.0], [0.5], 1.0
    problem = SciMLBase.DiscreteProblem(step, u0, (0.0, 4.0), p0)
    next = zeros(2)
    problem.f(next, u0, p0, s)
    @test SciMLBase.isinplace(problem) && next == [3.0, 3.0]
    @test problem.ps[:a] == 0.5 && SciMLBase.getu(problem, :total)(problem) == 5.0
    # Out of place, the map returns a static vector.
    static = SciMLBase.DiscreteProblem(step, SVector(2.0, 3.0), (0.0, 4.0), p0; inplace = false)
    @test !SciMLBase.isinplace(static) && static.f(static.u0, p0, s) === SVector(3.0, 3.0)
    @test_throws "column vectors of one size" SciMLBase.DiscreteFunction(CasADiCodegen.Function("w", [vcat(x, y)], [x]))
    # The residual 0 = F(u⁺, u, p, t) of an implicit map: a backward Euler step of u' = -a u³ with the step t, and the algebraic z = u².
    v, w, zn, z = SX.sym("v"), SX.sym("w"), SX.sym("zn"), SX.sym("z")
    residual = CasADiCodegen.Function("euler", [vcat(v, zn), vcat(w, z), a, t], [vcat(v - w + t * a * v^3, zn - v^2)])
    implicit = SciMLBase.ImplicitDiscreteProblem(residual, [1.0, 1.0], (0.0, 2.0), p0)
    r = fill(NaN, 2)
    implicit.f(r, [2.0, 1.0], [1.0, 9.0], p0, 0.5)
    @test SciMLBase.isinplace(implicit) && r == [3.0, -3.0] && implicit.ps[:a] == 0.5
    @test SciMLBase.ImplicitDiscreteFunction(residual; inplace = false)(SVector(2.0, 1.0), SVector(1.0, 9.0), p0, 0.5) === SVector(3.0, -3.0)
    # The residual takes the dual numbers of a nonlinear solver that differentiates it.
    @test ForwardDiff.jacobian(q -> (out = similar(q); implicit.f(out, q, [1.0, 9.0], p0, 0.5); out), [2.0, 1.0]) == [4.0 0.0; -4.0 1.0]
    # More equations than states give a least-squares problem, which needs its prototype.
    @test length(SciMLBase.ImplicitDiscreteFunction(CasADiCodegen.Function("r", [v, w], [vcat(v - w, v^2)])).resid_prototype) == 2
    @test_throws "the same size" SciMLBase.ImplicitDiscreteFunction(CasADiCodegen.Function("r", [v, vcat(w, z)], [v]))
end

# CasADi takes the derivatives that these options disable as zero in a call of an MX function.
@testset "disabled derivatives" begin
    x, p, t = MX.sym("x", 2), MX.sym("p", 2), MX.sym("t")
    marked(result, option, flags) = CasADiCodegen.Function("f", [x, p, t], [result], Dict(option => flags))
    pair(result, option, flags) = CasADiCodegen.Function("f", [x, p], [result], Dict(option => flags))
    rates, u, q = p .* x .^ 2, [1.0, 2.0], [3.0, 4.0]
    fixed_state, fixed_parameters = marked(rates, "is_diff_in", [false, true, true]), marked(rates, "is_diff_in", [true, false, true])
    fixed_result, plain = marked(rates, "is_diff_out", [false]), marked(rates, "is_diff_out", [true])

    @test_throws "the state; pass `jac = false` and `jvp = false`" SciMLBase.ODEFunction(fixed_state; jvp = true)
    @test_throws "the parameters; pass `paramjac = false`" SciMLBase.ODEFunction(fixed_parameters)
    @test_throws "`vjp_p = false`" SciMLBase.ODEFunction(fixed_parameters; paramjac = false, vjp_p = true)
    @test_throws "is_diff_out" SciMLBase.ODEFunction(fixed_result)
    # The derivatives that stay enabled are available.
    @test SciMLBase.ODEFunction(fixed_parameters; paramjac = false).jac(u, q, 0.0) == [6.0 0.0; 0.0 16.0]
    du = zeros(2)
    SciMLBase.ODEFunction(fixed_result; jac = false, paramjac = false)(du, u, q, 0.0)
    @test du == [3.0, 16.0]

    @test_throws "SDEFunction" SciMLBase.SDEFunction(fixed_state, plain)
    @test_throws "`paramjac = false`" SciMLBase.SDEFunction(fixed_parameters, plain)
    # The noise is not differentiated.
    @test SciMLBase.SDEFunction(plain, fixed_state).jac(u, q, 0.0) == [6.0 0.0; 0.0 16.0]

    @test_throws "`vjp = false`" SciMLBase.NonlinearFunction(pair(rates, "is_diff_in", [false, true]); jac = false, vjp = true)
    @test SciMLBase.NonlinearFunction(pair(rates, "is_diff_in", [true, false])).jac(u, q) == [6.0 0.0; 0.0 16.0]

    cost, enabled = pair(sum(rates), "is_diff_in", [false, true]), pair(sum(rates), "is_diff_in", [true, false])
    @test_throws "OptimizationFunction" SciMLBase.OptimizationFunction(cost)
    @test_throws "OptimizationFunction" SciMLBase.OptimizationFunction(enabled, pair(rates, "is_diff_out", [false]))
    @test SciMLBase.OptimizationFunction(enabled).grad(u, q) == [6.0, 16.0]

    # The initialization differentiates the algebraic equations and the conditions by the state and the solved parameters.
    start(f, c; options...) = SciMLBase.ODEFunction(f; jac = false, paramjac = false, initialization = c, options...)
    mass_matrix = [1.0 0.0; 0.0 0.0]
    condition = marked(x[1] - p[1], "is_diff_in", [true, false, true])
    @test_throws "the initialization" start(fixed_state, condition; mass_matrix)
    @test_throws "the parameters" start(plain, condition; mass_matrix, solved_parameters = [1])
    @test start(fixed_parameters, condition; mass_matrix).initialization_data !== nothing
end

@testset "ODEFunction checks the arguments and results" begin
    x, p, t = MX.sym("x", 2), MX.sym("p", 2), MX.sym("t", 2)
    f = CasADiCodegen.Function("f", [x, p, t], [x .* p])
    @test_throws "the time" SciMLBase.ODEFunction(f)
    @test_throws "the time" SciMLBase.DiscreteFunction(f)
    @test_throws "at least one result" SciMLBase.ODEFunction(CasADiCodegen.Function("f", [x], MX[]))
end
