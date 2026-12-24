# CasADi functions as the vector fields of bifurcation problems of BifurcationKit.jl.
import SciMLBase
import BifurcationKit as BK

# The normal form of a pitchfork, μ x - x³ + α y = 0, -y = 0, with the observed variable x².
x, y, μ, α = SX.sym("x"), SX.sym("y"), SX.sym("μ"), SX.sym("α")
pitchfork = CasadiFunction("pitchfork", [vcat(x, y), vcat(μ, α)], [vcat(μ * x - x^3 + α * y, -y), x^2],
                           ["u", "p"], ["residual", "square"])
pitchfork_problem = BK.BifurcationProblem(pitchfork, [:y => 0.5, :x => 1.0], [:μ => -1.0, :α => 1.0], :μ;
                                          record_from_solution = (:x, :μ, :square))

@testset "BifurcationProblem from a CasADi function by names" begin
    pb = pitchfork_problem
    @test BK.getu0(pb) == [1.0, 0.5] && BK.getparams(pb) == [-1.0, 1.0] && BK.getparam(pb) == -1.0
    u, p = [0.3, 0.2], [0.5, 2.0]
    d1, d2, d3 = [1.0, 2.0], [0.5, -1.0], [2.0, 1.0]
    @test BK.residual(pb, u, p) ≈ [0.5 * 0.3 - 0.3^3 + 2.0 * 0.2, -0.2]
    @test BK.jacobian(pb, u, p) ≈ [0.5-3*0.3^2 2.0; 0.0 -1.0]
    # The derivatives of the jet against the derivatives by hand, -6x for the second and -6 for the third.
    @test BK.dF(pb, u, p, d1) ≈ BK.jacobian(pb, u, p) * d1
    @test BK.d2F(pb, u, p, d1, d2) ≈ [-6 * 0.3 * 1.0 * 0.5, 0.0]
    @test BK.d3F(pb, u, p, d1, d2, d3) ≈ [-6 * 1.0 * 0.5 * 2.0, 0.0]
    @test BK.R01(pb, u, p) ≈ [0.3, 0.0] && BK.R11(pb, u, p, d1) ≈ [1.0, 0.0]
    # Complex directions, as for a Hopf point, give the complex bilinear form.
    @test BK.d2F(pb, u, p, d1 .+ im .* d2, d2) ≈ BK.d2F(pb, u, p, d1, d2) .+ im .* BK.d2F(pb, u, p, d2, d2)
    # The record holds a state, a parameter and an observed variable by name, at the value of the
    # continued parameter that BifurcationKit.jl passes.
    @test BK.record_from_solution(pb, u, 0.25) == (x = 0.3, μ = 0.25, square = 0.3^2)
end

@testset "another parameter through re_make" begin
    # (a + 2b) x - x³: the normal form in b has twice the coefficient of the one in a.
    a, b = SX.sym("a"), SX.sym("b")
    f = CasadiFunction("two", [x, vcat(a, b)], [(a + 2b) * x - x^3 + b])
    first_problem = BK.BifurcationProblem(f, [0.0], [0.5, -1.0], :a; record_from_solution = (:a, :b))
    pb = BK.re_make(first_problem; lens = BK.@optic(_[2]))
    @test BK.R01(pb, [0.3], [0.5, 2.0]) ≈ [2 * 0.3 + 1] && BK.R11(pb, [0.3], [0.5, 2.0], [1.0]) ≈ [2.0]
    @test BK.record_from_solution(pb, [0.3], 7.0) == (a = 0.5, b = 7.0)
    # The first problem keeps its parameter, and other changes keep the derivatives.
    @test BK.R01(first_problem, [0.3], [0.5, 2.0]) ≈ [0.3]
    @test BK.R01(BK.re_make(pb; u0 = [1.0]), [0.3], [0.5, 2.0]) ≈ [1.6]
    given = (; record_from_solution = (u, q; k...) -> (first = u[1],))
    @test BK.record_from_solution(BK.re_make(first_problem; lens = BK.@optic(_[2]), given...), [0.3], 7.0) == (first = 0.3,)
end

@testset "record along a curve of folds" begin
    # c1 + c2 x - x³ has folds at c2 = 3x², c1 = -2x³.
    c1, c2 = SX.sym("c1"), SX.sym("c2")
    f = CasadiFunction("fold", [x, vcat(c1, c2)], [c1 + c2 * x - x^3])
    pb = BK.BifurcationProblem(f, [-1.2], [-1.0, 1.0], :c1; record_from_solution = (:x, :c1, :c2))
    options = BK.ContinuationPar(p_min = -1.0, p_max = 1.0, ds = 0.01, dsmax = 0.05, nev = 1)
    branch = BK.continuation(pb, BK.PALC(), options)
    place = findfirst(point -> point.type in (:bp, :fold), branch.specialpoint)
    folds = BK.continuation(branch, place, BK.@optic(_[2]), BK.ContinuationPar(options; p_min = 0.5, p_max = 1.5, max_steps = 10))
    @test length(folds.branch) > 5
    @test folds.branch.c2 ≈ folds.param && folds.branch.c2 ≈ 3 .* folds.branch.x .^ 2 && folds.branch.c1 ≈ -2 .* folds.branch.x .^ 3
end

@testset "branch point and Hopf point of a continuation" begin
    options = BK.ContinuationPar(p_min = -1.0, p_max = 1.0, nev = 2)
    branch = BK.continuation(pitchfork_problem, BK.PALC(), options)
    points = filter(point -> point.type == :bp, branch.specialpoint)
    @test length(points) == 1 && abs(only(points).param) < 1e-3
    @test propertynames(branch.branch) ⊇ (:x, :μ, :square) && branch.branch.μ ≈ branch.param
    # The right side f(u, p, t) of an ODE without the time, in MX symbols: a Hopf point at μ = 0.
    u, ν, t = MX.sym("u", 2), MX.sym("ν"), MX.sym("t")
    r2 = u[1]^2 + u[2]^2
    rhs = CasadiFunction("hopf", [u, ν, t], [vcat(ν * u[1] - u[2] - u[1] * r2, u[1] + ν * u[2] - u[2] * r2)])
    hopf = BK.BifurcationProblem(rhs, [0.0, 0.0], [-1.0], :ν; record_from_solution = :u_0)
    @test BK.d2F(hopf, [0.1, 0.2], [0.3], [1.0, 0.0], [0.0, 1.0]) ≈ [-2 * 0.2, -2 * 0.1]
    branch = BK.continuation(hopf, BK.PALC(), options)
    points = filter(point -> point.type == :hopf, branch.specialpoint)
    @test length(points) == 1 && abs(only(points).param) < 1e-3
end

@testset "continuation to both sides of the first point" begin
    # BifurcationKit.jl makes a deep copy of the problem for it. The copy still changes its parameter.
    options = BK.ContinuationPar(p_min = -1.5, p_max = -0.5)
    branch = BK.continuation(pitchfork_problem, BK.PALC(), options; bothside = Val(true))
    @test all(extrema(branch.param) .≈ (-1.5, -0.5))
    copied = BK.re_make(deepcopy(pitchfork_problem); lens = BK.@optic(_[2]))
    @test BK.R01(copied, [0.3, 0.2], [0.5, 2.0]) ≈ [0.2, 0.0]
end

@testset "matrix code of a mapped residual" begin
    # expand = false reaches the residual and the derivatives, and gives the values of the scalar code.
    a, b = SX.sym("a"), SX.sym("b")
    cell = CasadiFunction("cell", [a, b], [b * a - a^3])
    v, ν = MX.sym("v", 6), MX.sym("ν")
    mapped = CasadiFunction("mapped", [v, ν], [casadi.vec(casadi.map(cell, 6)(casadi.reshape(v, 1, 6), casadi.repmat(ν, 1, 6)))])
    u, p, d1, d2 = collect(0.1:0.1:0.6), [0.7], ones(6), collect(1.0:6.0)
    for options in ((;), (; expand = false))
        pb = BK.BifurcationProblem(mapped, u, p, 1; options...)
        @test BK.residual(pb, u, p) ≈ 0.7 .* u .- u .^ 3
        @test BK.jacobian(pb, u, p) ≈ [i == j ? 0.7 - 3u[i]^2 : 0.0 for i in 1:6, j in 1:6]
        @test BK.d2F(pb, u, p, d1, d2) ≈ -6 .* u .* d1 .* d2
    end
end

@testset "BifurcationProblem checks its arguments" begin
    t = SX.sym("t")
    @test_throws "does not depend on the time" BK.BifurcationProblem(CasadiFunction("forced", [x, μ, t], [μ * x - t]), [0.0], [0.0], 1)
    @test_throws "no value to the elements [2]" BK.BifurcationProblem(pitchfork, [:x => 1.0], [-1.0, 1.0], :μ)
    @test_throws "two values to the element 1" BK.BifurcationProblem(pitchfork, [:x => 1.0, :y => 0.0, :x => 2.0], [-1.0, 1.0], :μ)
    @test_throws "not a parameter" BK.BifurcationProblem(pitchfork, [1.0, 0.5], [-1.0, 1.0], :x)
    v, ν = MX.sym("v"), MX.sym("ν")
    marked(flags) = CasadiFunction("marked", [v, ν], [ν * v - v^3], Dict("is_diff_in" => flags))
    @test_throws "the state; pass `jac = false` and `jet = false`" BK.BifurcationProblem(marked([false, true]), [1.0], [2.0], 1)
    @test_throws "the parameters; pass `jet = false`" BK.BifurcationProblem(marked([true, false]), [1.0], [2.0], 1)
    @test BK.jacobian(BK.BifurcationProblem(marked([true, false]), [1.0], [2.0], 1; jet = false), [1.0], [2.0]) == [-1.0;;]
end
