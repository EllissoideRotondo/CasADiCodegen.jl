# Nodes and functions of CasADi that have no instruction list: a B-spline, an
# interpolant, a tensor product, an assertion. CasADi keeps their data to
# itself, so the package reads it from the C code that CasADi generates, and
# the generated Julia code does not call CasADi. CasADi is the oracle.
import ForwardDiff
const K = CasADiCodegen.Codegen

node_ops(f) = Set(ins.op for ins in K.MXAlgorithm(f).instructions)
native(f; kwargs...) = build_function(f; nonzeros = true, expression = Val{false}, expand = false, kwargs...)
evaluated(g, f, nz) = g([fill(NaN, n) for n in nnz_out(f)], Tuple(nz))
agree(a, e; rtol = 1e-12) = length(a) == length(e) && all(isapprox(x, y; rtol, atol = 1e-13, nans = true) for (x, y) in zip(a, e))
all_agree(actual, expected; kwargs...) = all(agree(a, e; kwargs...) for (a, e) in zip(actual, expected))

"The function as a written module, evaluated on one vector of nonzeros per input: no part of it can call CasADi."
function written(f, nz; kwargs...)
    text = sprint(io -> generate_julia(f, io; module_name = :Written, name = :run!, expand = false, kwargs...))
    src = Module()
    Base.include_string(src, text)
    Base.invokelatest((r, a) -> src.Written.run_nonzeros!(r, a), [fill(NaN, n) for n in nnz_out(f)], Tuple(nz))
end

"The largest number of turns of a loop `for i = 1:n` in the expression `ex`."
longest_loop(_) = 0
function longest_loop(ex::Expr)
    turns = 0
    if ex.head === :for
        ranges = ex.args[1].head === :block ? ex.args[1].args : [ex.args[1]]
        for r in ranges
            range = r.args[2]
            range isa Expr && range.head === :call && range.args[1] === :(:) && all(a -> a isa Int, range.args[2:end]) &&
                (turns = max(turns, length(range.args[2]:range.args[end])))
        end
    end
    max(turns, maximum(longest_loop, ex.args; init = 0))
end

"Captured standard output of `run()`."
function printed(run)
    text = ""
    mktemp() do path, io
        redirect_stdout(run, io)
        close(io)
        text = read(path, String)
    end
    text
end

# The forms of a number in the C code of CasADi that no model of these tests holds.
@testset "numbers in the C code of CasADi" begin
    @test K.c_real("casadi_inf") == Inf && K.c_real("-INF") == -Inf && isnan(K.c_real("NAN")) && K.c_real("5.") == 5.0
end

# Points in a knot span, at a knot, at both ends, and out of the range.
const SPLINE_POINTS = [[0.4, 0.3], [1.0, 1.0], [0.0, 0.0], [3.0, 2.0], [2.5, 1.7], [2.9, 0.01], [-0.5, 1.0], [1.0, 2.5], [0.0, 2.0], [1.7, 1.2]]
const SPLINE_KNOTS = [[0.0, 0, 0, 1, 2.5, 3, 3, 3], [0.0, 0, 1, 2, 2]]       # degrees 2 and 1: 5 and 3 basis functions

@testset "B-spline node" begin
    x, c = MX.sym("x", 2), MX.sym("c", 30)
    coefficients = [sin(0.7k) + 0.1k for k in 1:30]
    @testset "fixed coefficients, lookup $mode" for mode in ("linear", "binary")
        options = Dict("lookup_mode" => [mode, mode])
        value = casadi.bspline(x, casadi.DM(coefficients), SPLINE_KNOTS, [2, 1], 2, options)
        f = CasADiCodegen.Function("spline", [x], [value, casadi.jacobian(value, x)])
        @test :OP_BSPLINE in node_ops(f)
        g = native(f)
        @test all(all_agree(evaluated(g, f, [p]), mx_casadi(f, [p])) for p in SPLINE_POINTS)
        mode == "binary" && continue        # the lookup mode changes the search only
        @test all(all_agree(written(f, [p]), mx_casadi(f, [p])) for p in SPLINE_POINTS[1:2])
        results, arguments = [zeros(2), zeros(4)], ([0.4, 0.3],)
        g(results, arguments)
        @test @allocated(g(results, arguments)) == 0
        # Dual numbers pass through the generated code.
        J = ForwardDiff.jacobian(p -> g([similar(p, 2), similar(p, 4)], (p,))[1], [0.4, 0.3])
        @test agree(vec(J), mx_casadi(f, [[0.4, 0.3]])[2])
    end
    @testset "coefficients that are an argument" begin
        value = casadi.bspline(x, c, SPLINE_KNOTS, [2, 1], 2, Dict())
        f = CasADiCodegen.Function("spline", [x, c], [value, casadi.jacobian(value, x), casadi.jacobian(value, c)])
        @test :OP_BSPLINE in node_ops(f)
        g = native(f)
        @test all(all_agree(evaluated(g, f, [p, coefficients]), mx_casadi(f, [p, coefficients])) for p in SPLINE_POINTS)
        @test all_agree(written(f, [[0.4, 0.3], coefficients]), mx_casadi(f, [[0.4, 0.3], coefficients]))
    end
    @testset "one dimension, degree $degree" for degree in 0:3
        knots = [fill(0.0, degree); [0.0, 1.0, 1.5, 4.0]; fill(4.0, degree)]
        t = MX.sym("t")
        f = CasADiCodegen.Function("curve", [t], [casadi.bspline(t, casadi.DM([1.0 + k^2 for k in 1:3+degree]), [knots], [degree], 1, Dict())])
        g = native(f)
        # At a knot the constant spline of CasADi writes out of its work space, so those points are left out for degree 0.
        points = degree == 0 ? (0.5, 1.2, 3.9, -1.0, 5.0) : (0.0, 0.5, 1.0, 1.2, 1.5, 3.9, 4.0, -1.0, 5.0)
        @test all(all_agree(evaluated(g, f, [[p]]), mx_casadi(f, [[p]])) for p in points)
    end
    # CasADi gives the derivative of a constant spline the degree -1 and writes out of its work space when
    # it evaluates it, so the reference is the exact value, zero.
    @testset "the derivative of a constant spline" begin
        t = MX.sym("t")
        slope = casadi.jacobian(casadi.bspline(t, casadi.DM([0.0, 1.0, 3.0]), [[0.0, 0.0, 1.0, 2.0, 2.0]], [1], 1, Dict()), t)
        f = CasADiCodegen.Function("curve", [t], [slope, casadi.jacobian(slope, t)])
        @test all(evaluated(native(f), f, [[p]]) == [[p < 1 ? 1.0 : 2.0], [0.0]] for p in (0.0, 0.5, 1.0, 1.5))
        @test written(f, [[0.5]]) == [[1.0], [0.0]]
        # Two dimensions, of which one is differentiated twice, with coefficients that are an argument.
        value = casadi.bspline(x, c, SPLINE_KNOTS, [2, 1], 2, Dict())
        second = casadi.jacobian(casadi.jacobian(value, x)[:, 2], x)
        h = CasADiCodegen.Function("surface", [x, c], [second])
        result = reshape(only(evaluated(native(h), h, [[0.4, 0.3], coefficients])), 2, 2)
        mixed = CasADiCodegen.Function("mixed", [x, c], [casadi.jacobian(casadi.jacobian(value, x)[:, 1], x)[:, 2]])
        @test agree(result[:, 1], only(mx_casadi(mixed, [[0.4, 0.3], coefficients]))) && result[:, 2] == [0.0, 0.0]
    end
end

@testset "place in a grid, lookup $mode" for mode in ("linear", "exact", "binary")
    v, x = MX.sym("v", 6), MX.sym("x", 5)
    f = CasADiCodegen.Function("place", [v, x], [casadi.low(v, x, Dict("lookup_mode" => mode))])
    grid = [-1.0, -0.4, 0.2, 0.8, 1.4, 2.0]
    for numbers in ([-3.0, -1.0, -0.4, 0.21, 0.8], [1.39, 1.4, 2.0, 2.5, 0.5], [0.2, 0.19999999999999998, 0.20000000000000004, 1.9, -0.99], [NaN, Inf, -Inf, 0.0, 1.0])
        @test isequal(evaluated(native(f), f, [grid, numbers]), mx_casadi(f, [grid, numbers]))
    end
    # The limits of the 64-bit whole numbers, to which the mode "exact" converts the place.
    large = [[0.0, 0.5, 1.0, 2.0, 3.0, 5.0], [9.21e18, prevfloat(2.0^63), 2.0^63, -2.0^63, nextfloat(-2.0^63)]]
    @test isequal(evaluated(native(f), f, large), mx_casadi(f, large))
end

@testset "sum of blocks" begin
    B = MX.sym("B", 2, 6)
    S = MX.sym("S", casadi.repmat(casadi.Sparsity.lower(2), 1, 3))
    for (f, n) in ((CasADiCodegen.Function("blocks", [B], [casadi.repsum(B, 1, 3), casadi.repsum(B, 2, 1)]), 12),
                   (CasADiCodegen.Function("sparse_blocks", [S], [casadi.repsum(S, 1, 3)]), 9))
        values = [[0.37k - 1.3 for k in 1:n]]
        @test :OP_HORZREPSUM in node_ops(f)
        @test isequal(evaluated(native(f), f, values), mx_casadi(f, values))
        @test isequal(written(f, values), mx_casadi(f, values))
    end
end

@testset "assertion" begin
    x, y = MX.sym("x", 3), MX.sym("y", 3)
    f = CasADiCodegen.Function("checked", [x, y], [2 * casadi.attachAssert(x, y[1] > 0, "the first number must be positive")])
    @test :OP_ASSERTION in node_ops(f)
    g = native(f)
    @test evaluated(g, f, [[1.0, 2.0, 3.0], [0.5, 0.0, 0.0]]) == [[2.0, 4.0, 6.0]]
    @test_throws AssertionError("the first number must be positive") evaluated(g, f, [[1.0, 2.0, 3.0], [-0.5, 0.0, 0.0]])
    @test_throws AssertionError written(f, [[1.0, 2.0, 3.0], [NaN, 0.0, 0.0]])
    @test written(f, [[1.0, 2.0, 3.0], [0.5, 0.0, 0.0]]) == [[2.0, 4.0, 6.0]]
    # An assertion without a text, on the value itself.
    s = MX.sym("s")
    plain = CasADiCodegen.Function("plain", [s], [casadi.attachAssert(s, s)])
    @test evaluated(native(plain), plain, [[1.0]]) == [[1.0]]
    @test_throws AssertionError("") evaluated(native(plain), plain, [[2.0]])
end

@testset "first nonzero" begin
    pattern = casadi.Sparsity.triplet(6, 1, [1, 3, 4], [0, 0, 0])
    s, v = MX.sym("s", pattern), MX.sym("v", 3)
    f = CasADiCodegen.Function("first", [s, v], [casadi.find(s), casadi.find(v)])
    @test :OP_FIND in node_ops(f)
    g = native(f)
    for values in ([0.0, 0, 0], [0.0, 2, 0], [0.0, 0, 5], [1.0, 0, 0], [0.0, NaN, 1.0])
        @test isequal(evaluated(g, f, [values, values]), mx_casadi(f, [values, values]))
    end
    @test isequal(written(f, [[0.0, 2, 0], [0.0, 0, 5]]), mx_casadi(f, [[0.0, 2, 0], [0.0, 0, 5]]))
end

@testset "print and pass" begin
    x, y = MX.sym("x", 2), MX.sym("y", 2)
    f = CasADiCodegen.Function("shown", [x, y], [2 * casadi.printme(x, y)])
    @test :OP_PRINTME in node_ops(f)
    g = native(f)
    result = [zeros(2)]
    @test printed(() -> g(result, ([1.5, 2.0], [7.0, 9.25]))) == "|> 7.0 : 1.5\n|> 9.25 : 2.0\n"
    @test result == [[3.0, 4.0]]
    # The scalar form of the same operation.
    a, b = SX.sym("a"), SX.sym("b")
    scalar = build_function(CasADiCodegen.Function("shown", [a, b], [casadi.printme(a, b) + 1]); nonzeros = true, expression = Val{false})
    @test printed(() -> scalar(result, ([0.5], [3.0]))) == "|> 3.0 : 0.5\n"
    @test result[1][1] == 1.5
end

@testset "tensor product" begin
    A, B, y = MX.sym("A", 24), MX.sym("B", 12), MX.sym("y", 2)
    cases = ["one index left" => CasADiCodegen.Function("t", [A, B, y], [casadi.einstein(A, B, [2, 3, 4], [4, 3], [2], [-1, -2, -3], [-3, -2], [-1])]),
             "added to a value" => CasADiCodegen.Function("t", [A, B, y], [casadi.einstein(A, B, y, [2, 3, 4], [4, 3], [2], [-1, -2, -3], [-3, -2], [-1])]),
             "outer product" => CasADiCodegen.Function("t", [A, B, y], [casadi.einstein(B, y, [12], [2], [12, 2], [-1], [-2], [-1, -2])]),
             "one operand twice" => (b = 2 * B[1:9]; CasADiCodegen.Function("t", [A, B, y], [casadi.einstein(b, b, [3, 3], [3, 3], [3, 3], [-1, -2], [-2, -3], [-1, -3])])),
             "one operand three times" => (b = 2 * B[1:9]; CasADiCodegen.Function("t", [A, B, y], [casadi.einstein(b, b, b, [3, 3], [3, 3], [3, 3], [-1, -2], [-2, -3], [-1, -3])])),
             "its gradient" => CasADiCodegen.Function("t", [A, B, y], [casadi.gradient(casadi.dot(casadi.einstein(A, B, [2, 3, 4], [4, 3], [2], [-1, -2, -3], [-3, -2], [-1]), y), A)])]
    # On aarch64, the compiled CasADi uses fused multiply-add instructions, which round once.
    same(a, b) = Sys.ARCH === :aarch64 ? all_agree(a, b; rtol = 1e-14) : isequal(a, b)
    @testset "$label" for (label, f) in cases
        @test :OP_EINSTEIN in node_ops(f)
        values = mx_inputs(f)
        @test same(evaluated(native(f), f, values), mx_casadi(f, values))
        label == "one index left" && @test same(written(f, values), mx_casadi(f, values))
    end
end

@testset "contracted Kronecker product" begin
    A, B, D = MX.sym("A", 4, 6), MX.sym("B", 2, 3), MX.sym("D", 2, 2)
    f = CasADiCodegen.Function("contract", [A, B, D], [casadi.kron_contract(A, B, true), casadi.kron_contract(A, D, false)])
    @test :OP_KRON_CONTRACT in node_ops(f)
    values = mx_inputs(f)
    # On ARM, the C compiler of CasADi fuses a product and a sum into one rounding.
    same(a, b) = Sys.ARCH === :aarch64 ? all(isapprox.(a, b; rtol = 1e-14)) : isequal(a, b)
    @test same(evaluated(native(f), f, values), mx_casadi(f, values))
    @test same(written(f, values), mx_casadi(f, values))
end

# With a sparse operand CasADi has no dense routine; the product becomes a list of terms.
@testset "contracted Kronecker product of sparse operands" begin
    lower, diagonal = casadi.Sparsity.lower, casadi.Sparsity.diag
    cases = [("sparse, sparse, inner", MX.sym("M", lower(4)), MX.sym("X", lower(2)), true),
             ("sparse, dense, inner", MX.sym("M", lower(4)), MX.sym("X", 2, 2), true),
             ("dense, sparse, inner", MX.sym("M", 4, 4), MX.sym("X", lower(2)), true),
             ("sparse, dense, outer", MX.sym("M", casadi.Sparsity.banded(6, 1)), MX.sym("X", 2, 3), false),
             ("dense, sparse, outer", MX.sym("M", 4, 6), MX.sym("X", diagonal(2)), false)]
    @testset "$label" for (label, M, X, inner) in cases
        y = casadi.kron_contract(M, X, inner)
        f = CasADiCodegen.Function("contract", [M, X], [y, casadi.jacobian(y, M), casadi.jacobian(y, X)])
        @test :OP_KRON_CONTRACT in node_ops(f)
        values = mx_inputs(f)
        @test all_agree(evaluated(native(f), f, values), mx_casadi(f, values); rtol = 1e-14)
    end
end

@testset "a value written to a file" begin
    pattern = casadi.Sparsity.lower(2)
    v = MX.sym("v", pattern)
    cd(mktempdir()) do
        f = CasADiCodegen.Function("traced", [v], [2 * casadi.dump(v, "trace")])
        @test :OP_DUMP in node_ops(f)
        g = native(f)
        @test evaluated(g, f, [[1.0, 3.0, 4.5]]) == [[2.0, 6.0, 9.0]]
        evaluated(g, f, [[5.0, 7.0, 8.0]])
        ours = [read("trace.00000$k.mtx", String) for k in 0:1]
        foreach(rm, readdir())
        f(casadi.DM(pattern, casadi.DM([1.0, 3.0, 4.5])))
        f(casadi.DM(pattern, casadi.DM([5.0, 7.0, 8.0])))
        @test ours == [read("trace.00000$k.mtx", String) for k in 0:1]
    end
end

# The emitter is tested on an algorithm made by hand for the one node that the
# front end cannot build: the lifted value of the lifted Newton method, which
# is its first operand.
@testset "lifted value" begin
    dense(n) = casadi.Sparsity.dense(n, 1)
    alg = K.MXAlgorithm("lifted", [K.MXInstruction(:OP_INPUT, [1], Int[], (1, 0)), K.MXInstruction(:OP_INPUT, [2], Int[], (2, 0)),
                                   K.MXInstruction(:OP_LIFT, [3], [1, 2], nothing), K.MXInstruction(:OP_OUTPUT, Int[], [3], (1, 0))],
                        [2, 2, 2], [dense(2), dense(2)], [dense(2)], ["x", "guess"], ["y"])
    @test compiled(alg)([zeros(2)], ([1.5, -2.0], [9.0, 9.0])) == [[1.5, -2.0]]
end

const TABLE_GRID = [[0.0, 1.0, 2.0, 3.5, 5.0], [0.0, 1.0, 2.0, 4.0]]
const TABLE_POINTS = [[0.3, 0.7], [1.0, 2.0], [4.99, 3.9], [-1.0, 5.0], [6.0, -2.0], [2.0, 1.0], [0.0, 0.0], [5.0, 4.0], [3.5, 2.0], [2.7, 3.1]]

@testset "interpolant functions" begin
    # Regression: a dual number at the end of the grid gave zero, and one at a knot the place of its partials.
    @testset "dual numbers at the knots, $kind" for kind in ("linear", "bspline")
        s = MX.sym("s")
        square = casadi.interpolant("square", kind, [collect(0.0:5.0)], collect(0.0:5.0) .^ 2)
        f = CasADiCodegen.Function("f", [s], [square(s), casadi.jacobian(square(s), s)])
        g = native(f)
        for at in 0.0:5.0, seed in (1.0, -1.0)
            y = g([zeros(ForwardDiff.Dual{Nothing,Float64,1}, 1) for _ in 1:2], ([ForwardDiff.Dual(at, seed)],))[1][1]
            value, slope = mx_casadi(f, [[at]])
            @test agree([ForwardDiff.value(y), ForwardDiff.partials(y, 1)], [value[1], seed * slope[1]]; rtol = 1e-10)
        end
    end
    x, c = MX.sym("x", 2), MX.sym("c", 40)
    values = [sin(0.9k) + 0.2k for k in 1:20]
    coefficients = [cos(0.4k) + 0.1k for k in 1:40]
    @testset "$kind with fixed values, lookup $modes" for (kind, modes) in (("linear", ["linear", "linear"]), ("bspline", ["binary", "linear"]))
        table = casadi.interpolant("table", kind, TABLE_GRID, values, Dict("lookup_mode" => modes))
        f = CasADiCodegen.Function("f", [x], [table(x) * 2, casadi.jacobian(table(x), x), CasADiCodegen.hessian(table(x), x)[1]])
        g = native(f)
        @test all(all_agree(evaluated(g, f, [p]), mx_casadi(f, [p]); rtol = 1e-10) for p in TABLE_POINTS)
        kind == "bspline" && continue       # the written module and the dual numbers take one path for both kinds
        @test all_agree(written(f, [[0.3, 0.7]]), mx_casadi(f, [[0.3, 0.7]]); rtol = 1e-10)
        J = ForwardDiff.jacobian(p -> g([similar(p, n) for n in nnz_out(f)], (p,))[1], [0.3, 0.7])
        @test agree(vec(J), 2 .* mx_casadi(f, [[0.3, 0.7]])[2]; rtol = 1e-10)
    end
    @testset "$kind with values that are an argument" for kind in ("linear", "bspline")
        table = casadi.interpolant("table", kind, TABLE_GRID, 2)
        f = CasADiCodegen.Function("f", [x, c], [table(x, c), casadi.jacobian(table(x, c), x), casadi.jacobian(table(x, c), c)])
        g = native(f)
        @test all(all_agree(evaluated(g, f, [p, coefficients]), mx_casadi(f, [p, coefficients]); rtol = 1e-8) for p in TABLE_POINTS)
    end
    # Bug: the grid was read as constant data, so a grid that is an argument threw a KeyError.
    @testset "linear with a grid that is an argument, values $(fixed ? "fixed" : "an argument")" for fixed in (true, false)
        g, v = MX.sym("g", 9), MX.sym("v", 20)
        table = fixed ? casadi.interpolant("table", "linear", [5, 4], values) : casadi.interpolant("table", "linear", [5, 4], 1)
        y = fixed ? table(x, g) : table(x, g, v)
        f = CasADiCodegen.Function("f", fixed ? [x, g] : [x, g, v], [y, casadi.jacobian(y, x)])
        inputs(p) = fixed ? [p, reduce(vcat, TABLE_GRID)] : [p, reduce(vcat, TABLE_GRID), values]
        @test all(all_agree(evaluated(native(f), f, inputs(p)), mx_casadi(f, inputs(p)); rtol = 1e-10) for p in TABLE_POINTS)
    end
    # Bug: with `inline`, CasADi writes the B-spline as inline code, which had no B-spline for this package to read.
    @testset "bspline with inline, values $(fixed ? "fixed" : "an argument")" for fixed in (true, false)
        table = casadi.interpolant("table", "bspline", TABLE_GRID, fixed ? values : 2, Dict("inline" => true, "lookup_mode" => ["binary", "linear"]))
        y = fixed ? table(x) : table(x, c)
        f = CasADiCodegen.Function("f", fixed ? [x] : [x, c], [y, casadi.jacobian(y, fixed ? x : c)])
        inputs(p) = fixed ? [p] : [p, coefficients]
        @test all(all_agree(evaluated(native(f), f, inputs(p)), mx_casadi(f, inputs(p)); rtol = 1e-8) for p in TABLE_POINTS)
    end
    @testset "a grid with equal steps and the exact lookup" begin
        table = casadi.interpolant("table", "linear", [[0.0, 0.5, 1.0, 1.5], [1.0, 2.0, 3.0]], collect(1.0:12.0) .^ 1.5, Dict("lookup_mode" => ["exact", "exact"]))
        f = CasADiCodegen.Function("f", [x], [table(x), casadi.gradient(table(x), x)])
        @test all(all_agree(evaluated(native(f), f, [p]), mx_casadi(f, [p]); rtol = 1e-10) for p in ([0.2, 1.3], [1.2, 2.9], [0.5, 2.0], [-1.0, 0.0], [2.0, 3.5]))
    end
    # Bug: the code copied the grid and the values into the work vector at each call, so a call
    # cost time in proportion to the table. The code reads them where they are, so no loop of
    # the code is as long as the table.
    @testset "tables read in place, $n points, values $(fixed ? "fixed" : "an argument")" for n in (101, 10001), fixed in (true, false)
        grid = collect(range(0.0, 10.0; length = n))
        table = casadi.interpolant("table", "linear", [grid], fixed ? grid .^ 2 : 1, Dict("inline" => true))
        t, v = MX.sym("t"), MX.sym("v", n)
        y = fixed ? table(t) : table(t, v)
        f = CasADiCodegen.Function("f", [t, v], [y, casadi.jacobian(y, t)])
        inputs = [[5.55], grid .^ 3]
        code = build_function(f; nonzeros = true)
        @test longest_loop(code) < n
        g = build_function(f; nonzeros = true, expression = Val{false})
        @test all_agree(evaluated(g, f, inputs), mx_casadi(f, inputs); rtol = 1e-10)
        results, arguments = [zeros(k) for k in nnz_out(f)], Tuple(inputs)
        g(results, arguments)
        @test @allocated(g(results, arguments)) == 0
        n == 101 || continue
        # The derivative by the values, as code and with dual numbers, and the code split into sub-functions.
        by_values = CasADiCodegen.Function("by_values", [t, v], [casadi.jacobian(y, v)])
        @test all_agree(evaluated(native(by_values), by_values, inputs), mx_casadi(by_values, inputs); rtol = 1e-10)
        J = ForwardDiff.jacobian(w -> g([similar(w, k) for k in nnz_out(f)], ([5.55], w))[1], inputs[2])
        @test agree(vec(J), dense_values(by_values(casadi.DM(5.55), casadi.DM(inputs[2]))); rtol = 1e-10)
        @test all_agree(evaluated(native(f; chunk_size = 2), f, inputs), mx_casadi(f, inputs); rtol = 1e-10)
    end
    @testset "the interpolant itself" begin
        table = casadi.interpolant("table", "bspline", TABLE_GRID, values)
        out = build_function(table; expression = Val{false})[1]
        @test out([0.3, 0.7])[1] ≈ dense_values(table(casadi.DM([0.3, 0.7])))[1] rtol = 1e-12
    end
end

# CasADi evaluates `blazing_spline` only with a C compiler and further headers, so the oracle
# is its ordinary B-spline node of degree 3 on the same knots and coefficients.
const CUBIC_KNOTS = [[0.0, 0, 0, 0, 1, 2.5, 3, 3, 3, 3], [-1.0, -1, -1, -1, 0.5, 2, 2, 2, 2], [0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                     [0.0, 0, 0, 0, 1, 1, 1, 1], [0.0, 0, 0, 0, 2, 2, 3, 4, 4, 4, 4]]
const CUBIC_POINTS = [[0.4, 0.3, 4.2, 0.7, 1.1], [1.0, 0.5, 5.0, 0.2, 2.0], [0.0, -1.0, 3.5, 0.0, 0.0], [3.0, 2.0, 6.0, 1.0, 4.0], [2.7, 1.9, 4.0, 0.5, 3.5]]

@testset "blazing_spline" begin
    options = Dict("pedantic_mode_size" => "ignore", "pedantic_mode_order" => "ignore")
    spline(knots; kwargs...) = casadi.blazing_spline("spline", knots, merge(options, Dict{String,Any}(string(k) => v for (k, v) in kwargs)))
    count(knots) = prod(k -> length(k) - 4, knots)
    coefficients(knots) = [sin(0.7k) + 0.01k for k in 1:count(knots)]
    # The value, the gradient and the Hessian by the point.
    with_derivatives(y, x, others...) = CasADiCodegen.Function("f", [x, others...], [y, casadi.jacobian(y, x), CasADiCodegen.hessian(y, x)[1]])
    function oracle(knots)
        x, c = MX.sym("x", length(knots)), MX.sym("c", count(knots))
        with_derivatives(casadi.bspline(x, c, knots, fill(3, length(knots)), 1), x, c)
    end
    @testset "$n dimensions" for n in 1:5
        knots = CUBIC_KNOTS[1:n]
        x, c = MX.sym("x", n), MX.sym("c", count(knots))
        f = with_derivatives(spline(knots; precompute_coeff = n <= 3)(x, c), x, c)
        g, expected = native(f), oracle(knots)
        for p in CUBIC_POINTS
            nz = [p[1:n], coefficients(knots)]
            @test all_agree(evaluated(g, f, nz), mx_casadi(expected, nz); rtol = 1e-10)
        end
        outside = [[p[1:n-1]; 20.0] for p in CUBIC_POINTS[1:1]]
        @test all(iszero, reduce(vcat, evaluated(g, f, [outside[1], coefficients(knots)])))
    end
    knots = CUBIC_KNOTS[1:2]
    x, c, t = MX.sym("x", 2), MX.sym("c", count(knots)), MX.sym("t", sum(length, knots))
    expected = oracle(knots)
    @testset "lookup $mode, precompute_coeff $coeff" for mode in ("linear", "binary"), coeff in (true, false)
        f = with_derivatives(spline(knots; lookup_mode = [mode, mode], precompute_coeff = coeff)(x, c), x, c)
        nz = [CUBIC_POINTS[1][1:2], coefficients(knots)]
        @test all_agree(evaluated(native(f), f, nz), mx_casadi(expected, nz); rtol = 1e-10)
    end
    @testset "knots that are an argument, precompute_grid $grid" for grid in (true, false)
        f = with_derivatives(spline(length.(knots); precompute_grid = grid)(x, c, t), x, c, t)
        g = native(f)
        for p in CUBIC_POINTS
            nz = [p[1:2], coefficients(knots)]
            @test all_agree(evaluated(g, f, [nz; [reduce(vcat, knots)]]), mx_casadi(expected, nz); rtol = 1e-10)
        end
    end
    @testset "written module, no allocation" begin
        f = with_derivatives(spline(knots)(x, c), x, c)
        nz = [CUBIC_POINTS[1][1:2], coefficients(knots)]
        @test all_agree(written(f, nz), evaluated(native(f), f, nz); rtol = 1e-14)
        call, w = K.blazing_spline_call(spline(knots)).f, (nz[1], nz[2])
        allocated(call, w) = (call(w...); @allocated call(w...))
        @test allocated(call, w) == 0
    end
    @testset "the spline itself, Float32" begin
        g = build_function(spline(knots); expression = Val{false})[1]
        point, values = CUBIC_POINTS[1][1:2], coefficients(knots)
        y = only(mx_casadi(expected, [point, values])[1])
        @test only(g(point, values)) ≈ y rtol = 1e-12
        @test only(g(Float32.(point), Float32.(values))) ≈ y rtol = 1e-5
    end
    @testset "dual numbers by the point, the coefficients and the knots" begin
        f = CasADiCodegen.Function("f", [x, c, t], [spline(length.(knots))(x, c, t)])
        g = native(f)
        value(z) = g([similar(z, 1)], (z[1:2], z[3:2+count(knots)], z[3+count(knots):end]))[1][1]
        stacked = [[0.4, 0.3]; coefficients(knots); reduce(vcat, knots)]
        slopes = ForwardDiff.gradient(value, stacked)
        nz = [stacked[1:2], coefficients(knots)]
        @test agree(slopes[1:2], mx_casadi(expected, nz)[2]; rtol = 1e-10)
        # The value is linear in the coefficients, so a unit vector gives the slope by one of them.
        basis = [mx_casadi(expected, [nz[1], Float64.(1:count(knots) .== k)])[1][1] for k in 1:count(knots)]
        @test agree(slopes[3:2+count(knots)], basis; rtol = 1e-10)
        k = 2 + count(knots) + 5             # the inner knot 1.0 of the first dimension
        moved(h) = value(stacked .+ h .* (eachindex(stacked) .== k))
        @test slopes[k] ≈ (moved(1e-5) - moved(-1e-5)) / 2e-5 rtol = 1e-7
        @test agree(vec(ForwardDiff.hessian(p -> value([p; stacked[3:end]]), nz[1])), mx_casadi(expected, nz)[3]; rtol = 1e-9)
    end
    # Regression: fewer than eight knots were read beyond the end of the arrays.
    @testset "the smallest number of knots" begin
        x, c = MX.sym("x"), MX.sym("c", 4)
        knots, nz = [[0.0, 1, 2, 3, 4, 5, 6, 7]], [[3.25], [1.0, -2.0, 0.5, 3.0]]
        f = with_derivatives(spline(knots)(x, c), x, c)
        @test all_agree(evaluated(native(f), f, nz), mx_casadi(oracle(knots), nz); rtol = 1e-10)
        for n in 5:7
            short = [collect(1.0:n)]
            c = MX.sym("c", n - 4)
            @test_throws "at least 8 knots" native(CasADiCodegen.Function("f", [x, c], [spline(short)(x, c)]))
        end
    end
    # Regression: at the second knot, all basis functions of degree 0 were one.
    @testset "the second knot, repeated $m times" for m in 1:4
        x, c = MX.sym("x"), MX.sym("c", 8)
        knots = [[fill(-1.0, m - 1); -1.0 .+ 0.3 .* (m == 1 ? (-1:10) : (0:12-m))]]
        second = knots[1][2]
        f = with_derivatives(spline(knots)(x, c), x, c)
        at(p) = evaluated(native(f), f, [[p], coefficients(knots)])
        @test all_agree(at(second), at(second + 1e-9); rtol = 1e-6)
    end
    @testset "switches at repeated knots" begin
        repeated(m) = [[zeros(4); fill(1.0, m); fill(3.0, 4)]]
        kind(knots, order) = (f = spline(knots); foreach(_ -> f = only(filter(g -> casadi.class_name(g) == "BlazingSplineFunction", casadi.find_functions(casadi.jacobian(f)))), 1:order); K.blazing_spline_kind(f))
        @test [kind(repeated(m), 0) for m in 0:4] == [nothing, nothing, nothing, :kink, :jump]
        @test [kind(repeated(1), order) for order in 0:2] == [nothing, nothing, :kink]
    end
end

# A map calls its body in one loop, so the size of the code does not depend on
# the number of columns (bug: every map was unrolled).
@testset "a map is a loop" begin
    x, s = MX.sym("x", 2), MX.sym("s", casadi.Sparsity.lower(2))
    body = CasADiCodegen.Function("body", [x, s], [casadi.sin(x) * x[1] + s[2, 1], casadi.mtimes(s, x)])
    mapped(n, kind) = let X = MX.sym("X", 2, n), S = MX.sym("S", casadi.repmat(casadi.Sparsity.lower(2), 1, n))
        CasADiCodegen.Function("f", [X, S], [casadi.map(body, n, kind)(X, S)...])
    end
    code_length(f) = length(string(build_function(f; nonzeros = true, expression = Val{true}, expand = false)))
    @testset "$kind" for kind in ("serial", "thread", "openmp")
        f = mapped(3, kind)
        @test isequal(evaluated(native(f), f, mx_inputs(f)), mx_casadi(f, mx_inputs(f)))
        # Longer numbers only; both sizes write their results to `res` without the frame (`DIRECT_RESULT`).
        @test code_length(mapped(300, kind)) <= 1.1 * code_length(mapped(40, kind))
    end
    @testset "derivatives, which are maps of the derivatives of the body" begin
        f = mapped(3, "serial")
        X, S = casadi.mx_in(f)
        y = f(X, S)
        J = CasADiCodegen.Function("J", [X, S], [casadi.jacobian(y[1], X), CasADiCodegen.hessian(casadi.sumsqr(y[2]), X)[1]])
        @test all_agree(evaluated(native(J), J, mx_inputs(J)), mx_casadi(J, mx_inputs(J)); rtol = 1e-12)
    end
end

"Write the C code `text` to the file `name.c` in `directory` and return its path."
write_source(directory, name, text) = (path = joinpath(directory, name * ".c"); write(path, text); path)

# A function of a compiled library is called directly. The library here is the
# C code that CasADi generates for a function, compiled with the C compiler of
# the machine; without a compiler the scenario is skipped.
nested_values(f, u) = ForwardDiff.jacobian(w -> vec(ForwardDiff.jacobian(f, w)), u)

@testset "external function" begin
    compiler = something(Sys.which("cc"), Sys.which("gcc"), Some(nothing))
    if compiler === nothing
        @test_skip "no C compiler"
    else
        directory = mktempdir()
        a, q = SX.sym("a", 2), SX.sym("q")
        model = CasADiCodegen.Function("model", [a, q], [casadi.sin(a) * q, casadi.dot(a, a), SX(2, 1)])
        cd(directory) do
            casadi.generate(model, "model.c", Dict("with_header" => false))
            run(`$compiler -shared -fPIC -O1 model.c -o libmodel.so`)
        end
        external = casadi.external("model", joinpath(directory, "libmodel.so"))
        @test K.external_library(external) == joinpath(directory, "libmodel.so")
        # Regression: a file of the current directory whose name is another text of the serial form is not the library.
        cd(directory) do
            foreach(name -> write(name, "text"), ("model", "source", "i0", "o0", "DllLibrary"))
            @test K.external_library(external) == joinpath(directory, "libmodel.so")
            @test K.external_library(casadi.external("model", "./libmodel.so")) == joinpath(pwd(), "libmodel.so")
        end
        if !Sys.iswindows()
            accented = mkdir(joinpath(directory, "modèle"))
            cp(joinpath(directory, "libmodel.so"), joinpath(accented, "libmodel.so"))
            @test K.external_library(casadi.external("model", joinpath(accented, "libmodel.so"))) == joinpath(accented, "libmodel.so")
        end
        x, p = MX.sym("x", 2), MX.sym("p")
        f = CasADiCodegen.Function("f", [x, p], [external(x, p)[1] * 2 + external(2 * x, p)[2], external(x, p)[3]])
        g = native(f)
        values = [[0.4, -1.1], [2.5]]
        @test isequal(evaluated(g, f, values), mx_casadi(f, values))
        results, arguments = [zeros(2), zeros(0)], Tuple(values)
        g(results, arguments)
        @test @allocated(g(results, arguments)) <= 512        # 256 bytes on Julia 1.13, for the two calls of the library; the bound leaves room for another version
        @test isequal(written(f, values), mx_casadi(f, values))
        dual = ForwardDiff.Dual(0.4, 1.0)
        @test_throws "has no derivative of \"model\"" g([fill(dual, 2), fill(dual, 0)], ([dual, dual], [dual]))
        @test_throws "takes Float64 and dual numbers of Float64 only" K.external_call(external).f(Float32[1, 2], [1.0])
        # The input `q` is an upper triangular matrix, and the third result has a structural zero.
        @testset "derivatives from $label" for (label, count) in (("Jacobians", 1), ("directions", 2))
            a, q = SX.sym("a", 2), SX.sym("q", casadi.Sparsity.upper(2))
            source = CasADiCodegen.Function("smooth$count", [a, q], [casadi.sin(a) .* q[1, 2] + q * a, SX(2, 1), K.vertcat(SX[a[1] * a[2] * q[2, 2], SX(1, 1), exp(a[1])])])
            derivative = count == 1 ? casadi.jacobian(source) : casadi.forward(source, 1)
            second = count == 1 ? casadi.jacobian(derivative) : casadi.forward(derivative, 1)
            cd(directory) do
                generator = casadi.CodeGenerator("smooth$count.c")
                foreach(f -> casadi.add(generator, f), (source, derivative, second))
                casadi.generate(generator)
                run(`$compiler -shared -fPIC -O1 smooth$count.c -o libsmooth$count.so`)
            end
            library = casadi.external("smooth$count", joinpath(directory, "libsmooth$count.so"))
            compiled, plain_code = K.external_call(library).f, native(source)
            whole(v) = (T = eltype(v); vcat(plain_code([zeros(T, 2), T[], zeros(T, 2)], (v[1:2], v[3:5]))...))
            called(v) = vcat(compiled(v[1:2], v[3:5])...)
            v = [0.4, -1.1, 0.7, 2.5, -0.3]
            @test called(v) ≈ whole(v)
            @test ForwardDiff.jacobian(called, v) ≈ ForwardDiff.jacobian(whole, v)
            nested(f) = ForwardDiff.jacobian(u -> vec(ForwardDiff.jacobian(f, u)), v)
            @test nested(called) ≈ nested(whole)
            # One argument has no derivatives.
            @test ForwardDiff.jacobian(u -> vcat(compiled(u, v[3:5])...), v[1:2]) ≈ ForwardDiff.jacobian(whole, v)[:, 1:2]
            @test_throws "has no derivative" ForwardDiff.jacobian(u -> vec(nested_values(called, u)), v)
            # The generated code of a graph that calls the library.
            x = MX.sym("x", 2)
            outer(f) = native(CasADiCodegen.Function("outer", [x], [f(2x, MX(casadi.DM(casadi.Sparsity.upper(2), v[3:5])))[1]]))
            slope(g) = ForwardDiff.jacobian(u -> g([similar(u)], (u,))[1], v[1:2])
            @test slope(outer(library)) ≈ slope(outer(source))
        end
        @test_throws "is not a file" K.external_library(model)
        # The code copies a strided argument before the library reads it as adjacent values.
        A = [0.4 -1.1 9.0; 7.0 8.0 9.0]
        @test isequal(written(f, [view(A, 1, 1:2), [2.5]]), mx_casadi(f, values))
        lone = native(external)
        out = [zeros(2), zeros(1), zeros(0)]
        lone(out, (view(A, 1, 1:2), [2.5]))
        @test out[1] ≈ sin.([0.4, -1.1]) .* 2.5
        # A library without the optional functions, and a function that fails.
        write(joinpath(directory, "bare.c"), "int bare(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = 3 * arg[0][0]; return arg[0][0] < 0; }")
        run(`$compiler -shared -fPIC $(joinpath(directory, "bare.c")) -o $(joinpath(directory, "libbare.so"))`)
        bare = K.ExternalCall("bare", joinpath(directory, "libbare.so"), [1], [1])
        @test bare([2.0]) == ([6.0],)
        @test_throws "failed with the code 1" bare([-2.0])
        # A library written by hand, without sparsity patterns.
        write(joinpath(directory, "cube.c"), """
            int cube(const double** arg, double** res, long long* iw, double* w, int mem) { double x = arg[0][0]; res[0][0] = x * x * x; return 0; }
            int fwd1_cube(const double** arg, double** res, long long* iw, double* w, int mem) { double x = arg[0][0]; res[0][0] = 3 * x * x * arg[2][0]; return 0; }
            """)
        run(`$compiler -shared -fPIC $(joinpath(directory, "cube.c")) -o $(joinpath(directory, "libcube.so"))`)
        cube = native(casadi.external("cube", joinpath(directory, "libcube.so")))
        @test ForwardDiff.derivative(x -> cube([[x]], ([x],))[1][1], 2.0) == 12.0
        # Regression: `fwd1_f` without patterns of its own was refused when `f` has a sparse argument or result.
        write(joinpath(directory, "corner.c"), """
            static const long long upper[] = {2, 2, 0, 1, 3, 0, 0, 1}, lower_left[] = {2, 2, 0, 1, 1, 1};
            const long long* corner_sparsity_in(long long i) { return upper; }
            const long long* corner_sparsity_out(long long i) { return lower_left; }
            int corner(const double** arg, double** res, long long* iw, double* w, int mem) { const double* u = arg[0]; res[0][0] = u[0] * u[1] + u[2] * u[2]; return 0; }
            int fwd1_corner(const double** arg, double** res, long long* iw, double* w, int mem) {
                const double *u = arg[0], *d = arg[2];
                res[0][0] = d[0] * u[1] + u[0] * d[1] + 2 * u[2] * d[2];
                return 0;
            }
            """)
        run(`$compiler -shared -fPIC $(joinpath(directory, "corner.c")) -o $(joinpath(directory, "libcorner.so"))`)
        corner = K.ExternalCall("corner", joinpath(directory, "libcorner.so"), [3], [1])
        @test ForwardDiff.gradient(u -> only(corner(u)[1]), [2.0, 3.0, 5.0]) == [3.0, 2.0, 10.0]
        # Compiled code has the precision of Float64.
        slope_of(T) = ForwardDiff.derivative(x -> bare_cube([x])[1][1], T(2))
        bare_cube = K.ExternalCall("cube", joinpath(directory, "libcube.so"), [1], [1])
        @test slope_of(Float32) == slope_of(Int) == 12.0
        @test_throws "takes Float64 and dual numbers of Float64 only" slope_of(BigFloat)
        # A derivative function with other numbers of arguments or results.
        for (name, prefix, count, expected) in (("fewer", "fwd1_", "n_in", 3), ("many", "fwd1_", "n_out", 1), ("block", "jac_", "n_in", 2))
            write(joinpath(directory, "$name.c"), """
                static const long long scalar[] = {1, 1, 1};
                int $name(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = arg[0][0]; return 0; }
                long long $prefix$(name)_$count(void) { return 5; }
                const long long* $prefix$(name)_sparsity_out(long long i) { return scalar; }
                int $prefix$name(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = 1; return 0; }
                """)
            run(`$compiler -shared -fPIC $(joinpath(directory, "$name.c")) -o $(joinpath(directory, "lib$name.so"))`)
            wrong = K.ExternalCall(name, joinpath(directory, "lib$name.so"), [1], [1])
            @test_throws "\"$prefix$(name)_$count\" gives 5, and the derivative of \"$name\" needs $expected" ForwardDiff.derivative(x -> wrong([x])[1][1], 2.0)
        end
        # Regression: a refused memory object went to the function as the place -1.
        write(joinpath(directory, "busy.c"), """
            int busy_checkout(void) { return -1; }
            void busy_release(int mem) {}
            int busy(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = mem; return 0; }
            """)
        run(`$compiler -shared -fPIC $(joinpath(directory, "busy.c")) -o $(joinpath(directory, "libbusy.so"))`)
        @test_throws "\"busy\" gave no memory object" K.ExternalCall("busy", joinpath(directory, "libbusy.so"), [1], [1])([1.0])
        @testset "a relative path in another directory" begin
            first_place, second_place = (mkdir(joinpath(directory, name)) for name in ("first", "second"))
            for (place, factor) in ((first_place, 3), (second_place, 5))
                run(`$compiler -shared -fPIC -DFACTOR=$factor $(write_source(place, "rel", "int rel(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = FACTOR * arg[0][0]; return 0; }")) -o $(joinpath(place, "librel.so"))`)
            end
            rel = cd(() -> casadi.external("rel", "./librel.so"), first_place)
            @test cd(() -> native(rel)([zeros(1)], ([1.0],)), first_place) == [[3.0]]
            @test_throws "give `external` an absolute path" cd(() -> native(rel), second_place)
            @test_throws "the absolute path" cd(() -> native(rel), directory)
            # The rule of Windows, which lists loaded libraries by absolute paths.
            one, two = joinpath(first_place, "librel.so"), joinpath(second_place, "librel.so")
            cd(first_place) do
                @test K.is_only_loaded("./librel.so", [one, "libother.so"])
                @test !K.is_only_loaded("./librel.so", [two])
                @test !K.is_only_loaded("./librel.so", [one, two])
                @test !K.is_only_loaded("./librel.so", String[])
            end
        end
        @testset "a library with a configuration" begin
            source = write_source(directory, "cfg", """
                #include <stdlib.h>
                static double gain = 1;
                static int calls = 0;
                void cfg_incref(void) {}
                void cfg_decref(void) {}
                int cfg_config(int argc, const char** argv) { gain = argc > 1 ? atof(argv[argc-1]) : 100 * argc; calls++; return gain < 0; }
                int cfg(const double** arg, double** res, long long* iw, double* w, int mem) { res[0][0] = gain * arg[0][0] + 1000 * calls; return 0; }
                """)
            # The copy of the library is one that CasADi has not opened, as in another process.
            for (label, options, gain) in (("arguments", Dict("config_args" => ["6", "7"]), 7), ("none", Dict(), 100))
                opened, copied = (joinpath(directory, "lib$label$k.so") for k in 1:2)
                foreach(library -> run(`$compiler -shared -fPIC $source -o $library`), (opened, copied))
                cfg = casadi.external("cfg", opened, options)
                @test native(cfg)([zeros(1)], ([1.0],)) == [[1000.0 + gain]]
                text = replace(sprint(io -> generate_julia(cfg, io; module_name = :Cfg)), escape_string(opened) => escape_string(copied))
                @test occursin(escape_string(copied), text)
                code = Module()
                Base.include_string(code, text)
                @test Base.invokelatest(code.Cfg.cfg, [1.0]) == [1000.0 + gain]
            end
            @test_throws "the configuration of the external function \"cfg\" failed" K.ExternalCall("cfg", joinpath(directory, "libnone1.so"), [1], [1], ["-1"])
        end
        @testset "a library with other sizes" begin
            library = joinpath(directory, "libmodel.so")
            @test K.ExternalCall("model", library, [2, 1], [2, 1, 0]) isa K.ExternalCall
            @test_throws "has changed" K.ExternalCall("model", library, [2, 1], [1, 1, 0])
            @test_throws "has changed" K.ExternalCall("model", library, [3, 1], [2, 1, 0])
            @test_throws "has changed" K.ExternalCall("model", library, [2], [2, 1, 0])
            @test_throws "has changed" K.ExternalCall("model", library, [2, 1, 1], [2, 1, 0])
            # The pattern of an input that the library does not have is null.
            write_source(directory, "few", """
                const long long* few_sparsity_in(long long i) { return 0; }
                int few(const double** arg, double** res, long long* iw, double* w, int mem) { return 0; }
                """)
            run(`$compiler -shared -fPIC $(joinpath(directory, "few.c")) -o $(joinpath(directory, "libfew.so"))`)
            @test_throws "has changed" K.ExternalCall("few", joinpath(directory, "libfew.so"), [1], [1])
        end
    end
end

# The Newton rootfinder of CasADi is the same iteration in Julia code.
@testset "Newton rootfinder of CasADi" begin
    x, L, a = MX.sym("x", 2), MX.sym("L", casadi.Sparsity.lower(2)), MX.sym("a")
    residual = CasADiCodegen.Function("residual", [x, L], [casadi.mtimes(L, x) + x .^ 3 - 1])
    values = [[0.4, 0.9], [1.3, 0.2, 0.7]]
    @testset "$label" for (label, options) in ("the options of CasADi" => Dict(), "no line search" => Dict("line_search" => false),
                                                "other tolerances" => Dict("abstol" => 1e-6, "abstolStep" => 1e-3))
        newton = casadi.rootfinder("newton", "newton", residual, options)
        f = CasADiCodegen.Function("f", [x, L], [newton(x, L), casadi.jacobian(newton(x, L), L)])
        g = native(f)
        @test all_agree(evaluated(g, f, values), mx_casadi(f, values); rtol = 1e-11)
        isempty(options) || continue        # the options change numbers of the iteration only
        @test all_agree(written(f, values), mx_casadi(f, values); rtol = 1e-11)
        results, arguments = [zeros(2), zeros(6)], Tuple(values)
        g(results, arguments)
        @test @allocated(g(results, arguments)) <= 1024       # 304 bytes on Julia 1.13, for the calls of the solver; the bound leaves room for another version
    end
    # The unknown is the second input, the residual is the second result, and the other result is given at the root.
    shifted = CasADiCodegen.Function("shifted", [a, x], [x * a, x .^ 2 - a])
    newton = casadi.rootfinder("newton", "newton", shifted, Dict("implicit_input" => true, "implicit_output" => true))
    f = CasADiCodegen.Function("f", [a, x], collect(newton(a, x)))
    g = native(f)
    @test all_agree(evaluated(g, f, [[2.0], [3.0, 1.0]]), mx_casadi(f, [[2.0], [3.0, 1.0]]); rtol = 1e-12)
    # Dual numbers go through the iteration: the derivative of the root of x^2 = a is 1 / (2 x).
    slope = ForwardDiff.derivative(t -> g([zeros(typeof(t), 2), zeros(typeof(t), 2)], ([t], [3.0, 1.0]))[2][1], 2.0)
    @test slope ≈ 1 / (2 * sqrt(2.0)) rtol = 1e-10
    # The front end gives a whole number as 1, so this is a limit of one iteration: CasADi fails, and so does the code.
    limited(options) = (r = casadi.rootfinder("limited", "newton", shifted, merge(Dict{String,Any}("implicit_input" => true, "implicit_output" => true), options));
                        CasADiCodegen.Function("f", [a, x], collect(r(a, x))))
    @test_throws "the Newton rootfinder \"limited\" failed" evaluated(native(limited(Dict("max_iter" => 1))), limited(Dict("max_iter" => 1)), [[2.0], [3.0, 1.0]])
    quiet = limited(Dict("max_iter" => 1, "error_on_fail" => false))
    @test all_agree(evaluated(native(quiet), quiet, [[2.0], [3.0, 1.0]]), mx_casadi(quiet, [[2.0], [3.0, 1.0]]); rtol = 1e-12)
    # Without an iteration, the root is the first guess, and the other result is its value there. CasADi leaves the latter undefined.
    none = limited(Dict("max_iter" => 0, "error_on_fail" => false))
    @test evaluated(native(none), none, [[2.0], [3.0, 1.0]]) == [[6.0, 2.0], [3.0, 1.0]]
    # No step above the tolerance makes this residual smaller, so the line search fails as that of CasADi does.
    stuck = casadi.rootfinder("stuck", "newton", CasADiCodegen.Function("r", [a], [a^2 + 1]), Dict("error_on_fail" => false, "abstolStep" => 1.0))
    h = CasADiCodegen.Function("h", [a], [stuck(a)])
    @test all(all_agree(evaluated(native(h), h, [[start]]), mx_casadi(h, [[start]]); rtol = 1e-12) for start in (0.1, 0.5))
    @test evaluated(native(h), h, [[0.1]]) == [[0.1]]
end

# A Jacobian of 60 rows and about 3 elements per row gets the sparse LU factorization.
@testset "Newton rootfinder of CasADi with a sparse Jacobian" begin
    n = 60
    z, q = SX.sym("z", n), SX.sym("q")
    at(i) = 1 <= i <= n ? z[i] : SX(0.0)
    bratu = [at(i - 1) - 2 * z[i] + at(i + 1) + q * exp(z[i]) / (n + 1)^2 for i in 1:n]
    # Row i holds equation i + 2, so the diagonal of the Jacobian is zero and the factorization must exchange rows.
    residual = CasADiCodegen.Function("bratu", [z, q], [vcat(bratu[[3:n; 1; 2]]...)])
    newton = casadi.rootfinder("bratu_newton", "newton", residual)
    x, λ = MX.sym("x", n), MX.sym("λ")
    f = CasADiCodegen.Function("f", [x, λ], [newton(x, λ), casadi.jacobian(newton(x, λ), λ)])
    values = [zeros(n), [2.0]]
    g = native(f)
    @test all_agree(evaluated(g, f, values), mx_casadi(f, values); rtol = 1e-10)
    # Dual numbers go through the sparse factorization.
    slope = ForwardDiff.derivative(t -> g([zeros(typeof(t), n), zeros(typeof(t), n)], (zeros(n), [t]))[1][n ÷ 2], 2.0)
    @test slope ≈ mx_casadi(f, values)[2][n÷2] rtol = 1e-8
end

# An integrator of CasADi with a fixed step is its loop of steps, written out.
@testset "integrators of CasADi with a fixed step" begin
    x, p, u, t = MX.sym("x", 2), MX.sym("p"), MX.sym("u", 1, 3), MX.sym("t")
    control = MX.sym("c")
    dae = Dict("x" => x, "p" => p, "u" => control, "t" => t, "ode" => vcat(x[2], -p * casadi.sin(x[1]) + control * t), "quad" => casadi.dot(x, x))
    values = [[0.4, -0.3], [1.7], [0.2, -0.1, 0.5]]
    @testset "$plugin" for plugin in ("rk", "collocation")
        # Seven elements from the start time 0.25 give one, two and four steps, so both branches of the loop run.
        rule = casadi.integrator("rule", plugin, dae, 0.25, [0.5, 1.0, 2.0], Dict("number_of_finite_elements" => 7))
        run(x0, parameter, controls) = rule(x0, MX(0, 1), parameter, controls, MX(), MX(), MX())
        final, quadrature = run(x, p, u)[1], run(x, p, u)[3]
        f = CasADiCodegen.Function("f", [x, p, u], [final, quadrature, casadi.jacobian(final, x), casadi.jacobian(quadrature, p), casadi.jacobian(final[:, 3], u)])
        g = native(f)
        @test all_agree(evaluated(g, f, values), mx_casadi(f, values); rtol = 1e-10)
        # Dual numbers go through the loop of steps, which both methods share, so one method shows it.
        # A function of the quadrature alone keeps short the code that compiles again for dual numbers.
        if plugin == "rk"
            area = CasADiCodegen.Function("area", [x, p, u], [quadrature])
            h = native(area)
            slope = ForwardDiff.derivative(s -> h([zeros(typeof(s), n) for n in nnz_out(area)], (values[1], [s], values[3]))[1][3], values[2][1])
            @test slope ≈ mx_casadi(f, values)[4][3] rtol = 1e-8
        end
        # The adjoint sensitivities are the reverse derivative of the same loop, so one method shows them too.
        if plugin == "collocation"
            cost = CasADiCodegen.Function("cost", [x, p, u], [casadi.gradient(casadi.sumsqr(final) + quadrature[3], vcat(x, p, casadi.vec(u)))])
            @test all_agree(evaluated(native(cost), cost, values), mx_casadi(cost, values); rtol = 1e-9)
        end
    end
    # Collocation has unknowns for the algebraic states at each point; z = p x1 makes x1' = -z a decay.
    @testset "algebraic states" begin
        z = MX.sym("z")
        rule = casadi.integrator("rule", "collocation", Dict("x" => x, "z" => z, "p" => p, "ode" => vcat(-z, x[1]), "alg" => z - p * x[1]), 0.0, [0.5, 1.0],
                            Dict("number_of_finite_elements" => 2))
        reached = rule(x, MX(0.3), p, MX(0, 1), MX(), MX(), MX())
        f = CasADiCodegen.Function("f", [x, p], [reached[1], reached[2], casadi.jacobian(reached[2], p)])
        @test all_agree(evaluated(native(f), f, values[1:2]), mx_casadi(f, values[1:2]); rtol = 1e-10)
    end
    # The loop is checked against CasADi at a few points; a rootfinder of CasADi that fails
    # there must not stop the build. One Newton step from the first guess solves the
    # collocation equations of x' = -x^3 only at x0 = 0.
    @testset "a rootfinder of CasADi that fails where the loop is checked" begin
        z = MX.sym("z")
        once = Dict("number_of_finite_elements" => 2, "rootfinder" => "newton",
                    "rootfinder_options" => Dict("max_iter" => 1, "error_on_fail" => true))
        rule = casadi.integrator("rule", "collocation", Dict("x" => z, "ode" => -z^3), 0.0, 1.0, once)
        z0 = MX.sym("z0")
        f = CasADiCodegen.Function("f", [z0], [rule(z0, MX(0, 1), MX(0, 1), MX(0, 1), MX(), MX(), MX())[1]])
        @test_throws casadi.SwigError mx_casadi(f, [[0.37]])
        @test evaluated(native(f), f, [[0.0]]) == mx_casadi(f, [[0.0]])
    end
    # Most models have no quadrature; the state of the loop of steps then ends with an empty part.
    @testset "no quadrature, $plugin" for plugin in ("rk", "collocation")
        rule = casadi.integrator("rule", plugin, Dict("x" => x, "p" => p, "ode" => vcat(x[2], -p * casadi.sin(x[1]))), 0.0, [0.5, 1.0],
                                 Dict("number_of_finite_elements" => 3))
        final = rule(x, MX(0, 1), p, MX(0, 1), MX(), MX(), MX())[1]
        f = CasADiCodegen.Function("f", [x, p], [final, casadi.jacobian(final, x)])
        @test all_agree(evaluated(native(f), f, values[1:2]), mx_casadi(f, values[1:2]); rtol = 1e-10)
    end
    @testset "two adjoint directions at once" begin
        # CasADi asks for them for a Jacobian with two rows and many columns.
        wide = MX.sym("wide", 6)
        many = casadi.integrator("many", "collocation", Dict("x" => x, "p" => wide, "ode" => -casadi.sum1(wide) * x .^ 2 + wide[1:2], "quad" => x[1] * wide[3]), 0.0, [0.5, 1.0],
                            Dict("number_of_finite_elements" => 4))
        reached = many(x, MX(0, 1), wide, MX(0, 1), MX(), MX(), MX())
        rows = CasADiCodegen.Function("rows", [x, wide], [casadi.jacobian(reached[1][:, 2], wide), casadi.jacobian(vcat(reached[3][2], reached[1][1, 1]), wide)])
        point = [values[1], [0.3, -0.2, 0.5, 0.1, 0.4, 0.2]]
        @test all_agree(evaluated(native(rows), rows, point), mx_casadi(rows, point); rtol = 1e-9)
    end
    # The derivatives of the second order go through the same loop for both methods; rk keeps the code small.
    @testset "derivatives of the second order" begin
        w = MX.sym("w", 2)
        rule = casadi.integrator("rule", "rk", Dict("x" => x, "p" => w, "u" => control, "ode" => -w[1] * x .^ 2 * w[2] + control, "quad" => x[1] * w[1]), 0.0, [0.5, 1.0],
                            Dict("number_of_finite_elements" => 2))
        result = rule(x, MX(0, 1), w, u[1:2], MX(), MX(), MX())
        cost = casadi.sumsqr(result[1]) + result[3][2]
        f = CasADiCodegen.Function("f", [x, w, u], [CasADiCodegen.hessian(cost, w)[1], casadi.jacobian(casadi.jacobian(result[1][:, 2], w), x), casadi.jacobian(casadi.gradient(cost, x), u)])
        points = [values[1], [1.7, 0.6], values[3]]
        @test all_agree(evaluated(native(f), f, points), mx_casadi(f, points); rtol = 1e-8)
    end
end

# A matrix that CasADi makes positive definite: by a shift of its diagonal, or
# by a change of the eigenvalues of each block of it.
@testset "matrix made positive definite" begin
    blocks = casadi.Sparsity(5, 5, [0, 2, 4, 5, 7, 9], [0, 1, 0, 1, 2, 3, 4, 3, 4])
    dense(n, shift) = [sin(1.3 * (i + j)) + 0.4 * cos(i * j) + (i == j) * shift for i in 1:n, j in 1:n][:]
    # The values: with eigenvalues of both signs, positive definite, with equal eigenvalues, and all zero.
    cases = ["dense" => (casadi.Sparsity.dense(4, 4), [dense(4, 0.0), dense(4, 6.0), [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, -2, 0, 0, 0, 0, -2], zeros(16)]),
             "blocks" => (blocks, [[1.0, 3, 3, -2, -0.5, 4, 1, 1, 0.2], [2.0, 0, 0, 2, 3, 1, 0, 0, 1]]),
             "lower triangle" => (casadi.Sparsity.lower(3), [[1.0, 2, -3, -4, 0.5, 0.1], [5.0, 1, 0, 4, 1, 3]]),
             "upper triangle" => (casadi.Sparsity.upper(3), [[1.0, 2, -3, -4, 0.5, 0.1]]),
             "lower triangle of blocks" => (casadi.tril(blocks), [[1.0, 3, -2, -0.5, 4, 1, 0.2]]),
             "one number" => (casadi.Sparsity.dense(1, 1), [[-3.0], [2.0]])]
    @testset "$label, $strategy" for (label, (pattern, values)) in cases, strategy in ("regularize", "eigen-clip", "eigen-reflect")
        strategy == "regularize" && occursin("triangle", label) && continue       # CasADi refuses it
        strategy == "eigen-reflect" && label != "dense" && continue                # it differs from eigen-clip by the sign of an eigenvalue only
        H = MX.sym("H", pattern)
        f = CasADiCodegen.Function("convex", [H], [casadi.convexify(2 * H, Dict("strategy" => strategy, "margin" => 1e-3)), casadi.convexify(H, Dict("strategy" => strategy))])
        @test :OP_CONVEXIFY in node_ops(f)
        g = native(f)
        @test all(all_agree(evaluated(g, f, [v]), mx_casadi(f, [v]); rtol = 1e-11) for v in values)
        label == "dense" && @test all_agree(written(f, values[1:1]), mx_casadi(f, values[1:1]); rtol = 1e-11)
    end
    @testset "dual numbers" begin
        H = MX.sym("H", 3, 3)
        # The eigenvalue algorithm loses derivatives at elements near zero, so it refuses dual numbers.
        for strategy in ("eigen-clip", "eigen-reflect")
            refused = native(CasADiCodegen.Function("convex", [H], [casadi.convexify(H, Dict("strategy" => strategy))]))
            dual = ForwardDiff.Dual.([2.0, 0, 0, 0, 3, 0, 0, 0, 5], 1.0)
            @test_throws "has no derivative" refused([zero(dual)], (dual,))
        end
        f = CasADiCodegen.Function("convex", [H], [casadi.convexify(H, Dict("strategy" => "regularize"))])
        g, value, direction = native(f), [2.0, 1, 0.3, 1, -3, 0.5, 0.3, 0.5, 1], [0.1, 0.2, 0, 0.2, -0.3, 0.1, 0, 0.1, 0.4]
        run(s) = g([zeros(typeof(s), 9)], (value .+ s .* direction,))[1]
        h = 1e-6
        @test ForwardDiff.derivative(run, 0.0) ≈ (run(h) - run(-h)) / 2h rtol = 1e-6
    end
    @testset "no convergence is an error" begin
        # The front end gives the whole number of an option as 1, so the method has one iteration only.
        H = MX.sym("H", 4, 4)
        f = CasADiCodegen.Function("convex", [H], [casadi.convexify(H, Dict("strategy" => "eigen-clip", "max_iter_eig" => 1))])
        @test_throws Exception f(casadi.DM(reshape(dense(4, 0.0), 4, 4)))
        @test_throws "the eigenvalues of a block did not converge in 1 iterations" evaluated(native(f), f, [dense(4, 0.0)])
    end
end
