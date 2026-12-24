# In-place and out-of-place functions on arrays in matrix shape.
using StaticArrays
import LinearAlgebra
using RuntimeGeneratedFunctions: RuntimeGeneratedFunction
import ForwardDiff
using SparseArrays

"Matrix shape of one CasADi result, with zero at each structural zero."
function dense_values(sp, nz)
    nrow, ncol, colptr, rowval = CasADiCodegen.Codegen.sparsity_tuple(sp)
    M = zeros(nrow, ncol)
    for c in 1:ncol, k in colptr[c]:colptr[c+1]-1
        M[rowval[k], c] = nz[k]
    end
    ncol == 1 ? vec(M) : M
end

"Matrix shape of one input, with a marker at each structural zero, which the code must ignore."
function dense_input(sp, nz)
    nrow, ncol, colptr, rowval = CasADiCodegen.Codegen.sparsity_tuple(sp)
    M = fill(NaN, nrow, ncol)
    for c in 1:ncol, k in colptr[c]:colptr[c+1]-1
        M[rowval[k], c] = nz[k]
    end
    ncol == 1 ? vec(M) : M
end

forms_expected(f, nz) = [dense_values(casadi.sparsity_out(f, j - 1), r) for (j, r) in enumerate(mx_casadi(f, nz))]
forms_inputs(f, nz) = Tuple(dense_input(casadi.sparsity_in(f, i - 1), v) for (i, v) in enumerate(nz))
static(a::AbstractVector) = SVector{length(a)}(a)
static(a::AbstractMatrix) = SMatrix{size(a)...}(a)
mutable_static(a::AbstractVector) = MVector{length(a),Float64}(undef)
mutable_static(a::AbstractMatrix) = MMatrix{size(a)...,Float64}(undef)
as_tuple(r) = r isa Tuple ? r : (r,)

"The dense results of the four forms, each as a vector of arrays."
function forms_results(f, nz; kwargs...)
    expected, x = forms_expected(f, nz), forms_inputs(f, nz)
    g, g! = build_function(f; expression = Val{false}, kwargs...)
    s, _ = build_function(f; expression = Val{false}, force_SA = true, kwargs...)
    [
        "out of place, arrays" => collect(as_tuple(g(x...))),
        "in place, arrays" => collect(g!(Tuple(fill(NaN, size(e)) for e in expected), x)),
        "in place, mutable static arrays" => collect(g!(Tuple(mutable_static(e) for e in expected), map(static, x))),
        "out of place, static arrays" => collect(as_tuple(g(map(static, x)...))),
        "out of place, static arrays forced" => collect(as_tuple(s(x...))),
    ]
end

forms_agree(f, nz; kwargs...) = all(forms_results(f, nz; kwargs...)) do (label, actual)
    expected = forms_expected(f, nz)
    length(actual) == length(expected) &&
        all(size(a) == size(e) && all(close_enough.(a, e)) for (a, e) in zip(actual, expected))
end

# Scalar code in one piece, split scalar code, and matrix code; the other products of type and option give one of these.
const FORM_CASES = ((SX, (;)), (SX, (; chunk_size = 3)), (MX, (; expand = false)))

# Sparse input, dense input, and dense, sparse and matrix outputs.
function forms_function(T)
    L, v = T.sym("L", casadi.Sparsity.lower(3)), T.sym("v", 2)
    y = vcat(L[1, 1] * v[1] + L[3, 2], sin(v[2]))
    CasADiCodegen.Function("f", [L, v], [y, 2 * L + L * v[1], casadi.transpose(L), casadi.mtimes(v, casadi.transpose(v))])
end

@testset "output forms: values of CasADi" begin
    for (T, kwargs) in FORM_CASES
        f = forms_function(T)
        @test forms_agree(f, mx_inputs(f); kwargs...)
    end
end

@testset "output forms: types and shapes" begin
    f = forms_function(SX)
    nz = mx_inputs(f)
    x = forms_inputs(f, nz)
    g, g! = build_function(f; expression = Val{false})
    r = g(x...)
    @test r isa Tuple{Vector{Float64},Matrix{Float64},Matrix{Float64},Matrix{Float64}}
    @test r[2][1, 2] === 0.0 && r[3][2, 1] === 0.0
    r = g(map(static, x)...)
    @test r isa Tuple{SVector{2,Float64},SMatrix{3,3,Float64,9},SMatrix{3,3,Float64,9},SMatrix{2,2,Float64,4}}
    out = Tuple(fill(NaN, size(e)) for e in forms_expected(f, nz))
    @test g!(out, x) === out
    s, _ = build_function(f; expression = Val{false}, force_SA = true)
    @test s(x...) isa Tuple{SVector{2,Float64},SMatrix{3,3,Float64,9},SMatrix{3,3,Float64,9},SMatrix{2,2,Float64,4}}

    # One output: the array itself. A number serves as an input with one element.
    a = SX.sym("a")
    one_output = CasADiCodegen.Function("h", [a], [vcat(a^2, 3 * a)])
    h, _ = build_function(one_output; expression = Val{false}, force_SA = true)
    @test h(2.0) === SVector(4.0, 6.0)
    h, h! = build_function(one_output; expression = Val{false})
    @test h(SVector(2.0)) === SVector(4.0, 6.0)
    @test h(2.0) == [4.0, 6.0]
    @test h!((zeros(2),), ([2.0],))[1] == [4.0, 6.0]

    # An output without structural nonzeros is a zero array, in each form.
    empty_output = CasADiCodegen.Function("e", [a], [vcat(a, a), SX(2, 3)])
    for kwargs in ((;), (; chunk_size = 1)), (label, r) in forms_results(empty_output, [[1.5]]; kwargs...)
        @test r[1] == [1.5, 1.5] && r[2] == zeros(2, 3)
    end

    # A function without inputs has no argument to choose static arrays by.
    constant = CasADiCodegen.Function("k", SX[], [SX([1.0, 2.0])])
    k, _ = build_function(constant; expression = Val{false})
    @test k() == [1.0, 2.0]
    k, _ = build_function(constant; expression = Val{false}, force_SA = true)
    @test k() === SVector(1.0, 2.0)

    # With `nonzeros`: the single function on vectors of nonzeros.
    nz_function = build_function(f; expression = Val{false}, nonzeros = true)
    @test isequal(nz_function([zeros(n) for n in nnz_out(f)], Tuple(nz)), mx_casadi(f, nz))
end

@testset "output forms: no allocation with static arrays" begin
    f = forms_function(SX)
    x = map(static, forms_inputs(f, mx_inputs(f)))
    run(s, x) = s(x...)
    for kwargs in ((;), (; force_SA = true))         # split code: see "static arrays from split scalar code"
        s, _ = build_function(f; expression = Val{false}, kwargs...)
        run(s, x)
        @test (@allocated run(s, x)) == 0
    end
end

@testset "output forms: number types" begin
    a = SX.sym("a", 2)
    f = CasADiCodegen.Function("h", [a], [vcat(a[1] * a[2], sin(a[1]), 2)])
    g, _ = build_function(f; expression = Val{false})
    expected = [-1.7 0.3; cos(0.3) 0.0; 0.0 0.0]
    @test ForwardDiff.jacobian(v -> g(SVector{2}(v)), [0.3, -1.7]) == expected
    @test ForwardDiff.jacobian(g, [0.3, -1.7]) == expected
end

@testset "output forms: expression and source" begin
    f = forms_function(SX)
    nz = mx_inputs(f)
    expected, x = forms_expected(f, nz), forms_inputs(f, nz)
    for (force_SA, convert_input, is_static) in ((false, identity, false), (false, static, true), (true, identity, true))
        mod = Module()
        Core.eval(mod, build_function(f; force_SA))
        src = Module()
        Base.include_string(src, sprint(io -> generate_julia(f, io; module_name = :Gen, force_SA)))
        for m in (mod, Base.invokelatest(getglobal, src, :Gen))
            r = Base.invokelatest((a...) -> m.f(a...), map(convert_input, x)...)
            @test r[1] isa (is_static ? SVector{2,Float64} : Vector{Float64})
            @test all(all(close_enough.(a, e)) for (a, e) in zip(r, expected))
            out = Tuple(fill(NaN, size(e)) for e in expected)
            Base.invokelatest((o, a) -> m.f!(o, a), out, x)
            @test all(all(close_enough.(a, e)) for (a, e) in zip(out, expected))
        end
    end
    source = sprint(io -> generate_julia(f, io; module_name = :Gen))
    @test occursin("import StaticArraysCore", source)
    @test all(occursin(source), ("function f_nonzeros!(res, arg)", "function f!(res, arg)", "function f(arg1, arg2)",
                                 "function f(arg1::StaticArraysCore.StaticArray, arg2)"))
end

@testset "output forms: the methods of a source file" begin
    x = SX.sym("x", 3)
    dense = CasADiCodegen.Function("d", [x], [vcat(x[1] * x[2], sin(x[3]))])
    sparse = CasADiCodegen.Function("d", [x], [casadi.jacobian(vcat(x[1] * x[2], sin(x[3])), x)])
    u = [0.4, -1.2, 0.7]
    written(f; options...) = sprint(io -> generate_julia(f, io; module_name = :Gen, options...))
    load(text) = (m = Module(); Base.include_string(m, text); Base.invokelatest(getglobal, m, :Gen))
    run(m, name, arguments...) = Base.invokelatest(Base.invokelatest(getglobal, m, name), arguments...)
    held(text) = map(occursin(text), ("function d_nonzeros!(", "function d!(", "function d(arg1)", "function d(arg1::"))
    for f in (dense, sparse), options in ((;), (; split_above = 0), (; expand = false))
        expected, full = build_function(f; expression = Val{false})[1](u), written(f; options...)
        @test held(full) == (true, true, true, true) && written(f; methods = (:nonzeros, :inplace, :outofplace, :static), options...) == full
        # A structural zero makes the in-place function call the function on nonzeros.
        core = f === sparse
        for (methods, holds) in ((:static,) => (false, false, false, true), (:inplace,) => (core, true, false, false),
                                 (:outofplace,) => (core, true, true, false), (:nonzeros,) => (true, false, false, false))
            text = written(f; methods, options...)
            @test held(text) == holds
            m = load(text)
            holds[4] && @test run(m, :d, SVector{3}(u)) ≈ expected && !occursin("SparseArrays", text)
            holds[4] && @test_throws MethodError run(m, :d, u)
            holds[3] && @test run(m, :d, u) ≈ expected
            holds[2] && @test run(m, :d!, (zero(expected),), (u,))[1] ≈ expected
            holds[1] && @test run(m, :d_nonzeros!, (zeros(casadi.nnz_out(f)),), (u,)) isa Tuple
        end
    end
    forced = load(written(dense; methods = (:static,), force_SA = true))
    @test run(forced, :d, u) isa SVector{2,Float64}
    big = SX.sym("b", 1025)
    @test_throws "one or more of" written(dense; methods = ())
    @test_throws "one or more of" written(dense; methods = (:dynamic,))
    @test_throws "no method for ordinary arrays" written(dense; methods = (:outofplace,), force_SA = true)
    @test_throws "at most 1024" written(CasADiCodegen.Function("d", [big], [2 * big]); methods = (:static,))
end

@testset "output forms: wrong use" begin
    f = forms_function(SX)
    @test_throws ArgumentError build_function(f; name = :f)
    @test_throws ArgumentError generate_julia(f, IOBuffer(); name = :f)
    @test build_function(f; name = :f, nonzeros = true) isa Expr
    g, g! = build_function(f; expression = Val{false})
    @test_throws ArgumentError g!((zeros(2), zeros(2, 2), zeros(3, 3), zeros(2, 2)), forms_inputs(f, mx_inputs(f)))
end

# CasADi has no vector type: an output of one column is a vector by default, and a
# matrix of one column with `vector_columns = false`, in each form.
@testset "output forms: vector_columns = false keeps the matrix shape" begin
    a = SX.sym("a", 2)
    f = CasADiCodegen.Function("c", [a], [vcat(a[1]^2, 3 * a[2]), a[1] * a[2]])
    expected = ([4.0; 9.0;;], fill(6.0, 1, 1))
    g, g! = build_function(f; expression = Val{false}, vector_columns = false)
    @test g([2.0, 3.0]) isa Tuple{Matrix{Float64},Matrix{Float64}} && g([2.0, 3.0]) == expected
    @test g(SVector(2.0, 3.0)) === (SMatrix{2,1}(4.0, 9.0), SMatrix{1,1}(6.0))
    s, _ = build_function(f; expression = Val{false}, vector_columns = false, force_SA = true)
    @test s([2.0, 3.0]) === (SMatrix{2,1}(4.0, 9.0), SMatrix{1,1}(6.0))
    @test g!((zeros(2, 1), zeros(1, 1)), ([2.0, 3.0],)) == expected
    @test build_function(f; expression = Val{false}, nonzeros = true, vector_columns = false)(
        [zeros(2), zeros(1)], ([2.0, 3.0],)) == [[4.0, 9.0], [6.0]]

    mod = Module()
    Core.eval(mod, build_function(f; vector_columns = false))
    src = Module()
    Base.include_string(src, sprint(io -> generate_julia(f, io; module_name = :Gen, vector_columns = false)))
    for m in (mod, Base.invokelatest(getglobal, src, :Gen))
        @test Base.invokelatest(m.c, [2.0, 3.0]) == expected
        @test Base.invokelatest(m.c, [2.0, 3.0])[1] isa Matrix{Float64}
    end

    # The cache keeps the two shapes apart.
    directory = mktempdir()
    cached, _ = build_function(f; expression = Val{false}, cache = directory, vector_columns = false)
    @test Base.invokelatest(cached, [2.0, 3.0])[1] isa Matrix{Float64}
    cached, _ = build_function(f; expression = Val{false}, cache = directory)
    @test Base.invokelatest(cached, [2.0, 3.0])[1] isa Vector{Float64}
end

@testset "linearization with one state and one input returns matrices" begin
    x, u, p = SX.sym("x"), SX.sym("u"), SX.sym("p")
    f = CasadiFunction("f", [x, u, p], [-p * x + 2 * u])
    h = CasadiFunction("h", [x, u, p], [3 * x])
    expected = ([-4.0;;], [2.0;;], [3.0;;], [0.0;;])
    lin, lin! = CasADiCodegen.linearization(f, h)
    @test lin([1.0], [0.0], [4.0]) isa NTuple{4,Matrix{Float64}} && lin([1.0], [0.0], [4.0]) == expected
    @test lin(SVector(1.0), SVector(0.0), SVector(4.0)) === map(SMatrix{1,1}, expected)
    @test lin!(map(zero, expected), ([1.0], [0.0], [4.0])) == expected
    @test_throws ArgumentError CasADiCodegen.linearization(f, h; vector_columns = true)

    mod = Module()
    Core.eval(mod, CasADiCodegen.linearization(f, h; expression = Val{true}))
    @test Base.invokelatest(mod.linearization, [1.0], [0.0], [4.0]) isa NTuple{4,Matrix{Float64}}
    src = Module()
    lin_casadi = CasADiCodegen.linearization_function(f, h)
    Base.include_string(src, sprint(io -> generate_julia(lin_casadi, io; module_name = :Lin, vector_columns = false)))
    @test Base.invokelatest(Base.invokelatest(getglobal, src, :Lin).linearization, [1.0], [0.0], [4.0]) == expected
end

# Outputs with more elements than STATIC_LIMIT (1024) have no method with static arrays.
# The static method of a 2000 by 2000 diagonal Jacobian was one literal of 4 million
# values, which Julia refused to parse ("expression too large"). A static argument then
# gets ordinary arrays and one warning per function, and not a silent change of type.
@testset "output forms: limit of static arrays" begin
    diagonal(n) = (x = SX.sym("x", n); CasADiCodegen.Function("diagonal", [x], [casadi.jacobian(x .^ 2, x)]))
    g = build_function(diagonal(32); expression = Val{false})[1]     # 1024 elements
    @test (@test_logs g(SVector{32}(1.0:32.0))) isa SMatrix{32,32,Float64}

    large = diagonal(33)                                             # 1089 elements
    s = SVector{33}(1.0:33.0)
    g = build_function(large; expression = Val{false})[1]
    J = @test_logs (:warn, r"1089") (g(s); g(s))
    @test J isa Matrix{Float64} && J[end, end] == 66.0 && J[1, 2] == 0.0
    @test (@test_logs g(collect(s))) == J

    src = Module()
    Base.include_string(src, sprint(io -> generate_julia(large, io; module_name = :Large)))
    J = @test_logs (:warn, r"1089") Base.invokelatest(() -> (getglobal(src, :Large).diagonal(s); getglobal(src, :Large).diagonal(s)))
    @test J isa Matrix{Float64} && J[end, end] == 66.0
    @test_throws ArgumentError build_function(large; force_SA = true)
end

# A random pattern for a 3-by-3 input, from a mask of 9 entries with at least one nonzero.
function masked_function(T, mask)
    rows = [mod(k - 1, 3) for k in 1:9 if mask[k]]
    cols = [div(k - 1, 3) for k in 1:9 if mask[k]]
    X, v = T.sym("X", casadi.Sparsity.triplet(3, 3, rows, cols)), T.sym("v", 3)
    # The second output is full, because X + 1 is not zero at a structural zero. Each operation is
    # rounded correctly, so that a sum that cancels cannot enlarge a difference between two libraries.
    CasADiCodegen.Function("f", [X, v], [casadi.mtimes(X, v), X * 3 + (X + 1) * v[2], casadi.transpose(X)])
end

"The arrays of `expected` with a sparse matrix at each sparse pattern, and the same for the inputs."
sparse_outputs(f, expected) = Tuple(is_sparse_pattern(casadi.sparsity_out(f, j - 1)) ? SparseMatrixCSC(casadi.sparsity_out(f, j - 1)) : fill(NaN, size(e))
                                    for (j, e) in enumerate(expected))
sparse_inputs(f, nz) = Tuple(is_sparse_pattern(casadi.sparsity_in(f, i - 1)) ?
                             (S = SparseMatrixCSC(casadi.sparsity_in(f, i - 1)); nonzeros(S) .= v; S) : dense_values(casadi.sparsity_in(f, i - 1), v)
                             for (i, v) in enumerate(nz))
is_sparse_pattern(sp) = 0 < casadi.nnz(sp) < casadi.size1(sp) * casadi.size2(sp)

function sparse_agrees(f, nz; kwargs...)
    expected = forms_expected(f, nz)
    _, g! = build_function(f; expression = Val{false}, kwargs...)
    out = sparse_outputs(f, expected)
    patterns = [o isa SparseMatrixCSC ? (copy(o.colptr), copy(rowvals(o))) : nothing for o in out]
    g!(out, sparse_inputs(f, nz)) === out &&
        all(length(a) == length(e) && all(close_enough.(vec(Array(a)), vec(e))) for (a, e) in zip(out, expected)) &&
        all(p === nothing || (o.colptr, rowvals(o)) == p for (o, p) in zip(out, patterns))
end

@testset "sparse matrices in place" begin
    for (T, kwargs) in FORM_CASES
        f = forms_function(T)
        @test sparse_agrees(f, mx_inputs(f); kwargs...)
    end
    f = forms_function(SX)
    nz = mx_inputs(f)
    S = SparseMatrixCSC(casadi.sparsity_out(f, 1))
    @test S isa SparseMatrixCSC{Float64,Int} && size(S) == (3, 3) && nnz(S) == 6 && iszero(S)

    # No allocation: the function works on the stored values.
    _, g! = build_function(f; expression = Val{false})
    out, x = sparse_outputs(f, forms_expected(f, nz)), sparse_inputs(f, nz)
    g!(out, x)
    @test (@allocated g!(out, x)) == 0

    # A sparse matrix with another pattern is rejected, as input and as output.
    wrong = sparse([1, 2, 3, 3, 3, 1], [1, 2, 3, 1, 2, 3], ones(6))
    @test_throws "pattern of a sparse matrix" g!((out[1], wrong, out[3], out[4]), x)
    @test_throws "pattern of a sparse matrix" g!(out, (wrong, x[2]))
    @test_throws ArgumentError g!(out, (sparse(ones(3, 3)), x[2]))
    # A matrix that gains a stored value after a call with it is rejected at the next call.
    grown = out[2]
    grown[findfirst(c -> !(c[1] in rowvals(grown)[nzrange(grown, c[2])]), CartesianIndices(grown))] = 1.0
    @test_throws "pattern of a sparse matrix" g!((out[1], grown, out[3], out[4]), x)

    # A written module holds the method and imports SparseArrays only when a pattern is sparse.
    source = sprint(io -> generate_julia(f, io; module_name = :Gen))
    @test occursin("import SparseArrays", source)
    src = Module()
    Base.include_string(src, source)
    out = sparse_outputs(f, forms_expected(f, nz))
    Base.invokelatest((o, a) -> src.Gen.f!(o, a), out, x)
    @test all(all(close_enough.(Array(a), e)) for (a, e) in zip(out, forms_expected(f, nz)))
    a = SX.sym("a", 2)
    dense = sprint(io -> generate_julia(CasADiCodegen.Function("d", [a], [a * 2, casadi.mtimes(sin.(a), casadi.transpose(a))]), io))
    @test !occursin("SparseArrays", dense) && !occursin("stored", dense)
end

@testset "the pattern of a sparse matrix is compared at the first call only" begin
    # Regression: the pattern of a SparseMatrixCSC was compared with that of the function at every call,
    # which cost five times the evaluation of this bidiagonal Jacobian.
    n = 5
    x = SX.sym("x", n)
    f = CasADiCodegen.Function("j", [x], [CasADiCodegen.jacobian(vcat([x[k]^2 + (k > 1 ? x[k-1] : 0.0) for k in 1:n]...), x)])
    _, g! = build_function(f; expression = Val{false})
    h! = build_function(f; expression = Val{false}, nonzeros = true)
    J, v = SparseMatrixCSC(casadi.sparsity_out(f, 0)), rand(n)
    g!((J,), (v,))
    @test nonzeros(J) == h!((zeros(nnz(J)),), (v,))[1]
    # A comparison refuses these row indices, so a call that accepts them made none.
    reverse!(rowvals(J), 1, 2)
    @test_throws "pattern of a sparse matrix" g!((SparseMatrixCSC(n, n, copy(J.colptr), copy(rowvals(J)), zeros(nnz(J))),), (v,))
    @test nonzeros(g!((J,), (2v,))[1]) == h!((zeros(nnz(J)),), (2v,))[1]
end

@testset "property: each form equals CasADi on random patterns" begin
    @check rng = fixed_rng() max_examples = 20 function forms_equal_casadi(
            mask = Data.Vectors(Data.Booleans(); min_size = 9, max_size = 9),
            values = Data.Vectors(test_float; min_size = 12, max_size = 12),
            matrix = Data.Booleans(), chunk_size = Data.SampledFrom([2, 1000]))
        assume!(any(mask))
        f = masked_function(matrix ? MX : SX, mask)
        nz = [values[1:count(mask)] .+ 0.0, values[10:12] .+ 0.0]
        forms_agree(f, nz; chunk_size, expand = !matrix) && sparse_agrees(f, nz; chunk_size, expand = !matrix)
    end
end

@testset "scalar code in place writes the arrays directly" begin
    f = forms_function(SX)                      # sparse patterns in an input and in two outputs
    nz = mx_inputs(f)
    expected, x = forms_expected(f, nz), forms_inputs(f, nz)
    _, g! = build_function(f; expression = Val{false})
    out = Tuple(fill(NaN, size(e)) for e in expected)
    g!(out, x)
    @test (@allocated g!(out, x)) == 0          # no view of the nonzeros
end

@testset "static arrays from split scalar code" begin
    f = forms_function(SX)
    nz = mx_inputs(f)
    expected = forms_expected(f, nz)
    x = map(static, forms_inputs(f, nz))
    run(s, x) = s(x...)
    split_code = string(build_function(f; chunk_size = 3))
    @test occursin("workspace", split_code) && !occursin("workspace", string(build_function(f)))
    @test count("function f_nonzeros!_chunk1(w)", split_code) == 1 && !occursin("f!_chunk", split_code)   # one set of sub-functions
    # No form of the split code allocates memory: the work vector belongs to the task.
    nonzero_form = build_function(f; expression = Val{false}, chunk_size = 3, nonzeros = true)
    _, inplace = build_function(f; expression = Val{false}, chunk_size = 3)
    res_nz, res = Tuple(zeros(casadi.nnz(sp)) for sp in casadi.sparsity_out.(Ref(f), 0:3)), Tuple(zeros(size(e)) for e in expected)
    arg_nz, arg = Tuple(nz), Tuple(forms_inputs(f, nz))
    nonzero_form(res_nz, arg_nz); inplace(res, arg)
    @test (@allocated nonzero_form(res_nz, arg_nz)) == 0
    @test (@allocated inplace(res, arg)) == 0
    @test all(all(close_enough.(a, e)) for (a, e) in zip(res, expected))
    for kwargs in ((; chunk_size = 3), (; chunk_size = 3, force_SA = true))
        s, _ = build_function(f; expression = Val{false}, kwargs...)
        r = run(s, x)
        @test r isa Tuple{SVector{2,Float64},SMatrix{3,3,Float64,9},SMatrix{3,3,Float64,9},SMatrix{2,2,Float64,4}}
        @test all(all(close_enough.(a, e)) for (a, e) in zip(r, expected))
        @test (@allocated run(s, x)) == 0       # the static arrays come from the work vector
    end

    # Other number types: dual numbers, and a type that is not stored inline.
    a = SX.sym("a", 2)
    h = CasADiCodegen.Function("h", [a], [vcat(a[1] * a[2], sin(a[1]), 2)])
    s, _ = build_function(h; expression = Val{false}, chunk_size = 2)
    @test ForwardDiff.jacobian(v -> s(SVector{2}(v)), [0.3, -1.7]) == [-1.7 0.3; cos(0.3) 0.0; 0.0 0.0]
    b, _ = build_function(h; expression = Val{false}, chunk_size = 2, nanmath = false)
    big_result = b(SVector(big"0.3", big"-1.7"))
    @test big_result isa SVector{3,BigFloat} && big_result ≈ [big"0.3" * big"-1.7", sin(big"0.3"), 2]

    # A written module holds the split form and runs on its own.
    src = Module()
    Base.include_string(src, sprint(io -> generate_julia(f, io; module_name = :Gen, chunk_size = 3)))
    r = Base.invokelatest((a...) -> src.Gen.f(a...), x...)
    @test all(all(close_enough.(a, e)) for (a, e) in zip(r, expected))
end

@testset "matrix code allocates no memory in place and with static arrays" begin
    # A matrix function that calls a scalar function, with patterns that have structural zeros.
    a = SX.sym("a", 2)
    inner = CasADiCodegen.Function("inner", [a], [vcat(a[1] * a[2], sin(a[1]))])
    L, v = MX.sym("L", casadi.Sparsity.lower(3)), MX.sym("v", 2)
    f = CasADiCodegen.Function("f", [L, v], [inner(v) + L[1, 1], 2 * L + L * v[1], casadi.mtimes(v, casadi.transpose(inner(v)))])
    nz = mx_inputs(f)
    expected = forms_expected(f, nz)
    x = forms_inputs(f, nz)
    xs = map(static, x)
    run(s, x) = s(x...)
    for kwargs in ((; expand = false), (; expand = false, chunk_size = 1))
        @test occursin("inner!(w)", string(build_function(f; kwargs...)))        # a called function takes the work vector only
        g, g! = build_function(f; expression = Val{false}, kwargs...)
        out = Tuple(fill(NaN, size(e)) for e in expected)
        g!(out, x); r = run(g, xs)
        @test all(all(close_enough.(a, e)) for (a, e) in zip(out, expected))
        @test all(all(close_enough.(a, e)) for (a, e) in zip(r, expected))
        @test (@allocated g!(out, x)) == 0
        @test (@allocated run(g, xs)) == 0
    end
end

module_optlevel(m::Module) = ccall(:jl_get_module_optlevel, Cint, (Any,), m)

@testset "optlevel sets the optimization level of the compiled functions" begin
    x = SX.sym("x", 2)
    f = CasADiCodegen.Function("f", [x], [[x[1]^2 + sin(x[2]); x[1] * x[2]]])
    expected = build_function(f; expression = Val{false})[1]([0.3, 1.7])
    for level in (0, 1, 3)
        g, _ = build_function(f; expression = Val{false}, optlevel = level)
        @test g([0.3, 1.7]) == expected
        @test module_optlevel(parentmodule(typeof(g).parameters[3])) == level
    end
    source = Module()
    Base.include_string(source, sprint(io -> generate_julia(f, io; module_name = :Gen, optlevel = 1)))
    @test module_optlevel(source.Gen) == 1
    @test_throws ArgumentError build_function(f; expression = Val{false}, optlevel = 4)
    @test_throws ArgumentError build_function(f; optlevel = 1)
end

# The code reads the arguments in place while it writes the results, and zeroes a sparse
# result first, so a result array that shares memory with an argument is refused.
@testset "a result that shares memory with an argument is refused" begin
    x = SX.sym("x", 2)
    swap = CasadiFunction("swap", [x], [vcat(x[2], x[1])])
    _, g! = build_function(swap; expression = Val{false})
    a = [2.0, 3.0]
    @test_throws ArgumentError g!((a,), (a,))
    @test a == [2.0, 3.0]
    @test_throws ArgumentError g!([view(a, 1:2)], (a,))
    @test g!((zeros(2),), (a,))[1] == [3.0, 2.0]
    X = MX.sym("X", 40)
    scale = CasADiCodegen.Function("scale", [X], [2 * X])
    h = build_function(scale; nonzeros = true, expression = Val{false}, expand = false)
    v = ones(40)
    @test_throws ArgumentError h((v,), (v,))
    @test h((zeros(40),), (v,))[1] == fill(2.0, 40)
end

@testset "wrapped arrays that share memory are refused, separate ones pass" begin
    X = SX.sym("X", 2, 2)
    _, g! = build_function(CasadiFunction("g", [X], [2 * X]); expression = Val{false})
    P = [1.0 2.0; 3.0 4.0]
    @test_throws "shares memory" g!((P,), (PermutedDimsArray(P, (2, 1)),))
    d = [1.0, 2.0]
    x = SX.sym("x", 2)
    _, h! = build_function(CasadiFunction("h", [X], [vcat(X[1, 1], X[2, 2])]); expression = Val{false})
    @test_throws "shares memory" h!((d,), (LinearAlgebra.Diagonal(d),))
    @test_throws "shares memory" h!((d,), (LinearAlgebra.SymTridiagonal(d, [1.0]),))
    @test h!((zeros(2),), (LinearAlgebra.Diagonal(d),))[1] == [1.0, 2.0]
    # Two sparse matrices of one pattern can share their index vectors.
    L = SX.sym("L", casadi.Sparsity.lower(2))
    _, l! = build_function(CasadiFunction("l", [L], [2 * L]); expression = Val{false})
    A = SparseMatrixCSC(casadi.Sparsity.lower(2))
    nonzeros(A) .= [1.0, 2.0, 3.0]
    B = SparseMatrixCSC(2, 2, A.colptr, A.rowval, zeros(3))
    @test nonzeros(l!((B,), (A,))[1]) == [2.0, 4.0, 6.0]
    @test_throws "shares memory" l!((A,), (A,))
end

@testset "results that share memory with each other are refused" begin
    x = SX.sym("x", 2)
    f = CasadiFunction("f", [x], [x, 2 * x])
    for g! in (build_function(f; expression = Val{false})[2], build_function(f; nonzeros = true, expression = Val{false}))
        a, r = [1.0, 2.0], zeros(4)
        @test_throws "shares memory" g!((view(r, 1:2), view(r, 1:2)), (a,))
        @test_throws "shares memory" g!((view(r, 1:2), view(r, 2:3)), (a,))
        # Separate parts of one array.
        g!((view(r, 1:2), reshape(view(r, 3:4), 2, 1)), (a,))
        @test r == [1.0, 2.0, 2.0, 4.0]
    end
end

# A sparse matrix among the arrays sends the call to the function on nonzeros.
@testset "a sparse matrix for a result or an argument without nonzeros" begin
    A, empty = SX.sym("A", casadi.Sparsity.diag(2)), SX.sym("E", casadi.Sparsity(2, 2))
    f = CasadiFunction("f", [A, empty], [SX(2, 2), 2 * A])
    owner = Module()
    Base.include_string(owner, sprint(io -> generate_julia(f, io; module_name = :Gen)))
    written! = Base.invokelatest(getfield, Base.invokelatest(getfield, owner, :Gen), :f!)
    full, diagonal, none = sparse([1.0 2.0; 3.0 4.0]), sparse([1.0 0.0; 0.0 2.0]), spzeros(2, 2)
    for g! in (build_function(f; expression = Val{false})[2], written!)
        call(res, arg) = Base.invokelatest(g!, res, arg)
        @test_throws "the pattern of a sparse matrix" call((copy(full), zeros(2, 2)), (diagonal, none))
        @test_throws "the pattern of a sparse matrix" call((zeros(2, 2), zeros(2, 2)), (diagonal, full))
        for zero_result in (spzeros(2, 2), ones(2, 2))
            result = call((zero_result, zeros(2, 2)), (diagonal, none))
            @test result[1] == zeros(2, 2) && result[2] == [2.0 0.0; 0.0 4.0]
        end
    end
end

@testset "integer arguments are floating-point numbers" begin
    for T in (SX, MX), options in ((;), (; chunk_size = 2), (; expand = false))
        x = T.sym("x", 2)
        f = CasadiFunction("f", [x], [vcat(x[1] * x[1], x[1]^3, x[1] - x[2], x[1]^x[2], casadi.fmod(x[1], x[2]))])
        g, g! = build_function(f; expression = Val{false}, options...)
        h! = build_function(f; expression = Val{false}, nonzeros = true, options...)
        for v in ([4_000_000_000, 3], UInt8[200, 201], Int32[100_000, 3], [4, -3], [4, 0], 1:2,
                  Real[4_000_000_000, 3.0], Any[4_000_000_000, 3], Union{Int,Float64}[4_000_000_000, 3])
            expected = g(Float64.(v))
            @test isequal(g(v), expected)
            @test isequal(g(SVector{2}(v)), SVector{5}(expected))
            @test isequal(g!((zeros(5),), (v,))[1], expected)
            @test isequal(h!((zeros(5),), (v,))[1], expected)
        end
    end
    # Dual numbers of integers, and a tuple in place of an array.
    x = SX.sym("x", 2)
    g, _ = build_function(CasadiFunction("f", [x], [x[1] * x[1] * x[2]]); expression = Val{false})
    @test only(g((4_000_000_000, 3))) == 4.8e19
    @test ForwardDiff.gradient(v -> only(g(v)), [4_000_000_000, 3]) == [2.4e10, 1.6e19]
    @test ForwardDiff.value(only(g([ForwardDiff.Dual(4_000_000_000, 1), ForwardDiff.Dual(3, 0)]))) == 4.8e19
    # An array with an abstract element type keeps the derivatives that it holds.
    @test ForwardDiff.derivative(t -> only(g(Real[4_000_000_000, t])), 1.0) == 1.6e19
    # A sparse matrix with an abstract element type keeps its stored zeros.
    X = SX.sym("X", casadi.Sparsity.lower(2))
    g, _ = build_function(CasadiFunction("f", [X], [X[1, 1] * X[1, 1] + X[2, 2]]); expression = Val{false})
    @test only(g(SparseMatrixCSC(2, 2, [1, 3, 4], [1, 2, 2], Real[4_000_000_000, 0, 3]))) == 1.6e19 + 3
    # A number in place of an array.
    x = SX.sym("x")
    g, _ = build_function(CasadiFunction("f", [x], [x * x]); expression = Val{false}, nanmath = false)
    @test g(3) == [9.0]
end

"A vector whose indices start at zero."
struct ZeroBased <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(v::ZeroBased) = size(v.data)
Base.axes(v::ZeroBased) = (Base.IdentityUnitRange(0:length(v.data)-1),)
Base.@propagate_inbounds Base.getindex(v::ZeroBased, i::Int) = v.data[i+1]
Base.@propagate_inbounds Base.setindex!(v::ZeroBased, x, i::Int) = (v.data[i+1] = x)

@testset "an array whose indices do not start at 1 is refused" begin
    x = SX.sym("x", 3)
    f = CasadiFunction("f", [x], [2 * x])
    X = MX.sym("X", 3)
    m = CasadiFunction("m", [X], [2 * X])
    functions = Any[(build_function(f; expression = Val{false}), build_function(f; nonzeros = true, expression = Val{false})),
                    (build_function(m; expression = Val{false}, expand = false), build_function(m; nonzeros = true, expression = Val{false}, expand = false))]
    source = Module(:ZeroBasedSource)
    Core.eval(source, Meta.parse(sprint(io -> generate_julia(f, io; module_name = :Generated))))
    generated = Base.invokelatest(getfield, source, :Generated)
    get(name) = Base.invokelatest(getfield, generated, name)
    push!(functions, ((get(:f), get(:f!)), get(:f_nonzeros!)))
    for ((g, g!), h) in functions, inplace in (g!, h)
        out, offset = zeros(3), ZeroBased(zeros(3))
        @test_throws "must start at 1" Base.invokelatest(g, ZeroBased(ones(3)))
        @test_throws "must start at 1" Base.invokelatest(inplace, (out,), (ZeroBased(ones(3)),))
        @test_throws "must start at 1" Base.invokelatest(inplace, (offset,), (ones(3),))
        @test iszero(out) && iszero(offset.data)
    end
end

@testset "names of modules and functions" begin
    x = SX.sym("x", 2)
    f = CasADiCodegen.Function("Model", [x], [x[1] * x[2]])
    @test occursin("module ModelModule\n", sprint(io -> generate_julia(f, io)))
    @test occursin("module Model\n", sprint(io -> generate_julia(f, io; name = :g!)))
    typed = CasADiCodegen.Function("Vector", [x], [x[1] * x[2]])
    @test_throws "`Vector` is a type of Julia" generate_julia(typed, IOBuffer(); module_name = :M)
    @test_throws "`Vector` is a type of Julia" build_function(typed)
    @test build_function(typed; expression = Val{false})[1]([2.0, 3.0]) == [6.0]
end

@testset "many inputs and many outputs" begin
    function big(n)
        x = [SX.sym("x$i") for i in 1:n]
        CasADiCodegen.Function("big", x, [x[i] * i for i in 1:n])
    end
    function loaded(f)
        code = Module()
        Base.include_string(code, sprint(io -> generate_julia(f, io; methods = (:inplace,))))
        code
    end
    # The depth of the code does not grow with the number of pairs, so the printer and the parser do not overflow.
    depth(ex) = ex isa Expr ? 1 + maximum(depth, ex.args; init = 0) : 0
    @test depth(build_function(big(90))) < 60
    @test isdefined(loaded(big(90)), :Big)
    # The compilation of the call grows faster than the number of pairs, so a smaller function runs.
    code = loaded(big(10))
    results, arguments = Tuple(zeros(1) for _ in 1:10), Tuple([1.0] for _ in 1:10)
    @test Base.invokelatest(code.Big.big!, results, arguments) == Tuple([float(i)] for i in 1:10)
    @test_throws "big" Base.invokelatest(code.Big.big!, (results[1:end-1]..., arguments[3]), arguments)
end
