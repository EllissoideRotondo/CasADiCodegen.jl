# Tools on the structure of a model: the block-triangular form of a sparsity pattern, and
# the matrices of the linearization of a state-space model.

"""
    block_triangular_form(sparsity) -> NamedTuple

Return the block-triangular form of the sparsity pattern `sparsity`, which CasADi computes
with `Sparsity::btf` (the Dulmage-Mendelsohn decomposition).

With `A` a matrix of this pattern, `A[rowperm, colperm]` is block lower triangular. Its
diagonal block `k` has the rows `rowblock[k]:rowblock[k+1]-1` and the columns
`colblock[k]:colblock[k+1]-1`. For the Jacobian of square equations by their unknowns,
the blocks are the sets of equations to solve together, in order: the equations of block
`k` need only the unknowns of the blocks up to `k`.

The result has the fields `blocks`, `rowperm`, `colperm`, `rowblock`, `colblock`,
`coarse_rowblock` and `coarse_colblock`, all with indices from 1. The coarse blocks are
those of CasADi, plus one.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> rows = [0, 1, 1, 2];

julia> cols = [0, 0, 1, 2];

julia> pattern = casadi.triplet(casadi.Sparsity, 3, 3, rows, cols);

julia> CasADiCodegen.block_triangular_form(pattern).blocks
3
```
"""
function block_triangular_form(sparsity::casadi.Sparsity)
    blocks, vectors... = casadi.btf(sparsity)
    parts = map(v -> Int.(v) .+ 1, vectors)
    rowperm, colperm, rowblock, colblock, coarse_rowblock, coarse_colblock = parts
    @ensures isperm(rowperm) && length(rowperm) == casadi.size1(sparsity) &&
             isperm(colperm) && length(colperm) == casadi.size2(sparsity) "block_triangular_form: the result of CasADi is not a permutation"
    rows, cols = casadi.get_triplet(sparsity)
    rowof, colof = invperm(rowperm), invperm(colperm)
    @ensures all(searchsortedlast(rowblock, rowof[i+1]) >= searchsortedlast(colblock, colof[j+1]) for (i, j) in zip(rows, cols)) "block_triangular_form: the permuted pattern is not block lower triangular"
    (; blocks = Int(blocks), rowperm, colperm, rowblock, colblock, coarse_rowblock, coarse_colblock)
end

"""
    linearization_function(f, h; sparse = false) -> CasADiCodegen.Function
    linearization_function(f, g, h; sparse = false) -> CasADiCodegen.Function

Return the CasADi function `(x, u, p) -> (A, B, C, D)` of the linearization of the
state-space model `x' = f(x, u, p)`, `y = h(x, u, p)`, with `A` of size `nx × nx`, `B` of
`nx × nu`, `C` of `ny × nx` and `D` of `ny × nu` for `x`, `u` and `y` of the sizes `nx`, `nu` and `ny`:

```math
A = ∂f/∂x, \\quad B = ∂f/∂u, \\quad C = ∂h/∂x, \\quad D = ∂h/∂u.
```

`f` and `h` are CasADi functions of the column vectors `x`, `u` and `p`, with one column
vector as their result; `f` has the size of `x`. A function whose options `is_diff_in` and
`is_diff_out` disable a derivative that the matrices need throws an `ArgumentError`. For a model without parameters, `p` has
no elements. The matrices are dense; with `sparse = true` they keep the sparsity patterns
of the Jacobians. [`linearization`](@ref linearization) gives the generated
code of this function.

With three functions of `(x, z, u, p)`, the model is the differential-algebraic system
`x' = f(x, z, u, p)`, `0 = g(x, z, u, p)`, `y = h(x, z, u, p)` with the algebraic
states `z`, and the result is the function `(x, z, u, p) -> (A, B, C, D)`. The result of
`g` has the size of `z`. The matrices are those of the model at a point where `g = 0` and
`∂g/∂z` is invertible, which need not be a steady state. The caller ensures both
conditions: they are not checked, and at a point where `g ≠ 0` the matrices do not describe
the model.

!!! details "How the algebraic states are eliminated"
    The implicit function theorem eliminates the algebraic states: with
    `M = (∂g/∂z) \\ [∂g/∂x ∂g/∂u]`,

    ```math
    [A \\; B] = [∂f/∂x \\; ∂f/∂u] - (∂f/∂z) M, \\quad [C \\; D] = [∂h/∂x \\; ∂h/∂u] - (∂h/∂z) M.
    ```
"""
function linearization_function(f::casadi.Function, h::casadi.Function; sparse::Bool = false)
    check_linearization_arguments((f, h), ("x", "u", "p"))
    @requires casadi.size1_out(f, 0) == casadi.size1_in(f, 0) "linearization: the result of \"$(casadi.name(f))\" must have the size of x"
    x, u, p = linearization_symbols((f, h), 3)
    dx, y = f(x, u, p), h(x, u, p)
    matrix(J) = sparse ? J : Front.densify(J)
    jacobians = [matrix(Front.jacobian(e, v)) for (e, v) in ((dx, x), (dx, u), (y, x), (y, u))]
    lin = Front.Function("linearization", [x, u, p], jacobians, ["x", "u", "p"], ["A", "B", "C", "D"])
    @ensures casadi.size_out(lin, 0) == (casadi.size1_in(f, 0), casadi.size1_in(f, 0)) "linearization: A must be square"
    lin
end

function linearization_function(f::casadi.Function, g::casadi.Function, h::casadi.Function; sparse::Bool = false)
    check_linearization_arguments((f, g, h), ("x", "z", "u", "p"))
    @requires casadi.size1_out(f, 0) == casadi.size1_in(f, 0) "linearization: the result of \"$(casadi.name(f))\" must have the size of x"
    @requires casadi.size1_out(g, 0) == casadi.size1_in(g, 1) "linearization: the result of \"$(casadi.name(g))\" must have the size of z"
    x, z, u, p = linearization_symbols((f, g, h), 4)
    dx, residual, y = f(x, z, u, p), g(x, z, u, p), h(x, z, u, p)
    J = Front.jacobian
    # The sensitivities of z: dz = -M [dx; du], from 0 = ∂g/∂z dz + ∂g/∂x dx + ∂g/∂u du.
    M = casadi.solve(Front.densify(J(residual, z)), Front.densify(horzcat([J(residual, x), J(residual, u)])))
    nx, nu = casadi.size1_in(f, 0), casadi.size1_in(f, 2)
    reduced(e) = horzcat([J(e, x), J(e, u)]) - casadi.mtimes(J(e, z), M)
    AB, CD = reduced(dx), reduced(y)
    matrix(J) = sparse ? J : Front.densify(J)
    blocks = [matrix(AB[:, 1:nx]), matrix(AB[:, nx+1:nx+nu]), matrix(CD[:, 1:nx]), matrix(CD[:, nx+1:nx+nu])]
    lin = Front.Function("linearization", [x, z, u, p], blocks, ["x", "z", "u", "p"], ["A", "B", "C", "D"])
    @ensures casadi.size_out(lin, 0) == (nx, nx) && casadi.size_out(lin, 1) == (nx, nu) "linearization: A must be square and B have one column per input"
    lin
end

"Check that the functions `fs` take the column vectors `names` and return one column vector each, with the same argument sizes and with derivatives by each argument but `p`."
function check_linearization_arguments(fs, names)
    n = length(names)
    for g in fs
        @requires casadi.n_in(g) == n && casadi.n_out(g) == 1 && all(casadi.size2_in(g, i) == 1 for i in 0:n-1) && casadi.size2_out(g, 0) == 1 "linearization: \"$(casadi.name(g))\" must take the arguments ($(join(names, ", "))) as column vectors and return one column vector"
    end
    @requires all(casadi.size1_in(g, i) == casadi.size1_in(first(fs), i) for g in fs for i in 0:n-1) "linearization: \"$(join(map(casadi.name, fs), "\", \""))\" must take arguments of the same sizes"
    for g in fs, (i, name) in enumerate(names)
        name == "p" || casadi.size1_in(g, i - 1) == 0 || check_differentiable("linearization", g, i - 1; argument = name)
    end
    nothing
end

"New symbols of the `n` arguments of `fs[1]`: SX when every function of `fs` is an SX function, MX otherwise."
function linearization_symbols(fs, n)
    T = all(g -> casadi.is_a(g, "SXFunction"), fs) ? SX : MX
    Tuple(T.sym(casadi.name_in(fs[1], i), casadi.size1_in(fs[1], i)) for i in 0:n-1)
end

"""
    linearization(f, h; sparse = false, expression = Val{false}, options...) -> (lin, lin!)
    linearization(f, g, h; sparse = false, expression = Val{false}, options...) -> (lin, lin!)

Generate code that linearizes the state-space model `x' = f(x, u, p)`, `y = h(x, u, p)`
about a point. `lin(x, u, p)` returns the matrices `(A, B, C, D)` at the
point `(x, u, p)`, so that the deviations `δ` from it satisfy `δx' ≈ A δx + B δu` and
`δy ≈ C δx + D δu`. Each is a `Matrix`, also with one column, such as `B` for one input,
or an `SMatrix` when `x` is a static array. `lin!(out, (x, u, p))` writes them into the four
arrays of `out`.

With three functions, the model has algebraic states `z`: `x' = f(x, z, u, p)`,
`0 = g(x, z, u, p)`, `y = h(x, z, u, p)`. Then `lin(x, z, u, p)` returns the matrices of
the same form in `δx` and `δu` alone, with `δz` eliminated, at a point `(x, z, u, p)` where
`g = 0`, which the caller computes; `lin!(out, (x, z, u, p))` writes them.

The functions are those of [`build_function`](@ref) with `vector_columns = false` for
[`linearization_function`](@ref linearization_function)`(f, h; sparse)` or `(f, g, h; sparse)`,
which also states what `f`, `g` and `h` must be. With `sparse = true`, `lin!` writes into
`SparseMatrixCSC` arrays that have the patterns of the outputs of that function. The
functions are compiled by default; `expression = Val{true}` returns their code as one
`Expr`, in which `lin` and `lin!` are named `linearization` and `linearization!`. The
other `options` go to `build_function`.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x = SX.sym("x", 2);

julia> u = SX.sym("u");

julia> p = SX.sym("p");

julia> dx = vcat(x[2], -p * x[1] + u);

julia> f = CasadiFunction("f", [x, u, p], [dx]);

julia> h = CasadiFunction("h", [x, u, p], [x[1:1]]);

julia> lin, lin! = CasADiCodegen.linearization(f, h);

julia> x0 = [0.0, 0.0];

julia> u0 = [0.0];

julia> p0 = [4.0];

julia> A, B, C, D = lin(x0, u0, p0);

julia> A
2×2 Matrix{Float64}:
  0.0  1.0
 -4.0  0.0
```
"""
function linearization(f::casadi.Function, h::casadi.Function; sparse::Bool = false, expression = Val{false}, options...)
    @requires !haskey(options, :vector_columns) "linearization returns matrices, so it sets vector_columns = false itself"
    build_function(linearization_function(f, h; sparse); expression, vector_columns = false, options...)
end

function linearization(f::casadi.Function, g::casadi.Function, h::casadi.Function; sparse::Bool = false, expression = Val{false}, options...)
    @requires !haskey(options, :vector_columns) "linearization returns matrices, so it sets vector_columns = false itself"
    build_function(linearization_function(f, g, h; sparse); expression, vector_columns = false, options...)
end
