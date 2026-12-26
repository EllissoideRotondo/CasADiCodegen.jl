# The matrix exponential and the discrete periodic Lyapunov equations. In CasADi both need a
# plugin for the SLICOT library, which the CasADi binaries for Julia do not have. Here each one is
# a Julia function that a matrix (MX) graph calls, with the derivative rules of CasADi
# written as expressions, so that derivatives of any order call the same functions.

"The work space of `call` for the number type `T` in this task; `make()` allocates it at the first call."
function task_work(make, call, ::Type{T}) where {T}
    works = get!(() -> IdDict{Any,Any}(), task_local_storage(), call)::IdDict{Any,Any}
    get!(make, works, T)
end

"""
    MatrixExponential(n, block, count)

The exponentials of `count` matrices with `n` rows side by side, as the Julia function that
generated code calls: `(A)` gives `exp(A[k])` for each matrix, and `(A, t)` gives `exp(A[k] * t)`.
The result is an array of the task, which the next call overwrites.

The method is scaling and squaring with a Padé approximant (Higham, 2005), with the limits on
the norm that also bound the error of the first derivative (Al-Mohy and Higham, 2009). A derivative
of order two or more takes the approximant of the highest degree with a smaller limit, since the derivatives of an
approximant agree with those of the exponential up to an order that its degree sets. A matrix whose norm needs a
scaling is balanced first by a diagonal matrix of powers of 2.

A matrix is upper block triangular when `block < n`: its diagonal blocks are equal and have `block` rows,
and the blocks above them hold directions of derivatives. The result is linear in a direction, so only a
diagonal block selects the scaling and the balance. A matrix that is not finite gives NaN.
"""
mutable struct MatrixExponential
    const n::Int
    const block::Int
    const count::Int
end

struct ExponentialWork{T}
    A::Matrix{T}
    powers::NTuple{4,Matrix{T}}     # the powers 2, 4, 6 and 8 of `A`
    U::Matrix{T}
    V::Matrix{T}
    X::Matrix{T}
    results::Matrix{T}
    balance::Vector{Float64}
end

# The degree of each approximant, the largest norm that it takes, and its coefficients from the power 0.
const PADE = ((3, 1.08e-2, (120.0, 60.0, 12.0, 1.0)),
              (5, 2.00e-1, (30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0)),
              (7, 7.83e-1, (17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0)),
              (9, 1.78, (17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0, 90.0, 1.0)))
const PADE_LARGEST = 4.74
const PADE_LARGEST_DERIVATIVES = 2.0     # for the derivatives of order two and more
const PADE_13 = (64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0, 10559470521600.0,
                 670442572800.0, 33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0)

"The largest sum of absolute values of a column within the diagonal blocks of `A` that have `block` rows; NaN when an element is not finite."
function block_norm(A::Matrix, block::Int)
    result = 0.0
    for j in axes(A, 2)
        first_row = block * div(j - 1, block)
        total = 0.0
        for i in axes(A, 1)
            value = abs(Float64(plain(A[i, j])))
            isfinite(value) || return NaN
            first_row < i <= first_row + block && (total += value)
        end
        result = max(result, total)
    end
    result
end

"""
    balance!(d, A, block) -> Bool

Overwrite `A` with `D \\ A * D` for a diagonal matrix `D` of powers of 2 that brings the sums of the rows and columns of the first
diagonal block close to each other, as LAPACK's `gebal` does. The same diagonal `d` repeats for each block. Return false,
and leave `A` as it is, when no scaling makes the sums smaller.
"""
function balance!(d::Vector{Float64}, A::Matrix, block::Int)
    fill!(d, 1.0)
    changed = false
    for _ in 1:20
        # Loop invariant: the block with the elements A[i, j] * d[j] / d[i] has the exponential of `A`, scaled in the same way.
        again = false
        for k in 1:block
            row = column = 0.0
            for i in 1:block
                i == k && continue
                column += abs(Float64(plain(A[i, k]))) / d[i] * d[k]
                row += abs(Float64(plain(A[k, i]))) * d[i] / d[k]
            end
            (row > 0 && column > 0) || continue
            factor = exp2(round(log2(row / column) / 2))
            column * factor + row / factor < 0.95 * (column + row) || continue
            d[k] *= factor
            again = changed = true
        end
        again || break
    end
    changed || return false
    scale_similar!(A, d, block, false)
    true
end

"Multiply element `(i, j)` of `A` by `d[j] / d[i]`, or divide by it when `undo`, where `d` repeats every `block` rows."
function scale_similar!(A::Matrix, d::Vector{Float64}, block::Int, undo::Bool)
    for j in axes(A, 2), i in axes(A, 1)
        row, column = d[mod1(i, block)], d[mod1(j, block)]
        A[i, j] *= undo ? row / column : column / row
    end
    A
end

"Overwrite `C` with `c * I` plus the sum of `coefficients[k] * powers[k]`."
function weighted_sum!(C::Matrix, c, coefficients::NTuple{K,Float64}, powers::NTuple{K,Matrix}) where {K}
    for i in eachindex(C)
        C[i] = sum(ntuple(k -> coefficients[k] * powers[k][i], Val(K)))
    end
    for i in axes(C, 1)
        C[i, i] += c
    end
    C
end

(e::MatrixExponential)(A) = e(A, true)
function (e::MatrixExponential)(A, t)
    T = promote_type(Float64, eltype(A), eltype(t))
    n = e.n
    m = task_work(e, T) do
        square() = Matrix{T}(undef, n, n)
        ExponentialWork{T}(square(), (square(), square(), square(), square()), square(), square(), square(), Matrix{T}(undef, n, n * e.count),
                           Vector{Float64}(undef, e.block))
    end::ExponentialWork{T}
    # A matrix of 2^k blocks holds derivatives of order k, and each level of dual numbers adds one.
    high_order = trailing_zeros(n ÷ e.block) + derivative_order(T) >= 2
    limit = high_order ? PADE_LARGEST_DERIVATIVES : PADE_LARGEST
    for k in 1:e.count
        first_element = n^2 * (k - 1)
        for i in eachindex(m.A)
            m.A[i] = A[first_element+i] * only(t)
        end
        largest_sum = block_norm(m.A, e.block)
        if isfinite(largest_sum)
            balanced = largest_sum > limit && balance!(m.balance, m.A, e.block)
            balanced && (largest_sum = block_norm(m.A, e.block))
            exponential!(m, largest_sum, limit, high_order)
            balanced && scale_similar!(m.X, m.balance, e.block, true)
        else
            fill!(m.X, NaN)
        end
        copyto!(m.results, first_element + 1, m.X, 1, n^2)
    end
    m.results
end

"Write the exponential of `m.A`, whose diagonal blocks have the norm `bound`, to `m.X`."
function exponential!(m::ExponentialWork{T}, bound::Float64, limit::Float64, high_order::Bool) where {T}
    (; A, powers, U, V, X) = m
    squarings = bound <= limit ? 0 : ceil(Int, log2(bound / limit))
    squarings > 0 && (A .*= exp2(-squarings))
    A2, A4, A6, A8 = powers
    mul!(A2, A, A)
    takes(k) = !high_order && bound <= PADE[k][2]
    if takes(1)
        approximant!(m, PADE[1][3], (A2,))
    else
        mul!(A4, A2, A2)
        if takes(2)
            approximant!(m, PADE[2][3], (A2, A4))
        else
            mul!(A6, A4, A2)
            if takes(3)
                approximant!(m, PADE[3][3], (A2, A4, A6))
            elseif takes(4)
                mul!(A8, A4, A4)
                approximant!(m, PADE[4][3], (A2, A4, A6, A8))
            else
                b = PADE_13
                # U = A * (A6 * (b13 A6 + b11 A4 + b9 A2) + b7 A6 + b5 A4 + b3 A2 + b1 I), and V in the same way.
                weighted_sum!(X, 0.0, (b[10], b[12], b[14]), (A2, A4, A6))
                weighted_sum!(V, b[2], (b[4], b[6], b[8]), (A2, A4, A6))
                mul!(V, A6, X, true, true)
                mul!(U, A, V)
                weighted_sum!(X, 0.0, (b[9], b[11], b[13]), (A2, A4, A6))
                weighted_sum!(V, b[1], (b[3], b[5], b[7]), (A2, A4, A6))
                mul!(V, A6, X, true, true)
            end
        end
    end
    # The approximant is (V - U) \ (V + U).
    X .= V .+ U
    V .-= U
    eliminate!(V, X)
    for _ in 1:squarings
        # Loop invariant: `X` is the exponential of the matrix divided by a power of 2 that each pass halves.
        mul!(U, X, X)
        copyto!(X, U)
    end
    X
end

"Write the odd part `U` and the even part `V` of the Padé approximant with the coefficients `b`."
function approximant!(m::ExponentialWork, b::NTuple{N,Float64}, powers::NTuple{K,Matrix}) where {N,K}
    weighted_sum!(m.X, b[2], ntuple(k -> b[2k+2], Val(K)), powers)
    mul!(m.U, m.A, m.X)
    weighted_sum!(m.V, b[1], ntuple(k -> b[2k+1], Val(K)), powers)
end

"""
    PeriodicLyapunov(n, periods, sides)

The solution of the discrete periodic Lyapunov equations, as the Julia function that generated
code calls. `A` holds `periods` matrices with `n` rows side by side. `V` and the result hold
`sides` groups of `periods` such matrices, one group per right-hand side. The result is an array of
the task, which the next call overwrites.

The product of all matrices gives one Lyapunov equation for the first matrix of the solution,
which is a linear system for the elements on and above its diagonal. The recursion then gives
the others. The function uses the symmetric part of each matrix of `V`.
"""
mutable struct PeriodicLyapunov
    const n::Int
    const periods::Int
    const sides::Int
end

struct LyapunovWork{T}
    A::Vector{Matrix{T}}
    product::Matrix{T}
    step::Matrix{T}
    current::Matrix{T}
    system::Matrix{T}
    first::Matrix{T}        # column `s`: the elements of the first matrix of the solution for the right-hand side `s`
    P::Matrix{T}
end

"Overwrite `X` with `A * X * A'` plus the symmetric part of matrix `k` of `V`, whose first element follows `V[at]`."
function lyapunov_step!(X::Matrix, A::Matrix, V, at::Int, step::Matrix)
    n = size(A, 1)
    mul!(step, A, X)
    for j in 1:n, i in 1:j
        value = (V[at+i+n*(j-1)] + V[at+j+n*(i-1)]) / 2
        for k in 1:n
            value += step[i, k] * A[j, k]
        end
        X[i, j] = X[j, i] = value
    end
    X
end

function (e::PeriodicLyapunov)(A, V)
    T = promote_type(Float64, eltype(A), eltype(V))
    n, periods, sides = e.n, e.periods, e.sides
    m = task_work(e, T) do
        square() = Matrix{T}(undef, n, n)
        count = n * (n + 1) ÷ 2
        LyapunovWork{T}([square() for _ in 1:periods], square(), square(), square(), Matrix{T}(undef, count, count), Matrix{T}(undef, count, sides),
                        Matrix{T}(undef, n, n * periods * sides))
    end::LyapunovWork{T}
    for k in 1:periods, i in 1:n^2
        m.A[k][i] = A[(k-1)*n^2+i]
    end
    copyto!(m.product, m.A[1])
    for k in 2:periods
        mul!(m.step, m.A[k], m.product)
        copyto!(m.product, m.step)
    end
    at(s, k) = ((s - 1) * periods + k - 1) * n^2
    # The equation X = F * X * F' + W for the product F, where W is what the recursion makes of zero.
    F, row = m.product, 0
    for j in 1:n, i in 1:j
        row += 1
        column = 0
        for l in 1:n, k in 1:l
            column += 1
            m.system[row, column] = (row == column) - (k == l ? F[i, k] * F[j, k] : F[i, k] * F[j, l] + F[i, l] * F[j, k])
        end
    end
    for s in 1:sides
        fill!(m.current, zero(T))
        foreach(k -> lyapunov_step!(m.current, m.A[k], V, at(s, k), m.step), 1:periods)
        row = 0
        for j in 1:n, i in 1:j
            m.first[row+=1, s] = m.current[i, j]
        end
    end
    eliminate!(m.system, m.first)
    for s in 1:sides
        row = 0
        for j in 1:n, i in 1:j
            m.current[i, j] = m.current[j, i] = m.first[row+=1, s]
        end
        for k in 1:periods
            copyto!(m.P, at(s, k) + 1, m.current, 1, n^2)
            k < periods && lyapunov_step!(m.current, m.A[k], V, at(s, k), m.step)
        end
    end
    m.P
end

# The CasADi side of these functions. `forward(inputs, results, D, directions)` and
# `reverse(inputs, results, D, directions)` give the derivatives as expressions, where each matrix of `D` holds the
# seeds of all `directions` side by side.
struct RuleCallback <: RecordedCallback
    call::JuliaCall
    evaluate::Any
    forward::Any
    reverse::Any
end

casadi.has_forward(cb::RuleCallback, count) = true
casadi.has_reverse(cb::RuleCallback, count) = true
casadi.get_forward(cb::RuleCallback, count, name, names_in, names_out, options) =
    rule_function(cb.forward, cb, count, cb.call.shapes_in, name, names_in, names_out, options)
casadi.get_reverse(cb::RuleCallback, count, name, names_in, names_out, options) =
    rule_function(cb.reverse, cb, count, cb.call.shapes_out, name, names_in, names_out, options)

"The CasADi function of the derivatives in `count` directions: CasADi puts the directions side by side."
function rule_function(rule, cb::RuleCallback, count, seeds, name, names_in, names_out, options)
    symbols(shapes, width) = MX[MX.sym("s", dims[1], dims[2] * width) for dims in shapes]
    inputs, results, directions = symbols(cb.call.shapes_in, 1), symbols(cb.call.shapes_out, 1), symbols(seeds, Int(count))
    casadi.Function(name, [inputs; results; directions], rule(inputs, results, directions, Int(count)), names_in, names_out, options)
end

# (the type of the call, its sizes) => its CasADi function: one for each size in a session.
const MATRIX_FUNCTIONS = Dict{Any,Any}()

function rule_callback(name::String, call, shapes_in, shapes_out, forward, reverse)
    shapes(list) = Tuple{Vararg{Int}}[list...]
    record = JuliaCall(name, call, length(shapes_in), shapes(shapes_in), shapes(shapes_out), collect(map(prod, shapes_in)), collect(map(prod, shapes_out)))
    recorded_function(RuleCallback(record, call, forward, reverse))
end

stage(X, n::Int, k::Int) = X[:, (k-1)*n+1:k*n]
beside(parts) = horzcat(vec(parts))

"""
    arranged(X, index) -> MX

The dense matrix whose element `(i, j, ...)` is element `index[i, j, ...]` of `X`, with all dimensions after the
first one side by side. One such operation serves all directions of a derivative, so that the
size of the generated code does not grow with their number.
"""
function arranged(X, index::AbstractArray{Int})
    # The method for integers: the front end takes `X[index]` as an index that is an expression, whose derivatives are dense.
    elements = invoke(casadi.get_nz, Tuple{MX,Bool,Any}, casadi.densify(X), true, collect(vec(index)))
    casadi.reshape(elements, size(index, 1), length(index) ÷ size(index, 1))
end

"""
The derivatives of the exponentials of the `count` matrices `A` in the directions `D`, as many for each matrix as `D` holds
groups. A derivative is a block of the exponential of a matrix of twice the size. When `transposed`, the derivatives are those of the
transposed matrices; their blocks then go in reverse order, which keeps the matrices upper block triangular.
"""
function exponential_derivatives(A, D, n::Int, block::Int, count::Int, directions::Int; transposed::Bool = false)
    of_A, of_D = LinearIndices((n, n, count)), n^2 * count .+ LinearIndices((n, n, count, directions))
    zero_element = n^2 * count * (directions + 1) + 1
    order = transposed ? vec(reverse(reshape(1:n, block, :); dims = 2)) : 1:n
    index = fill(zero_element, 2n, 2n, count, directions)
    for d in 1:directions, k in 1:count, j in 1:n, i in 1:n
        index[i, j, k, d] = index[n+i, n+j, k, d] = transposed ? of_A[order[j], order[i], k] : of_A[i, j, k]
        index[i, n+j, k, d] = of_D[order[i], order[j], k, d]
    end
    elements = vertcat([casadi.vec(casadi.densify(A)), casadi.vec(casadi.densify(D)), MX(0.0)])
    result = exponential_function(2n, block, count * directions)(arranged(elements, index))
    arranged(result, LinearIndices(index)[invperm(order), n .+ invperm(order), :, :])
end

exponential_function(n::Int, block::Int = n, count::Int = 1) = get!(MATRIX_FUNCTIONS, (:expm, n, block, count)) do
    shape = ((n, n * count),)
    rule_callback("expm_$(n)_$(block)_$count", MatrixExponential(n, block, count), shape, shape,
                  ((A,), _, (D,), directions) -> [exponential_derivatives(A, D, n, block, count, directions)],
                  ((A,), _, (D,), directions) -> [exponential_derivatives(A, D, n, block, count, directions; transposed = true)])
end

"The function `(A, t) -> exp(A * t)` for a matrix `A` without derivatives."
constant_exponential(n::Int) = get!(MATRIX_FUNCTIONS, (:expm_const, n)) do
    rule_callback("expm_const_$n", MatrixExponential(n, n, 1), ((n, n), (1, 1)), ((n, n),),
                  ((A, _), (Y,), (_, dt), directions) -> [casadi.kron(dt, A * Y)],
                  ((A, _), (Y,), (D,), directions) -> [MX(n, n * directions), casadi.vec(A * Y)' * casadi.reshape(D, n^2, directions)])
end

const NumericMatrix = Union{DM,AbstractMatrix{<:Union{AbstractFloat,Integer}},AbstractFloat,Integer}

"""
    expm(A, t = 1) -> MX or DM

Return the matrix exponential of `A * t`. `A` is a square matrix and `t` a scalar, and each one is
an `MX` expression, a `DM` or numbers. The result is dense.

Generated code computes the value in Julia, by scaling and squaring, and calls no CasADi.
Derivatives exist in every order. Each direction of a derivative costs the exponential of a matrix of twice
the size; when `A` has no symbols, a derivative by `t` costs one matrix product instead. An `SX`
expression cannot hold the function, so `SX` arguments throw an `ArgumentError`.

`casadi.expm` and `casadi.expm_const` need the plugin `"slicot"`, which the CasADi binaries
for Julia do not have.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> t = MX.sym("t");

julia> Phi = CasADiCodegen.expm([0 1; 0 0], t);

julia> f = CasadiFunction("f", [t], [Phi, jacobian(Phi, t)]);

julia> g, g! = build_function(f; expression = Val{false});

julia> g(3.0)
([1.0 3.0; 0.0 1.0], [0.0, 0.0, 1.0, 0.0])
```
"""
function expm(A::Union{MX,NumericMatrix}, t::Union{MX,DM,Real} = 1)
    n = size(A, 1)
    @requires size(A) == (n, n) || (A isa Real) "expm needs a square matrix, got the size $(size(A))"
    @requires n > 0 "expm needs a matrix with elements"
    @requires length(t) == 1 "expm needs a scalar t, got the size $(size(t))"
    A isa Real && (A = DM(Float64(A)); n = 1)
    t isa MX && (!(A isa MX) || isempty(casadi.symvar(A))) && return constant_exponential(n)(A, t)
    exponential_function(n)(A * t)
end
expm(A, t = 1) = throw(ArgumentError("expm takes MX expressions, DM matrices and numbers, got $(typeof(A)) and $(typeof(t))"))

"""
    lyapunov_function(n, periods, sides) -> CasADiCodegen.Function

The CasADi function `(A, V) -> P` of `PeriodicLyapunov`. A derivative has the same matrices `A`
as the equations, so all directions of a call are right-hand sides of one linear system.
"""
lyapunov_function(n::Int, periods::Int, sides::Int) = get!(MATRIX_FUNCTIONS, (:dplesol, n, periods, sides)) do
    # The elements of a matrix with `n` rows by row, column, stage, right-hand side and direction.
    elements(sides, directions) = LinearIndices((n, n, periods, sides, directions))
    # The matrices of one stage in all directions, one below the other: one product then serves all directions.
    below(X, sides, directions, k, s) = arranged(X, permutedims(elements(sides, directions)[:, :, k, s, :], (1, 3, 2)) |> index -> reshape(index, n * directions, n))
    # Element (i, j) of the product number `m` in the direction `d`, where `beside` joins the products.
    position(i, j, m, d, directions) = i + n * (d - 1) + n * directions * (j - 1 + n * (m - 1))
    function forward((A, V), (P,), (dA, dV), directions)
        products = beside([below(dA, 1, directions, k, 1) * (stage(P, n, (s - 1) * periods + k) * stage(A, n, k)') for k in 1:periods, s in 1:sides])
        index = [position(i, j, (s - 1) * periods + k, d, directions) for i in 1:n, j in 1:n, k in 1:periods, s in 1:sides, d in 1:directions]
        right = arranged(products, index) + arranged(products, permutedims(index, (2, 1, 3, 4, 5))) + dV
        [lyapunov_function(n, periods, sides * directions)(A, right)]
    end
    # The multipliers satisfy L[k-1] = A[k]' * L[k] * A[k] + D[k]: the same equations with the matrices transposed and in reverse order.
    function reverse((A, V), (P,), (D,), directions)
        backward = elements(sides, directions)[:, :, periods:-1:1, :, :]
        transposed = permutedims(elements(1, 1)[:, :, periods:-1:1, 1, 1], (2, 1, 3))
        L = lyapunov_function(n, periods, sides * directions)(arranged(A, transposed), arranged(D, backward))
        multipliers = arranged(L, backward)
        products = beside([sum(below(multipliers, sides, directions, k, s) * (stage(A, n, k) * stage(P, n, (s - 1) * periods + k)) for s in 1:sides)
                           for k in 1:periods])
        [2 * arranged(products, [position(i, j, k, d, directions) for i in 1:n, j in 1:n, k in 1:periods, d in 1:directions]), multipliers]
    end
    rule_callback("dplesol_$(n)_$(periods)_$sides", PeriodicLyapunov(n, periods, sides), ((n, n * periods), (n, n * periods * sides)),
                  ((n, n * periods * sides),), forward, reverse)
end

"""
    dplesol(A::AbstractVector, V::AbstractVector) -> Vector
    dplesol(A, V) -> MX or DM

Solve the discrete periodic Lyapunov equations

    P[k+1] = A[k] * P[k] * A[k]' + V[k],  k = 1, ..., K,  with P[K+1] = P[1]

and return the `K` symmetric matrices `P`. `A` and `V` hold `K` square matrices of one size,
each an `MX` expression, a `DM` or numbers. With two matrices in place of the vectors, `K` is 1 and the result is
the matrix `P = A * P * A' + V`. Only the symmetric part of each `V[k]` counts.

Generated code solves the equations in Julia and calls no CasADi. The cost grows with the
sixth power of the size of the matrices, since the elements of `P[1]` are the unknowns of a dense linear
system. Derivatives exist in every order, and all directions of one derivative share a factorization.

A solution exists when no product of two eigenvalues of `A[K] * ... * A[1]` is 1, so an unstable
product is allowed. The rounding errors grow with the square of the norm of the product, and when a
product of two eigenvalues is close to 1. Without a solution the result has elements that are not finite, or that are very large.
An `SX` expression cannot hold the function, so `SX` arguments throw an `ArgumentError`.

`casadi.dplesol` needs the plugin `"slicot"`, which the CasADi binaries for Julia do not have.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> a = MX.sym("a");

julia> P = CasADiCodegen.dplesol([a, 0.5], [1.0, 3.0]);

julia> f = CasadiFunction("f", [a], P);

julia> g, g! = build_function(f; expression = Val{false});

julia> g(0.0)
([3.25], [1.0])
```
"""
function dplesol(A::AbstractVector, V::AbstractVector)
    allowed(X) = X isa Union{MX,NumericMatrix}
    @requires all(allowed, A) && all(allowed, V) "dplesol takes MX expressions, DM matrices and numbers, got $(unique(map(typeof, [A; V])))"
    @requires !isempty(A) "dplesol needs at least one matrix A"
    @requires length(A) == length(V) "dplesol needs one V for each A, got $(length(A)) and $(length(V))"
    n = size(first(A), 1)
    square(X) = X isa Real ? n == 1 : size(X) == (n, n)
    @requires n > 0 && all(square, A) && all(square, V) "dplesol needs square matrices of one size, got the sizes $(unique(map(size, [A; V])))"
    symbolic = any(X -> X isa MX, A) || any(X -> X isa MX, V)
    convert_each(X) = beside([symbolic ? MX(x) : DM(x) for x in X])
    P = lyapunov_function(n, length(A), 1)(convert_each(A), convert_each(V))
    [stage(P, n, k) for k in eachindex(A)]
end
dplesol(A::Union{MX,NumericMatrix}, V::Union{MX,NumericMatrix}) = only(dplesol([A], [V]))
dplesol(A, V) = throw(ArgumentError("dplesol takes MX expressions, DM matrices and numbers, got $(typeof(A)) and $(typeof(V))"))
