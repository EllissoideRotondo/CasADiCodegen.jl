# The Julia array behavior of CasADi matrices that CasADiNative.jl 0.2 does not have: Julia
# arrays of symbols in concatenations and arithmetic, broadcasting over operands of different
# shapes, broadcasting into Julia arrays, iteration, `sum` with `dims`, and some functions of
# Base, LinearAlgebra and SpecialFunctions.
#
# This file is the only one that extends functions of Base and LinearAlgebra for the types of
# CasADiNative.jl and the only one that depends on its internal functions: the package adds
# methods to `_catcheck` and `_bceval`, calls `_apply`, `_bcop` and `_bcelem`, dispatches on
# `CasadiStyle` and concatenates with `casadi._vertcat` and `casadi._horzcat`, which are
# faster than `vcat` for long vectors. The test set "the internal functions of CasADiNative.jl
# that the package uses" of test/test_api.jl checks that they still exist.

"A CasADi symbolic matrix: scalar graph (`SX`) or matrix graph (`MX`)."
const Symbolic = Union{SX,MX}

# Functions of `Base` that the front end does not cover, elementwise as `log10` of the
# front end.
Base.log2(x::Symbolic) = log(x) / log(2.0)
Base.exp2(x::T) where {T<:Symbolic} = casadi.power(convert(T, 2.0), x)
Base.abs2(x::Symbolic) = casadi.times(x, x)

"""
    inv(A::MX, lsolver)

Return the inverse of the square matrix `A` from the linear solver `lsolver` of CasADi, for
example `"qr"`. Throws `DimensionMismatch` when `A` is not square.
"""
function Base.inv(A::MX, lsolver::AbstractString)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("the matrix is not square: its size is $(size(A))"))
    casadi.inv(A, lsolver)
end
SpecialFunctions.erf(x::Symbolic) = casadi.erf(x)
SpecialFunctions.erfinv(x::Symbolic) = casadi.erfinv(x)

"""
    norm(x::Union{SX,MX}, p::Real = 2)

Return the `p`-norm of the elements of `x` as a 1 x 1 matrix, as `LinearAlgebra.norm` of a
Julia matrix: `x` is a vector of all its elements, structural zeros included.
`p = 2` gives the Frobenius norm, `p = Inf` and `p = -Inf` the largest and the smallest
absolute value, and `p = 0` the number of nonzero elements. The norm of an empty `x` is 0.
`opnorm` gives the matrix norm induced by a vector norm.
"""
function LinearAlgebra.norm(x::T, p::Real = 2) where {T<:Symbolic}
    size(x, 1) * size(x, 2) == 0 && return T(0.0)
    p == 2 && return casadi.norm_fro(x)
    # The 1 and infinity norms of CasADi are those of the elements, not of the matrix.
    p == 1 && return casadi.norm_1(x)
    p == Inf && return casadi.norm_inf(x)
    p == -Inf && return casadi.mmin(casadi.abs(x))
    p == 0 && return casadi.sum(casadi.ne(x, T(0.0)))
    # A structural zero gives an infinite term when p < 0.
    a = casadi.abs(p < 0 ? casadi.densify(x) : x)
    # CasADi takes the exponent as a Float64.
    q = Float64(p)
    -1 <= q <= 1 && return casadi.power(casadi.sum(casadi.power(a, T(q))), T(inv(q)))
    # As LinearAlgebra, scale by the largest (p > 1) or smallest (p < -1) absolute value
    # against overflow; a scale that is 0 or infinite is the norm.
    scale = p > 1 ? casadi.norm_inf(x) : casadi.mmin(a)
    scaled = scale * casadi.power(casadi.sum(casadi.power(a / scale, T(q))), T(inv(q)))
    casadi.if_else(casadi.logic_or(casadi.eq(scale, T(0.0)), casadi.eq(scale, T(Inf))), scale, scaled)
end

"""
    opnorm(A::Union{SX,MX}, p::Real = 2)

Return the norm of the matrix `A` induced by the vector `p`-norm, as a 1 x 1 matrix, as
`LinearAlgebra.opnorm`: the largest sum of absolute values of a column for `p = 1`, of a row
for `p = Inf`. CasADi has no symbolic singular values, so `p = 2` takes a row or a column only,
where it is the 2-norm. Throws `ArgumentError` for another `p` or a matrix with `p = 2`.
"""
function LinearAlgebra.opnorm(A::T, p::Real = 2) where {T<:Symbolic}
    p in (1, 2, Inf) || throw(ArgumentError("opnorm: p must be 1, 2 or Inf, got $p"))
    size(A, 1) * size(A, 2) == 0 && return T(0.0)
    p == 1 && return casadi.mmax(casadi.sum1(casadi.abs(A)))
    p == Inf && return casadi.mmax(casadi.sum2(casadi.abs(A)))
    1 in size(A) || throw(ArgumentError("opnorm: p = 2 needs a row or a column, but the matrix has size $(size(A)); " *
                                         "use p = 1 or p = Inf, or norm(A) for the Frobenius norm"))
    casadi.norm_fro(A)
end

# Julia array code on symbols. A CasADi matrix is not an `AbstractArray`, so the methods
# below give it the reductions, the iteration and the mixed arithmetic of an array; a
# Julia array of symbols that meets a CasADi matrix becomes one.

"A matrix of CasADi: numeric (`DM`) or symbolic."
const CasadiMatrix = Union{SX,MX,casadi.DM}

"""
    casadi_matrix(T, a) -> T

Return the Julia array `a` of numbers and symbols as one CasADi matrix of type `T` with the
shape of `a`; a vector becomes a column.
"""
casadi_matrix(::Type{T}, a::AbstractVector{<:Real}) where {T} = T(collect(Float64, a))
casadi_matrix(::Type{T}, a::AbstractMatrix{<:Real}) where {T} = T(Matrix{Float64}(a))
casadi_matrix(::Type{T}, a::AbstractVector) where {T} = isempty(a) ? T(0, 1) : casadi._vertcat(T[graph_element(T, e) for e in a])
casadi_matrix(::Type{T}, a::AbstractMatrix) where {T} =
    casadi._vertcat(T[casadi._horzcat(T[graph_element(T, a[i, j]) for j in axes(a, 2)]) for i in axes(a, 1)])

"Return the number or CasADi matrix `e` as a matrix of type `T`; an SX in an MX graph, or the reverse, throws."
graph_element(::Type{T}, e) where {T} = e isa T ? e : e isa Symbolic ? throw(mixed_graphs(e, T)) : convert(T, e)

# CasADi has no conversion between the two graphs, so one expression holds SX or MX only.
mixed_graphs(x, T) =
    ArgumentError("cannot join an $(typeof(x)) to an $T: CasADi cannot combine SX and MX in one expression; " *
                  "build the SX part from MX symbols, or call an SX Function of it on MX arguments, " *
                  "or expand an MX Function to SX")

# The front end joins numbers, Julia arrays of numbers and CasADi matrices. Every
# concatenation of the front end checks its pieces with `_catcheck`, so a Julia array of
# symbols among them becomes one matrix there, and SX and MX together throw.
function Front._catcheck(pieces::Vector{Any}, d)
    T = graph_type(pieces)
    for x in pieces, e in (x isa AbstractArray ? x : ())
        e isa CasadiMatrix && size(e, 2) > 1 &&
            throw(ArgumentError("concatenation: an element of a Julia array is a $(size(e, 1)) x $(size(e, 2)) matrix, " *
                                "not a column; join the matrix itself"))
    end
    joined = Any[x isa AbstractArray && !(eltype(x) <: Real) ? casadi_matrix(T, x) : x for x in pieces]
    foreach(x -> x isa Symbolic && graph_element(T, x), joined)
    invoke(Front._catcheck, Tuple{Any,Any}, joined, d)
end

"Return `MX` when the pieces, or the elements of an array among them, hold an MX; `SX` when they hold an SX; `DM` otherwise."
function graph_type(pieces)
    holds(T) = any(x -> x isa T || (x isa AbstractArray && any(e -> e isa T, x)), pieces)
    holds(MX) ? MX : holds(SX) ? SX : casadi.DM
end

# As LinearAlgebra, an element of a Julia array that is not a scalar enters with its 2-norm.
function LinearAlgebra.norm(a::AbstractArray{T}, p::Real = 2) where {T<:Symbolic}
    elements = all(e -> size(e) == (1, 1), a) ? vec(a) : T[LinearAlgebra.norm(e) for e in vec(a)]
    LinearAlgebra.norm(casadi_matrix(T, elements), p)
end
LinearAlgebra.opnorm(A::AbstractMatrix{T}, p::Real = 2) where {T<:Symbolic} = LinearAlgebra.opnorm(casadi_matrix(T, A), p)

# The elements of a symbolic matrix are its 1 x 1 matrices; those of a `DM` are numbers.
Base.iterate(x::Symbolic, k::Int = 1) = k > length(x) ? nothing : (x[k], k + 1)
Base.iterate(d::casadi.DM, (m, k) = (Matrix{Float64}(d), 1)) = k > length(m) ? nothing : (m[k], (m, k + 1))
Base.IteratorSize(::Type{casadi.DM}) = Base.HasShape{2}()
Base.IteratorSize(::Type{<:Symbolic}) = Base.HasShape{2}()
Base.eltype(::Type{T}) where {T<:Symbolic} = T
Base.ndims(::Symbolic) = 2

"""
    sum(x::Union{SX,MX}; dims = :, init = 0)

Return the sum of the elements of the symbolic matrix `x` as a 1 x 1 matrix, or with
`dims = 1` or `dims = 2` the row of the sums of its columns or the column of the sums of its rows.
`init` is added to each sum.
"""
function Base.sum(x::Symbolic; dims::Union{Colon,Integer} = :, init::Union{Real,Symbolic} = 0)
    dims isa Colon || dims >= 1 || throw(ArgumentError("sum: dims must be at least 1, got $dims"))
    total = dims isa Colon ? casadi.sum(x) : dims == 1 ? casadi.sum1(x) : dims == 2 ? casadi.sum2(x) : x
    init isa Real && iszero(init) ? total : total + init
end
Base.sum(f, x::Symbolic; kwargs...) = sum(f.(x); kwargs...)
# A `DM` sums as the Julia matrix of its values.
Base.sum(d::casadi.DM; kwargs...) = sum(Matrix{Float64}(d); kwargs...)
Base.sum(f, d::casadi.DM; kwargs...) = sum(f, Matrix{Float64}(d); kwargs...)

# Numbers promote to symbols, so that `[x, 1.0]` is a vector of symbols.
Base.promote_rule(::Type{T}, ::Type{<:Union{AbstractFloat,Integer,Rational,AbstractIrrational}}) where {T<:Symbolic} = T
Base.promote_rule(::Type{T}, ::Type{casadi.DM}) where {T<:Symbolic} = T

# The front end takes Julia arrays of numbers; a Julia array of symbols becomes a matrix.
for op in (:+, :-, :*, :\)
    @eval begin
        Base.$op(a::T, b::AbstractVecOrMat{<:Symbolic}) where {T<:Symbolic} = $op(a, casadi_matrix(T, b))
        Base.$op(a::AbstractVecOrMat{<:Symbolic}, b::T) where {T<:Symbolic} = $op(casadi_matrix(T, a), b)
    end
end
LinearAlgebra.dot(a::T, b::AbstractVector{<:Symbolic}) where {T<:Symbolic} = LinearAlgebra.dot(a, casadi_matrix(T, b))
LinearAlgebra.dot(a::AbstractVector{<:Symbolic}, b::T) where {T<:Symbolic} = LinearAlgebra.dot(casadi_matrix(T, a), b)

# A broadcast without CasADi matrices inside one with them, such as `v .* 2` in `x .+ v .* 2`
# with a Julia vector `v`, is a Julia array, which the front end then takes as an operand.
Front._bceval(bc::Base.Broadcast.Broadcasted) = Base.Broadcast.materialize(bc)

# CasADi applies an operation to whole matrices of one shape only. When the operands
# have different shapes, such as a column and a row, the operation applies to each
# element with the broadcast rules of Julia.
function Front._bceval(bc::Base.Broadcast.Broadcasted{Front.CasadiStyle,<:Any,<:Function})
    args = map(Front._bceval, bc.args)
    bc.f === Base.literal_pow && return Front._apply(bc.f, args...)
    op = Front._bcop(bc.f)
    op === nothing || !same_shape(args) ? Front._bcelem(bc.f, args) : op(args...)
end

"Return whether the operands `args` that are matrices and not 1 x 1 all have one shape; a vector is a column."
function same_shape(args)
    shapes = [(size(a, 1), size(a, 2)) for a in args if (a isa CasadiMatrix || a isa AbstractArray) && length(a) != 1]
    allequal(shapes)
end

# In-place broadcasting into a Julia array or a CasADi matrix.
function Base.copyto!(dest::AbstractArray, bc::Base.Broadcast.Broadcasted{Front.CasadiStyle})
    value = Front._bceval(bc)
    n = length(value)
    n == 1 || n == length(dest) || throw(DimensionMismatch("broadcast: a result of size $(size(value)) does not fit an array of size $(size(dest))"))
    for (k, i) in enumerate(eachindex(dest))
        dest[i] = element_value(value, n == 1 ? 1 : k)
    end
    dest
end
element_value(value::casadi.DM, k) = Float64(value[k])
element_value(value, k) = value[k]
Base.copyto!(dest::CasadiMatrix, bc::Base.Broadcast.Broadcasted{Front.CasadiStyle}) = write_block!(dest, Front._bceval(bc))

"""
    Block(parent, places)

The destination `parent[places...]` of an in-place broadcast such as `A[1:2] .= x`. The index
of a CasADi matrix gives a copy, so the broadcast writes to the `parent` itself.
"""
struct Block{A,I}
    parent::A
    places::I
end
Base.dotview(A::Union{CasadiMatrix,Front.NZ}, places...) = Block(A, places)
Base.Broadcast.materialize!(dest::Union{Block,CasadiMatrix}, value) = write_block!(dest, value)
Base.Broadcast.materialize!(dest::Union{Block,CasadiMatrix}, bc::Base.Broadcast.Broadcasted{<:Any}) = write_block!(dest, Front._bceval(bc))
function write_block!(dest::CasadiMatrix, value)
    dest[:, :] = fitted(typeof(dest), value, size(dest))
    dest
end
function write_block!(dest::Block, value)
    current = dest.parent[dest.places...]
    dest.parent[dest.places...] = fitted(typeof(current), value, size(current))
    dest
end

"""
    fitted(T, value, (r, c)) -> T

Return the result `value` of a broadcast, a number, an array or a CasADi matrix, as a matrix of
type `T` that is one element or has the size `r` x `c`: a row or a column repeats, and a vector
fits a row or a column of its length. Any other size throws a `DimensionMismatch`.
"""
function fitted(::Type{T}, value, (r, c)) where {T}
    v = value isa Tuple ? collect(value) : value
    m = v isa AbstractArray && !isempty(v) ? casadi_matrix(T, v) : v isa AbstractArray ? T(size(v, 1), size(v, 2)) : graph_element(T, v)
    length(m) == 1 && return m
    p, q = size(m)
    (p, q) == (r, c) && return m
    1 in (r, c) && 1 in (p, q) && p * q == r * c && return casadi.transpose(m)
    p in (1, r) && q in (1, c) || throw(DimensionMismatch("broadcast: a result of size $((p, q)) does not fit a block of size $((r, c))"))
    casadi.repmat(m, r ÷ p, c ÷ q)
end

"""
    vertcat(parts::AbstractVector) -> CasADi matrix
    horzcat(parts::AbstractVector) -> CasADi matrix

Join the CasADi matrices and numbers `parts` into one column of blocks or one row of
blocks, as `vertcat` and `horzcat` of CasADi; an empty `parts` gives a 0 x 0 matrix of
its element type, or a `DM`.
"""
vertcat(parts::AbstractVector) = isempty(parts) ? empty_matrix(parts) : casadi._vertcat(collect(parts))
horzcat(parts::AbstractVector) = isempty(parts) ? empty_matrix(parts) : casadi._horzcat(collect(parts))
empty_matrix(parts) = (eltype(parts) <: CasadiMatrix ? eltype(parts) : casadi.DM)(0, 0)

# `casadi.full(d)` and `casadi.sparse(d)` of a `DM` return a null pointer in CasADiNative.jl 0.2,
# which ends the Julia process when it is used. A module cannot overwrite a method while it is
# precompiled, so the methods here have a wider signature, and `__init__` removes the two
# methods of CasADi that hide them. `NullMethod` has no values; it makes the signature wider.
struct NullMethod
    NullMethod() = error("this type has no values")
end
casadi.full(d::Union{casadi.DM,NullMethod}) = Matrix{Float64}(d)
casadi.sparse(d::Union{casadi.DM,NullMethod}) = sparse_matrix(d)

# The extension for SparseArrays.jl has the method for a `DM`.
sparse_matrix(d) = throw(ArgumentError("casadi.sparse gives a SparseMatrixCSC; load SparseArrays.jl first, or use Matrix(d)"))

"Remove the methods of `casadi.full` and `casadi.sparse` for a `DM` that return a null pointer."
function remove_null_methods()
    # While another package is precompiled, the methods of a loaded module stay as they are.
    ccall(:jl_generating_output, Cint, ()) == 0 || return nothing
    for f in (casadi.full, casadi.sparse)
        method = which(f, Tuple{casadi.DM})
        method.module === casadi && Base.delete_method(method)
    end
    nothing
end
