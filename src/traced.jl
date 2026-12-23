"""
    Traced{S}(value::S) <: Real

A real number that records the operations on it as a CasADi expression of type `S`, which
is `SX` or `MX`, so that generic Julia code traces into a CasADi graph.

Arithmetic, the elementary functions, `min`, `max`, `clamp`, `ifelse`, `floor`, `ceil`,
`trunc`, `rem`, `mod`, `copysign`, `cbrt`, the 2-norm `norm(v)` and `SpecialFunctions.erf`, `erfc` and
`erfinv` give `Traced` values; a plain number promotes to `Traced`, a `BigFloat` as a
`Float64`. CasADi has no complementary error function, so `erfc(x)` is `1 - erf(x)`: its
relative error is near `1e-12` at `x = 3` and `1e-5` at `x = 5`, and from about `x = 6`,
where `erfc` is near `2e-17`, the value is zero. Its derivative keeps full accuracy.
`det(A)`, `inv(A)` and `A \\ b` with a vector `b`, for a square `Matrix` `A` of `Traced`
values, and `A \\ b` for a structured or sparse `A`, are formed by CasADi,
since LinearAlgebra's factorizations choose pivots by comparing values. A comparison
gives a traced condition, not a `Bool`, so an `if`, `&&` or `? :` on traced values throws
a `TypeError` instead of following one branch. An operation on an SX trace and an MX trace
throws an `ArgumentError`. A condition times a value gives the value
or zero, as a `Bool` does: `(x <= 0) * Inf` is zero for a positive `x`.
`mod` and `clamp` give Julia's results, also for a large quotient, signed zeros and NaN.
`min` and `max` are CasADi's `fmin` and `fmax`, which return the other operand for a NaN,
where Julia returns NaN. Use `ifelse`, `min`, `max` or `clamp` for a choice that depends
on the input, or
[`CasADiCodegen.callback`](@ref "Call a Julia function from the model")
for a Julia function with branches.

`norm`, and `hypot` of three or more values, are the square root of the sum of squares,
without the scaling of Julia, so they overflow for elements above about `1e154` and lose
digits below about `1e-154`.

See [`CasADiCodegen.traced`](@ref traced) and [`CasADiCodegen.untraced`](@ref untraced).
"""
struct Traced{S<:Symbolic} <: Real
    value::S
    Traced{S}(value::S) where {S<:Symbolic} = new{S}(value)
end
Traced(value::S) where {S<:Symbolic} = Traced{S}(value)
Traced{S}(x::Traced{S}) where {S<:Symbolic} = x
Traced{S}(x::Real) where {S<:Symbolic} = Traced{S}(convert(S, Float64(x)))
mixed_traces() = throw(ArgumentError("an operation joins an SX trace and an MX trace: trace with one of SX and MX"))
Traced{S}(::Traced) where {S<:Symbolic} = mixed_traces()

Base.convert(::Type{Traced{S}}, x::Real) where {S<:Symbolic} = Traced{S}(x)
Base.convert(::Type{Traced{S}}, x::Traced{S}) where {S<:Symbolic} = x
Base.promote_rule(::Type{Traced{S}}, ::Type{<:Real}) where {S<:Symbolic} = Traced{S}
# BigFloat promotes every real type to BigFloat; without these rules the two directions
# disagree and the promotion recurses. The constant becomes a Float64 in the graph.
Base.promote_rule(::Type{Traced{S}}, ::Type{BigFloat}) where {S<:Symbolic} = Traced{S}
Base.promote_rule(::Type{BigFloat}, ::Type{Traced{S}}) where {S<:Symbolic} = Traced{S}
Base.promote_rule(::Type{Traced{SX}}, ::Type{Traced{MX}}) = mixed_traces()
Base.promote_rule(::Type{Traced{MX}}, ::Type{Traced{SX}}) = mixed_traces()

Base.zero(::Type{Traced{S}}) where {S<:Symbolic} = Traced{S}(0.0)
Base.one(::Type{Traced{S}}) where {S<:Symbolic} = Traced{S}(1.0)
Base.zero(x::Traced) = zero(typeof(x))
Base.one(x::Traced) = one(typeof(x))
Base.float(x::Traced) = x
Base.show(io::IO, x::Traced) = print(io, "Traced(", x.value, ")")

for f in (:+, :-, :/, :^, :atan, :hypot, :&, :|)
    @eval Base.$f(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = Traced{S}($f(a.value, b.value))
end
# The smaller of two conditions is their conjunction, and the larger their disjunction, which stay conditions.
for (f, logical) in ((:min, :&), (:max, :|))
    @eval Base.$f(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} =
        is_condition(a.value) && is_condition(b.value) ? $logical(a, b) : Traced{S}($f(a.value, b.value))
end

const CONDITION_OPS = (casadi.OP_LT, casadi.OP_LE, casadi.OP_EQ, casadi.OP_NE, casadi.OP_NOT, casadi.OP_AND, casadi.OP_OR)
"""
    is_condition(x::Symbolic) -> Bool

Whether the scalar expression `x` is a traced condition: a comparison, a logical
operation, or the product of two conditions.
"""
is_condition(x::Symbolic) = casadi.op(x) in CONDITION_OPS ||
    (casadi.op(x) == casadi.OP_IF_ELSE_ZERO && is_condition(casadi.dep(x, 1)))

# A condition times a value is the value or zero, as `false * Inf == 0` in Julia, where a
# `Bool` is a strong zero; CasADi would give `0 * Inf == NaN`.
function Base.:*(a::Traced{S}, b::Traced{S}) where {S<:Symbolic}
    is_condition(a.value) && return Traced{S}(casadi.if_else(a.value, b.value, S(0.0)))
    is_condition(b.value) && return Traced{S}(casadi.if_else(b.value, a.value, S(0.0)))
    Traced{S}(a.value * b.value)
end
for (f, c) in ((:<, :lt), (:<=, :le), (:(==), :eq))
    @eval Base.$f(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.$c(a.value, b.value))
end
function Base.:^(a::Traced{S}, n::Integer) where {S<:Symbolic}
    n < 0 && return inv(a)^(-widen(n))    # `-n` overflows for the smallest integer of a type
    is_condition(a.value) && return n == 0 ? one(a) : a
    Traced{S}(a.value^n)
end
# The derivative of the scalar MX `inv` of CasADi 3.8.2 is zero; that of a quotient is right.
Base.inv(a::Traced) = one(a) / a

for f in (:-, :sqrt, :exp, :log, :log2, :log10, :log1p, :expm1, :abs, :abs2, :!,
          :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh)
    @eval Base.$f(a::Traced{S}) where {S<:Symbolic} = Traced{S}($f(a.value))
end
Base.sincos(a::Traced) = (sin(a), cos(a))
Base.exp2(a::Traced) = oftype(a, 2.0)^a
Base.exp10(a::Traced) = oftype(a, 10.0)^a
Base.deg2rad(a::Traced) = a * (pi / 180)
Base.rad2deg(a::Traced) = a * (180 / pi)
# `mod(a, 2pi)` divides by the rounded 2π, which is wrong by the rounding error times the
# number of turns. The sine and the cosine reduce by the exact 2π.
function Base.mod2pi(a::Traced{S}) where {S<:Symbolic}
    angle = atan(sin(a), cos(a))
    turned = ifelse(angle < 0, angle + 2pi, angle)
    Traced{S}(signed_select(((a >= 0) & (a <= 2pi)).value, a.value, turned.value))   # Float64(2π) is below 2π
end
# The generic methods of these tests answer `false` for every `Real` that is no `AbstractFloat`.
Base.isnan(a::Traced) = !(a <= Inf)
Base.isinf(a::Traced) = abs(a) == Inf
Base.isfinite(a::Traced) = abs(a) < Inf
# One method for each set of traced arguments, because fewer methods are ambiguous.
for (X, L, H) in Iterators.product((:Traced, :Real), (:Traced, :Real), (:Traced, :Real))
    X === L === H === :Real || @eval Base.clamp(x::$X, lo::$L, hi::$H) = traced_clamp(x, lo, hi)
end
traced_type(a::Traced, _...) = typeof(a)
traced_type(::Real, others...) = traced_type(others...)
function traced_clamp(x::Real, lo::Real, hi::Real)
    T = traced_type(x, lo, hi)
    T(julia_clamp(convert(T, x).value, convert(T, lo).value, convert(T, hi).value))
end
# A condition joins a plain `Bool`, as `(x > 0) & true` in generic code.
for f in (:&, :|)
    @eval Base.$f(a::Traced{S}, b::Real) where {S<:Symbolic} = $f(a, convert(Traced{S}, b))
    @eval Base.$f(a::Real, b::Traced{S}) where {S<:Symbolic} = $f(convert(Traced{S}, a), b)
    @eval Base.$f(a::Traced, b::Traced) = mixed_traces()
end
for f in (:copysign, :flipsign, :hypot)
    @eval Base.$f(a::Traced, b::Traced) = mixed_traces()
end

# `floor`, `ceil` and `trunc` of a real number call `round` with a rounding mode.
Base.round(x::Traced{S}, ::RoundingMode{:Down}) where {S<:Symbolic} = Traced{S}(casadi.floor(x.value))
Base.round(x::Traced{S}, ::RoundingMode{:Up}) where {S<:Symbolic} = Traced{S}(casadi.ceil(x.value))
Base.round(x::Traced{S}, ::RoundingMode{:ToZero}) where {S<:Symbolic} =
    Traced{S}(signed_select(casadi.lt(x.value, S(0.0)), casadi.ceil(x.value), casadi.floor(x.value)))
Base.rem(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.fmod(a.value, b.value))
Base.mod(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = Traced{S}(julia_mod(a.value, b.value))

"""
    signed_select(c, a, b) -> Symbolic

`ifelse(c, a, b)` of Julia as a CasADi expression, also for a signed zero. The `if_else`
of CasADi scalars adds `c * a` and `!c * b`, so a chosen `-0.0` becomes `0.0`; here the
sum is of values without their sign, which a choice between `±1` gives back. The products
with `±1` are exact, and the derivative at zero is that of the chosen value, where the
derivative of CasADi's `copysign(x, y)` for `x` is zero at `x = 0`.
"""
function signed_select(c::S, a::S, b::S) where {S<:Symbolic}
    one_ = S(1.0)
    s = casadi.if_else(c, casadi.copysign(one_, a), casadi.copysign(one_, b))
    s * casadi.if_else(c, s * a, s * b)
end

"""
    julia_mod(a, b) -> Symbolic

`mod(a, b)` of Julia as a CasADi expression: the exact remainder of `fmod`, moved by `b`
when it is not zero and its sign differs from that of `b`, with the sign of `b`, as `Base.mod` of the Julia
that traces the model (Julia 1.13 returns a finite `a` for an infinite `b`; Julia 1.12
does not). The form `a - b * floor(a / b)` loses the remainder when `a / b` is large: it
gives 0 for `mod(1e16, 3.0)`, which is 1.
"""
function julia_mod(a::S, b::S) where {S<:Symbolic}
    r = casadi.fmod(a, b)
    zero_ = S(0.0)
    moved = casadi.logic_and(casadi.ne(r, zero_), casadi.ne(casadi.gt(r, zero_), casadi.gt(b, zero_)))
    s = casadi.copysign(S(1.0), b)
    m = s * casadi.if_else(moved, s * (r + b), s * r)                    # the sign of `b` also for a zero, as in `signed_select`
    VERSION < v"1.13" && return m
    finite_a = casadi.lt(casadi.abs(a), S(Inf))                          # CasADi simplifies `a - a` to zero, also for Inf
    signed_select(casadi.logic_and(casadi.eq(casadi.abs(b), S(Inf)), finite_a), a, m)
end

"""
    julia_clamp(x, lo, hi) -> Symbolic

`clamp(x, lo, hi)` of Julia as a CasADi expression: the upper bound is tested first,
which decides for `lo > hi`, and a NaN passes.
"""
julia_clamp(x::S, lo::S, hi::S) where {S<:Symbolic} =
    signed_select(casadi.gt(x, hi), hi, signed_select(casadi.lt(x, lo), lo, x))
Base.copysign(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.copysign(a.value, b.value))
Base.signbit(a::Traced) = copysign(one(a), a) < 0
Base.copysign(a::Traced, b::Real) = copysign(promote(a, b)...)
for T in (:Real, :Float64, :Float32, :Float16, :Signed, :Rational)
    @eval Base.copysign(a::$T, b::Traced) = copysign(promote(a, b)...)
end
Base.flipsign(a::Traced{S}, b::Traced{S}) where {S<:Symbolic} = a * copysign(one(a), b)   # `ifelse` loses the sign of a zero
Base.flipsign(a::Traced, b::Real) = flipsign(promote(a, b)...)
for T in (:Real, :Float64, :Float32, :Float16, :Signed)
    @eval Base.flipsign(a::$T, b::Traced) = flipsign(promote(a, b)...)
end
Base.hypot(a::Traced, b::Real) = hypot(promote(a, b)...)
Base.hypot(a::Real, b::Traced) = hypot(promote(a, b)...)
# A nested `hypot` has no derivative where its inner arguments are zero and the others are not.
Base.hypot(a::Traced{S}, b::Real, c::Real, rest::Real...) where {S<:Symbolic} =
    Base.Math._hypot(map(x -> convert(Traced{S}, x), (a, b, c, rest...)))      # the square of a constant can overflow in the type of the constant
# `hypot` of three or more values with a constant first comes here after the promotion. A method
# of `hypot` for a traced value in any position would replace that of Base for plain numbers.
Base.Math._hypot(values::Tuple{Traced{S},Traced{S},Traced{S},Vararg{Traced{S}}}) where {S<:Symbolic} = sqrt(sum(abs2, values))
Base.cbrt(a::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.sign(a.value) * casadi.power(casadi.abs(a.value), S(1 / 3)))
SpecialFunctions.erf(a::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.erf(a.value))
SpecialFunctions.erfinv(a::Traced{S}) where {S<:Symbolic} = Traced{S}(casadi.erfinv(a.value))
# CasADi has no complementary error function; `1 - erf` loses the relative accuracy of
# `erfc` where it is small (see the docstring of `Traced`).
SpecialFunctions.erfc(a::Traced{S}) where {S<:Symbolic} = Traced{S}(1.0 - casadi.erf(a.value))

# The factorizations of LinearAlgebra choose pivots by comparing values, which a trace
# cannot do; CasADi forms the determinant, the inverse and the solution from the graph.
function casadi_matrix(A::AbstractMatrix{Traced{S}}) where {S<:Symbolic}
    casadi.reshape(vertcat(S[x.value for x in vec(collect(A))]), size(A, 1), size(A, 2))
end
casadi_column(::Type{S}, b::AbstractVector) where {S<:Symbolic} = vertcat(S[convert(Traced{S}, x).value for x in collect(b)])
square_traced(A) = (@requires size(A, 1) == size(A, 2) "the matrix must be square; got the size $(size(A))"; A)

LinearAlgebra.det(A::AbstractMatrix{Traced{S}}) where {S<:Symbolic} = Traced{S}(casadi.det(casadi_matrix(square_traced(A))))
function traced_inverse(A::AbstractMatrix{Traced{S}}) where {S<:Symbolic}
    n = size(square_traced(A), 1)
    n == 1 && return fill(inv(only(A)), 1, 1)
    reshape(traced(casadi.reshape(casadi.inv(casadi_matrix(A)), n * n, 1)), n, n)
end
# LinearAlgebra has a method for strided matrices of any element type.
Base.inv(A::AbstractMatrix{Traced{S}}) where {S<:Symbolic} = traced_inverse(A)
Base.inv(A::StridedMatrix{Traced{S}}) where {S<:Symbolic} = traced_inverse(A)
function Base.:\(A::AbstractMatrix{Traced{S}}, b::AbstractVector{<:Real}) where {S<:Symbolic}
    @requires size(square_traced(A), 1) == length(b) "the matrix has $(size(A, 1)) rows and the vector $(length(b)) elements"
    length(b) == 1 && return [convert(Traced{S}, only(b)) / only(A)]     # see `inv` of a scalar
    traced(casadi.solve(casadi_matrix(A), casadi_column(S, b)))
end
# LinearAlgebra solves its structured matrices with methods of their own, which are as
# specific as the one above and so ambiguous with it; a structured matrix of traced values is
# solved as the matrix it stands for. Its storage is a `Matrix` or `Vector`, so that these
# methods meet no method of another package for a structured matrix of its own arrays.
for W in (:UpperTriangular, :LowerTriangular, :UnitUpperTriangular, :UnitLowerTriangular, :Symmetric, :Hermitian)
    @eval Base.:\(A::LinearAlgebra.$W{Traced{S},Matrix{Traced{S}}}, b::AbstractVector{<:Real}) where {S<:Symbolic} =
        Matrix(A) \ b
end
for W in (:Diagonal, :Bidiagonal, :Tridiagonal, :SymTridiagonal)
    @eval Base.:\(A::LinearAlgebra.$W{Traced{S},Vector{Traced{S}}}, b::AbstractVector{<:Real}) where {S<:Symbolic} =
        Matrix(A) \ b
end

"""
    ifelse(condition::Traced, a, b)

Return the traced selection: `a` where `condition` is not zero, else `b`. Both values stay
in the graph, as with CasADi `if_else`, and the derivative is that of the selected value.
A selected `-0.0` gives `0.0`.
"""
Base.ifelse(condition::Traced{S}, a::Real, b::Real) where {S<:Symbolic} =
    Traced{S}(casadi.if_else(condition.value, convert(Traced{S}, a).value, convert(Traced{S}, b).value))

# The norms of LinearAlgebra and StaticArrays compare values to avoid overflow, which a trace cannot do.
LinearAlgebra.norm(v::AbstractArray{<:Traced}) = sqrt(sum(abs2, v))
LinearAlgebra.norm(v::StaticArrays.StaticArray{<:Tuple,<:Traced}) = sqrt(sum(abs2, v))

"""
    traced(x::Union{SX,MX}) -> Vector{Traced}

Return the elements of the symbolic column vector `x` as a vector of
[`CasADiCodegen.Traced`](@ref Traced), the argument of a generic Julia function to trace.

# Examples
```julia
using CasADiCodegen, LinearAlgebra

acceleration(r, μ) = -μ * r / norm(r)^3          # generic Julia code
r = SX.sym("r", 3)
μ = 398600.4418
a = acceleration(CasADiCodegen.traced(r), μ)
f = CasadiFunction("a", [r], [CasADiCodegen.untraced(a)])
g, g! = build_function(f; expression = Val{false})
```
"""
function traced(x::S) where {S<:Symbolic}
    @requires size(x, 2) == 1 "traced takes a column vector; got a matrix of size $(size(x))"
    Traced{S}[Traced{S}(x[i]) for i in 1:size(x, 1)]
end

"""
    untraced(v) -> SX or MX

Return the CasADi expression of the traced value `v`, or, for a vector `v`, the column
vector of the expressions of its elements. A plain number in `v` becomes a constant.
"""
untraced(x::Traced) = x.value
function untraced(v::AbstractVector)
    S = mapreduce(x -> x isa Traced ? typeof(x.value) : Union{}, typejoin, v; init = Union{})
    @requires S === SX || S === MX "untraced needs a vector with traced values of one type, SX or MX; got the element types $(unique(typeof.(v)))"
    column = vertcat(S[convert(Traced{S}, x).value for x in collect(v)])
    @ensures size(column) == (length(v), 1) "untraced must give one element per element of the vector"
    column
end

"""
    traced_function(name, f, u0, p = nothing; inplace = true, time = true, symbolic = SX,
                    states = nothing, parameters = nothing) -> CasADiCodegen.Function

Trace the Julia function `f` of a SciML problem into the CasADi function `name(u, p, t)`,
or `name(u, p)` with `time = false`, whose result is the derivative or the residual.

`f` is `f(du, u, p, t)` in place, or `f(u, p, t)` out of place with `inplace = false`, and
without `t` when `time = false`. It must be generic Julia code, as for
[`traced`](@ref traced). It gets the state as an array of [`Traced`](@ref Traced) values
with the shape of `u0`, and the parameters in the container of `p` with traced elements:
`p` may be a number, an array of numbers, a tuple or a named tuple of numbers, or
`nothing` for a problem without parameters. In place, `du` starts at zero.

The arguments of the result are column vectors: `u` and `du` hold the elements in the
order of `vec(u0)`, and `p` those of `vec(p)`, or of the tuple, empty for `nothing`.
`states` and `parameters` name the scalar symbols of these elements, as vectors of
`Symbol` or `String`; they become the variable names of a SciML function made from the
result (see [`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function))).
By default the parameters of a named tuple have its keys as names, and the other
elements are `u_0`, `u_1`, ... and `p_0`, `p_1`, ...
`symbolic` is `SX` or `MX`. A method for a SciML problem comes with SciMLBase.jl.

# Examples
```julia
using CasADiCodegen
import SciMLBase

decay!(du, u, p, t) = (du .= -p.k .* u)
u0 = [1.0, 2.0]
f = CasADiCodegen.traced_function("decay", decay!, u0, (k = 0.5,); states = [:x, :y])
rhs = SciMLBase.ODEFunction(f)
tspan = (0.0, 1.0)
p = [0.5]
problem = SciMLBase.ODEProblem(rhs, u0, tspan, p)
```
"""
function traced_function(name::AbstractString, f, u0::AbstractArray{<:Real}, p = nothing;
                         inplace::Bool = true, time::Bool = true, symbolic::Type{<:Symbolic} = SX,
                         states::Union{Nothing,AbstractVector} = nothing, parameters::Union{Nothing,AbstractVector} = nothing)
    @requires p === nothing || p isa Real || p isa AbstractArray{<:Real} || p isa Tuple{Vararg{Real}} || p isa NamedTuple{<:Any,<:Tuple{Vararg{Real}}} "traced_function: the parameters must be a number, an array, a tuple or a named tuple of numbers, or nothing; got $(typeof(p))"
    S = symbolic
    T = Traced{S}
    parameters = parameters === nothing && p isa NamedTuple ? collect(keys(p)) : parameters
    u = named_symbol(S, "u", length(u0), states, "states")
    q = named_symbol(S, "p", p === nothing ? 0 : length(p), parameters, "parameters")
    t = S.sym("t")
    given = String[string(x) for x in [something(states, String[]); something(parameters, String[])]]
    @requires allunique(given) && "t" ∉ given "traced_function: the names of the states and the parameters must be distinct and not \"t\"; got $given"
    state = reshape(traced(u), size(u0))
    elements = traced(q)
    parameter_values = p === nothing ? nothing : p isa Real ? only(elements) : p isa Tuple ? Tuple(elements) :
                       p isa NamedTuple ? NamedTuple{keys(p)}(Tuple(elements)) : reshape(elements, size(p))
    rest = time ? (parameter_values, only(traced(t))) : (parameter_values,)
    value = if inplace
        du = fill(zero(T), size(u0))
        f(du, state, rest...)
        du
    else
        f(state, rest...)
    end
    @requires length(value) == length(u0) "traced_function: \"$name\" must give one element per element of the state, $(length(u0)); got $(length(value))"
    result = untraced(T[convert(T, v) for v in vec(collect(value))])
    Front.Function(String(name), time ? [u, q, t] : [u, q], [result], time ? ["u", "p", "t"] : ["u", "p"], ["f"])
end

"The column vector of `n` symbols: `S.sym(default, n)`, or one scalar symbol per name of `names`."
function named_symbol(::Type{S}, default::String, n::Int, names, kind::String) where {S<:Symbolic}
    names === nothing && return S.sym(default, n)
    @requires length(names) == n "traced_function: $kind needs $n names, one per element; got $(length(names))"
    n == 0 ? S.sym(default, 0) : vertcat(S[S.sym(string(x)) for x in names])
end

"""
    traced_problem(name, problem; symbolic = SX, states = nothing, parameters = nothing, options...)

Return a SciML problem of generated code for the function of `problem`, an `ODEProblem` or
a `NonlinearProblem`, traced into CasADi. The methods are in the extension for SciMLBase.jl.
"""
function traced_problem end
