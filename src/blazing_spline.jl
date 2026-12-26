# The cubic B-spline `blazing_spline` of CasADi, in one to five dimensions. CasADi has
# only C code for it, so it cannot evaluate the function itself. Generated code calls the
# object below, which gives the value, the gradient and the Hessian in one pass.

"""
    BlazingSpline{N,D}(name, knots, offsets, lookup)

The function `name` of the class `BlazingSplineFunction` of CasADi, as the Julia function that
generated code calls: a cubic B-spline of `N` variables, with its derivatives up to the order
`D`, which is at most 2.

`knots` holds the knots of all dimensions, those of dimension `d` after the element
`offsets[d]`, or it is the position of the argument that holds them. `lookup[d]` is the lookup
mode of dimension `d` (see the helper `low`).

A call takes the point, the coefficients and the other arguments of the CasADi function. It
returns a tuple with the nonzeros of each result, and allocates no memory. The arguments that
CasADi computes from the others, the inverse knot spans and the coefficients of the
derivatives, are not read.

The basis is that of `casadi_nd_boor_eval`: the spline is zero outside its knots. At a knot,
the value is the limit from the right, and at the last knot from the left. The C code of CasADi
can give zero at an inner knot that occurs several times, and gives another value at the second
knot when the first knot occurs fewer than four times. A dimension has 8 knots or more. Dual
numbers have true derivatives by the coefficients and by the knots, which CasADi does not
differentiate.
"""
struct BlazingSpline{N,D,K<:Union{Int,Vector{Float64}}}
    name::String
    knots::K
    offsets::Vector{Int}
    lookup::Vector{Int}
    function BlazingSpline{N,D}(name, knots::K, offsets, lookup) where {N,D,K<:Union{Int,Vector{Float64}}}
        @requires 0 <= D <= 2 && length(offsets) == N + 1 && length(lookup) == N "the tables of the spline \"$name\" do not agree with its $N dimensions and the derivative order $D"
        @requires all(>=(8), diff(offsets)) "the spline \"$name\" needs at least 8 knots in each dimension, which give four basis functions; got $(join(diff(offsets), ", "))"
        new{N,D,K}(name, knots, offsets, lookup)
    end
end

spline_knots(s::BlazingSpline{N,D,Vector{Float64}}, arguments) where {N,D} = s.knots
spline_knots(s::BlazingSpline{N,D,Int}, arguments) where {N,D} = arguments[s.knots]

function (s::BlazingSpline{N,D})(arguments::Vararg{Any,M}) where {N,D,M}
    x, c, t = arguments[1], arguments[2], spline_knots(s, arguments)
    spans = ntuple(Val(N)) do d
        @inbounds cubic_basis(t, s.offsets[d], s.offsets[d+1] - s.offsets[d], x[d], s.lookup[d], Val(D))
    end
    steps = Base.front(cumprod((1, ntuple(d -> (@inbounds s.offsets[d+1] - s.offsets[d] - 4), Val(N))...)))
    first_coefficient = sum(ntuple(d -> spans[d][1] * steps[d], Val(N)))
    spline_results(spline_sum(c, first_coefficient, steps, map(last, spans)))
end

"""
    cubic_basis(t, base, n, x, mode, Val(D)) -> (start, basis)

Return the four cubic basis functions at `x` that can be other than zero, on the `n` knots
after `t[base]`, and the number of basis functions before them. `basis[k+1]` has their
derivatives of order `k`, for `k` from 0 to `D`.
"""
@inline function cubic_basis(t, base, n, x, mode, ::Val{D}) where {D}
    place = Helpers.low(t, base + 3, n - 6, x, mode)
    start = min(place, n - 8)
    k = ntuple(i -> (@inbounds t[base+start+i]), Val(8))
    at, first_knot, last_knot = Helpers.primal(x), Helpers.primal(t[base+1]), Helpers.primal(t[base+n])
    left, right = Helpers.primal(t[base+place+3]), Helpers.primal(t[base+place+4])
    T = float(promote_type(typeof(x), eltype(t)))
    o, z = one(T), zero(T)
    constant = !(first_knot <= at <= last_knot) ? (z, z, z, z) :
               at != last_knot && right == at && left < at ? (z, z, o, z) : (z, z, z, o)
    linear = raise(constant, k, x, Val(1))
    quadratic = raise(linear, k, x, Val(2))
    cubic = raise(quadratic, k, x, Val(3))
    D == 0 && return start, (cubic,)
    slope = lower(quadratic, k, Val(3))
    D == 1 && return start, (cubic, slope)
    start, (cubic, slope, lower(lower(linear, k, Val(2)), k, Val(3)))
end

# A quotient by a knot span; the basis function on an empty span is zero.
@inline span_ratio(a, b) = iszero(Helpers.primal(b)) ? zero(a / one(b)) : a / b

"The basis functions of degree `P` at `x` from those of degree `P - 1`, with the recurrence of de Boor on the knots `k`."
@inline raise(b::NTuple{4}, k, x, ::Val{P}) where {P} = ntuple(Val(4)) do i
    own = span_ratio((x - k[i]) * b[i], k[i+P] - k[i])
    i == 4 ? own : own + span_ratio((k[i+P+1] - x) * b[i+1], k[i+P+1] - k[i+1])
end

"The derivatives of the basis functions of degree `P` from the values, or the derivatives, `b` of those of degree `P - 1`."
@inline function lower(b::NTuple{4}, k, ::Val{P}) where {P}
    scaled = ntuple(i -> span_ratio(P * b[i+1], k[i+1+P] - k[i+1]), Val(3))
    (-scaled[1], scaled[1] - scaled[2], scaled[2] - scaled[3], scaled[3])
end

"""
    spline_sum(c, at, steps, bases) -> (value, gradient, Hessian)

Return the sum of the coefficients `c` after `c[at]` times the basis functions `bases` of the
dimensions, and its derivatives. `steps[d]` is the step in `c` along dimension `d`. The Hessian
has the columns of the upper triangle, one after another. The parts beyond the order of the
derivatives in `bases` are empty.
"""
@inline spline_sum(c, at, ::Tuple{}, ::Tuple{}) = ((@inbounds c[at+1]), (), ())
@inline function spline_sum(c, at, steps::NTuple{N,Int}, bases::NTuple{N,Any}) where {N}
    inner = ntuple(i -> spline_sum(c, at + (i - 1) * steps[N], Base.front(steps), Base.front(bases)), Val(4))
    along(inner, bases[N])
end

"The sums of `inner`, the four sums over the lower dimensions, times the basis functions of the next dimension."
@inline function along(inner::NTuple{4,Any}, basis::NTuple{1,Any})
    (weighted(basis[1], map(first, inner)), (), ())
end
@inline function along(inner::NTuple{4,Any}, basis::NTuple{2,Any})
    values, slopes = map(first, inner), map(r -> r[2], inner)
    (weighted(basis[1], values), (weighted_each(basis[1], slopes)..., weighted(basis[2], values)), ())
end
@inline function along(inner::NTuple{4,Any}, basis::NTuple{3,Any})
    values, slopes, curvatures = map(first, inner), map(r -> r[2], inner), map(last, inner)
    (weighted(basis[1], values), (weighted_each(basis[1], slopes)..., weighted(basis[2], values)),
     (weighted_each(basis[1], curvatures)..., weighted_each(basis[2], slopes)..., weighted(basis[3], values)))
end
@inline weighted(b::NTuple{4,Any}, v::NTuple{4,Any}) = b[1] * v[1] + b[2] * v[2] + b[3] * v[3] + b[4] * v[4]
@inline weighted_each(b, v::NTuple{4,NTuple{K,Any}}) where {K} = ntuple(j -> weighted(b, (v[1][j], v[2][j], v[3][j], v[4][j])), Val(K))

# The nonzeros of the results of the CasADi function: the value, the row of the gradient, the full Hessian.
@inline spline_results((value, _, _)::Tuple{Any,Tuple{},Tuple{}}) = ((value,),)
@inline spline_results((value, slope, _)::Tuple{Any,Tuple{Any,Vararg},Tuple{}}) = ((value,), slope)
@inline function spline_results((value, slope, curvature)::Tuple{Any,NTuple{N,Any},Tuple{Any,Vararg}}) where {N}
    full = ntuple(Val(N * N)) do k
        column, row = fldmod1(k, N)
        i, j = minmax(row, column)
        curvature[j*(j-1)÷2+i]
    end
    ((value,), slope, full)
end

"""
    blazing_spline_data(f) -> (knots, offsets, lookup)

Return the tables of the CasADi function `f` of the class `BlazingSplineFunction`, read from
the C code that CasADi generates for it. `knots` is the position of an argument when the knots
are not fixed.
"""
function blazing_spline_data(f::casadi.Function)
    source = c_source(f)
    n = casadi.nnz_in(f, 0)
    a = c_call(source, "blazing_$(n)d_boor_eval")
    @requires a !== nothing "the C code of CasADi has no cubic spline for function \"$(casadi.name(f))\""
    argument = match(r"^arg\[(\d+)\]$", a[4])
    knots = argument === nothing ? source.reals[a[4]] : parse(Int, argument[1]) + 1
    (; knots, offsets = source.ints[a[6]][1:n+1], lookup = source.ints[a[11]][1:n])
end

function blazing_spline_call(f::casadi.Function)
    data = blazing_spline_data(f)
    nnz_in, nnz_out = [casadi.nnz_in(f, i) for i in 0:casadi.n_in(f)-1], [casadi.nnz_out(f, o) for o in 0:casadi.n_out(f)-1]
    call = BlazingSpline{length(data.lookup),length(nnz_out) - 1}(casadi.name(f), data.knots, data.offsets, data.lookup)
    JuliaCall(casadi.name(f), call, length(nnz_in), Tuple{Vararg{Int}}[(n,) for n in nnz_in], Tuple{Vararg{Int}}[(n,) for n in nnz_out], nnz_in, nnz_out)
end

"""
    blazing_spline_kind(f) -> :jump, :kink or nothing

The switch at the inner knots of the highest derivative that the spline `f` returns (see
`spline_kind`). Knots that are an argument are taken as distinct.
"""
function blazing_spline_kind(f::casadi.Function)
    data = blazing_spline_data(f)
    repeats = data.knots isa Int ? [1] : map(1:length(data.lookup)) do d
        knots = data.knots[data.offsets[d]+1:data.offsets[d+1]]
        inside = filter(t -> knots[4] < t < knots[end-3], knots)
        maximum(t -> count(==(t), inside), inside; init = 0)
    end
    maximum(repeats) == 0 && return nothing
    smoothness = 4 - casadi.n_out(f) - maximum(repeats)
    smoothness < 0 ? :jump : smoothness == 0 ? :kink : nothing
end
