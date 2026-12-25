# Equations for the derivatives of a solution x(t) of x' = f(x, p, t) by its initial state
# and by the parameters, integrated together with x.

"""
    check_differentiable(label, f, i; argument = ..., remedy = "")

Throw an `ArgumentError` if the options `is_diff_in` and `is_diff_out` of `f` disable the
derivatives of its first result by the argument `i`, which the message calls `argument`: by
default "the state" for 0 and "the parameters" for 1.
CasADi takes such a derivative as zero in the call of an MX function, without an error. The
message starts with `label` and ends with `remedy`. A result in whose graph the argument does
not occur has the derivative zero with the option too, so it is accepted. A function that `f`
calls disables a derivative in the same way when its own argument depends on the argument `i`.
"""
function check_differentiable(label, f::casadi.Function, i::Int; argument = i == 0 ? "the state" : "the parameters", remedy = "")
    @requires casadi.is_diff_in(f, i) || !occurs(f, i) "$label: the option `is_diff_in` of \"$(casadi.name(f))\" disables the derivatives by $argument$remedy"
    @requires casadi.is_diff_out(f, 0) "$label: the option `is_diff_out` of \"$(casadi.name(f))\" disables the derivatives of its first result$remedy"
    @requires !first(disabled_results(f, i)) "$label: the options `is_diff_in` and `is_diff_out` of a function that \"$(casadi.name(f))\" calls ($(disabled_callees(f))) disable the derivatives by $argument$remedy"
end

"""
    disabled_results(f, i) -> Vector{Bool}

For each result of `f`, whether it depends on the argument `i` through a function, `f` or one
that it calls, whose options disable that derivative.
"""
function disabled_results(f::casadi.Function, i::Int)
    # The scan of the graph is only for a function that has such an option or calls one that has it.
    any(has_disabled, (f, casadi.find_functions(f)...)) || return falses(casadi.n_out(f))
    arguments = [Known((k == i ? BitSet(1) : NO_INPUTS, 0x00)) for k in 0:casadi.n_in(f)-1]
    map(disabled, scan_function!(Switching[], f, arguments, Dict{Any,Any}()))
end

"Whether the options of `g` disable the derivatives by an argument or of a result."
has_disabled(g::casadi.Function) = !all(i -> casadi.is_diff_in(g, i), 0:casadi.n_in(g)-1) || !all(o -> casadi.is_diff_out(g, o), 0:casadi.n_out(g)-1)

"The names of the functions that `f` calls whose options disable a derivative."
disabled_callees(f::casadi.Function) = join(unique("\"$(casadi.name(g))\"" for g in casadi.find_functions(f) if has_disabled(g)), ", ")

"""
    occurs(f, i) -> Bool

Return whether the argument `i` of `f` occurs in the graph of its first result; always true
when `f` is not an SX or MX function, because its graph is not read. `casadi.depends_on` does
not answer this question: it takes a call whose derivatives are disabled as independent.
"""
function occurs(f::casadi.Function, i::Int)
    if casadi.is_a(f, "SXFunction")
        arguments = SX[x for x in casadi.sx_in(f)]
        result = first(casadi.call(f, arguments, true, false))
    elseif casadi.is_a(f, "MXFunction")
        arguments = MX[x for x in casadi.mx_in(f)]
        result = first(defining_outputs(f))
    else
        return true
    end
    found = typeof(result)[x for x in casadi.symvar(result)]
    !isempty(found) && casadi.depends_on(reduce(vcat, found), arguments[i+1])
end

"""
    Variational

The variational equations of a differential equation; `variational` makes one.

# Fields
- `f`: the right side of the equations, a `CasADiCodegen.Function` with the arguments of
  the original function, whose state is now the vector `z` of `variational_state`.
- `states`, `parameters`: the ranges of the columns of `stm`, and of the rows and columns
  of `stt`, that belong to the initial state and to the parameters; `parameters` is empty
  if they are not included.
- `order`: the largest order of the derivatives, 1 or 2.
"""
struct Variational
    f::casadi.Function
    states::UnitRange{Int}
    parameters::UnitRange{Int}
    order::Int
end
# One object for `variational_parts.(v, solution.u)`.
Base.broadcastable(v::Variational) = Ref(v)
directions(v::Variational) = length(v.states) + length(v.parameters)
Base.show(io::IO, v::Variational) =
    print(io, "the variational equations of order ", v.order, " \"", casadi.name(v.f), "\": ", length(v.states), " states, ",
          length(v.parameters), " parameters, ", state_length(v), " equations")

"The pairs `(j, k)`, `j <= k`, of the directions, in the order of the stored second derivatives."
direction_pairs(m::Int) = [(j, k) for j in 1:m for k in j:m]
state_length(n::Int, m::Int, order::Int) = n * (1 + m + (order == 2 ? m * (m + 1) ÷ 2 : 0))
state_length(v::Variational) = state_length(length(v.states), directions(v), v.order)

"""
    variational(f::CasADiCodegen.Function; order = 1, parameters = false) -> Variational

Return the equations of the derivatives of the solution of `x' = f(x, p, t)` by its
initial state, together with those of `x`. `f` has the arguments `(x)`, `(x, p)` or
`(x, p, t)` and one result, the derivative of the state.

- With `order = 1` they are the equations of the state-transition matrix `Φ`, the part
  `stm` with `stm[i, j] = ∂x[i] / ∂x₀[j]`: `Φ' = A Φ` with `A = ∂f/∂x`.
- With `order = 2` they add the second-order state-transition tensor `Ψ`, the part `stt`
  with `stt[i, j, k] = ∂²x[i] / ∂x₀[j] ∂x₀[k]`: `Ψ' = A Ψ + f_xx[Φ, Φ]`. Only the entries with
  `j <= k` are integrated, since the tensor is symmetric in `j` and `k`.
- With `parameters = true` the parameters follow the states as directions: `stm` has a
  column, and `stt` a row and a column, for each element of `p`.

`SciMLBase.ODEProblem(v, x0, tspan, p)` makes a problem of the result `v`, and
[`variational_parts`](@ref) takes `x`, `stm` and `stt` from one state of its solution, such
as `solution.u[end]` or `solution(t)`. For other solvers, the field `f` is a function for
[`build_function`](@ref) or [`generate_julia`](@ref), and
[`variational_state`](@ref) makes its initial state.

The equations hold where `f` is twice differentiable along the solution. They do not have
the jumps of the derivatives at an event or at a switch of `f`.

Throws an `ArgumentError` if `f` has another number of arguments or results, if its state
or parameters are not a dense vector, if the state is empty, if the time does not have one
element, if the result does not have the size of the state, if `order` is not 1 or 2, if
`parameters = true` for a function without parameters, or if the CasADi options
`is_diff_in` and `is_diff_out` of `f`, or of a function that it calls, disable a derivative
that the equations need.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x, p = SX.sym("x"), SX.sym("p");

julia> v = variational(CasadiFunction("f", [x, p], [p * x^2]); order = 2)
the variational equations of order 2 "f_variational": 1 states, 0 parameters, 3 equations

julia> z = CasADiCodegen.variational_state(v, [0.5])
3-element Vector{Float64}:
 0.5
 1.0
 0.0

julia> v.f(z, 3.0)
DM([0.75, 3, 6])
```
"""
function variational(f::casadi.Function; order::Integer = 1, parameters::Bool = false)
    name, inputs = casadi.name(f), casadi.n_in(f)
    isvector(sp) = casadi.is_dense(sp) && casadi.size2(sp) == 1
    @requires 1 <= inputs <= 3 && casadi.n_out(f) == 1 "$name: the variational equations need a function (x), (x, p) or (x, p, t) with one result"
    @requires order in (1, 2) "`order` must be 1 or 2; got $order"
    @requires !parameters || inputs >= 2 "$name: `parameters = true` needs a function with a parameter argument"
    @requires all(i -> isvector(casadi.sparsity_in(f, i)), 0:min(inputs, 2)-1) "$name: the state and the parameters must be dense vectors"
    @requires inputs < 3 || (isvector(casadi.sparsity_in(f, 2)) && casadi.numel_in(f, 2) == 1) "$name: the time must have one element"
    n = casadi.size1_in(f, 0)
    @requires n >= 1 "$name: the state must have at least one element"
    @requires (casadi.size1_out(f, 0), casadi.size2_out(f, 0)) == (n, 1) "$name: the result must have the $n elements of the state"
    check_differentiable(name, f, 0)
    parameters && check_differentiable(name, f, 1)

    # SX symbols for an SX function, so that its call gives expressions and not a call node.
    T = casadi.is_a(f, "SXFunction") ? SX : MX
    arguments = T[T.sym(casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:inputs-1]
    x, varied = arguments[1], arguments[1:(parameters ? 2 : 1)]
    value = Front.densify(f(arguments...))
    m = sum(casadi.size1, varied)
    Φ = T.sym("Phi", n, m)
    # The changes of the varied arguments per direction: those of the state are Φ, those of the parameters are constant.
    change = parameters ? (Φ, T(casadi.DM([i + n == j ? 1.0 : 0.0 for i in 1:m-n, j in 1:m]))) : (Φ,)
    along(e, columns) = sum(casadi.jtimes(e, a, c[:, columns]) for (a, c) in zip(varied, change))
    first_order = along(value, 1:m)
    states, results = T[x, casadi.vec(Φ)], T[value, casadi.vec(first_order)]
    if order == 2
        Ψ = T.sym("Psi", n, m * (m + 1) ÷ 2)
        curvature = T[along(along(value, j:j), j:m) for j in 1:m]
        push!(states, casadi.vec(Ψ))
        push!(results, casadi.vec(casadi.jtimes(value, x, Ψ) + reduce(hcat, curvature)))
    end
    rest = arguments[2:end]
    right = casadi.cse(Front.densify(reduce(vcat, results)))
    given = [casadi.name_in(f, i) for i in 1:inputs-1]
    free(s) = s in given ? free(s * "_v") : s
    names, result = String[free("z"); given], [free("dz")]
    label = derived_name(name, "_variational")
    made = if T === SX
        casadi.Function(label, T[reduce(vcat, states), rest...], T[right], names, result)
    else
        # An argument must be one symbol, so the parts of `z` go to a function of the separate symbols.
        z = T.sym("z", state_length(n, m, Int(order)))
        ends = cumsum(casadi.numel.(states))
        parts = T[casadi.reshape(z[(e - casadi.numel(s) + 1):e], casadi.size1(s), casadi.size2(s)) for (s, e) in zip(states, ends)]
        casadi.Function(label, T[z, rest...], T[only(casadi.substitute(T[right], states, parts))], names, result)
    end
    Variational(made, 1:n, n+1:m, order)
end

"""
    variational_state(v::Variational, x0) -> Vector

Return the initial state `z` of the equations `v` for the initial state `x0` of the
original equation: `x0`, then the columns of `stm`, which is the identity for the states and
zero for the parameters, then `stt = 0` as one column of length `n` per pair `(j, k)`, in the
order `(1, 1), (1, 2), ..., (1, m), (2, 2), ...`.
"""
function variational_state(v::Variational, x0::AbstractVector)
    @requires length(x0) == length(v.states) "the initial state must have $(length(v.states)) elements; got $(length(x0))"
    z = zeros(float(eltype(x0)), state_length(v))
    copyto!(z, x0)
    for j in v.states
        z[length(v.states) * j + j] = 1
    end
    z
end

"""
    variational_parts(v::Variational, z) -> (; x, stm) or (; x, stm, stt)

Return the parts of one state `z` of the equations `v` as new arrays: the state `x`, a
vector of `n` elements; the state-transition matrix `stm` of size `(n, m)`, with a column
per direction; and for `order = 2` the state-transition tensor `stt` of size `(n, m, m)`,
with both of each pair of equal entries. `v.states` and `v.parameters` are the ranges of the
directions: `stm[:, v.states]` holds the derivatives by the initial state, and
`stm[:, v.parameters]` those by the parameters. For the saved states of a solution, call
`variational_parts.(v, solution.u)`.
"""
function variational_parts(v::Variational, z::AbstractVector{<:Number})
    Base.require_one_based_indexing(z)
    n, m = length(v.states), directions(v)
    @requires length(z) == state_length(v) "the state must have $(state_length(v)) elements; got $(length(z))"
    x, stm = z[1:n], reshape(z[n+1:n+n*m], n, m)
    v.order == 1 && return (; x, stm)
    stt = similar(z, n, m, m)
    for (c, (j, k)) in enumerate(direction_pairs(m)), i in 1:n
        stt[i, j, k] = stt[i, k, j] = z[n * (m + c) + i]
    end
    (; x, stm, stt)
end
