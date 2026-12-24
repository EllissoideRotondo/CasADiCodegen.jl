module CasADiCodegenBifurcationKitExt

import BifurcationKit
import CasADiCodegen
import SciMLBase
using CasADiCodegen.Codegen: @requires, @ensures

const casadi = CasADiCodegen.casadi
import SymbolicIndexingInterface as SII

"The extension for SciMLBase.jl, whose `NonlinearFunction` and names this extension builds on."
sciml() = Base.get_extension(CasADiCodegen, :CasADiCodegenSciMLBaseExt)

"""
    Residual(f, n, by_parameter)

The in-place residual `f(out, u, p)` of a `NonlinearFunction`, as BifurcationKit.jl calls it:
in place it returns `out`, and out of place `(u, p)` it returns a new vector of the element
type of `u` and `p`. `by_parameter(k)` returns the generated derivatives `R01` and `R11` by the
parameter `k`; it is `nothing` for a problem without them.
"""
struct Residual{F,D}
    f::F
    n::Int
    by_parameter::D
end
(r::Residual)(out, u, p) = (r.f(out, u, p); out)
(r::Residual)(u, p) = r(zeros(promote_type(Float64, eltype(u), eltype(p)), r.n), u, p)
SciMLBase.numargs(::Residual) = [3, 2]

"""
    Derivative(g!, n)

The generated in-place function `g!((out,), (u, p, directions...))` of a derivative of the
residual, multilinear in the `directions`, called as `(u, p, directions...)`: it returns a
new vector of length `n`. Complex directions, which BifurcationKit.jl passes for the normal
form of a Hopf point, give the sum over the real and imaginary parts of each direction, each
imaginary part with a factor `im`.
"""
struct Derivative{G}
    g!::G
    n::Int
end
(d::Derivative)(u, p, directions...) = evaluate(d, u, p, directions)
function evaluate(d::Derivative, u, p, directions::Tuple{Vararg{AbstractArray{<:Real}}})
    out = zeros(promote_type(Float64, eltype(u), eltype(p), map(eltype, directions)...), d.n)
    d.g!((out,), (u, p, directions...))
    out
end
function evaluate(d::Derivative, u, p, directions::Tuple)
    k = length(directions)
    parts(mask) = ntuple(i -> (mask >> (i - 1)) & 1 == 1 ? imag.(directions[i]) : real.(directions[i]), k)
    total = sum(mask -> im^count_ones(mask) .* evaluate(d, u, p, parts(mask)), 0:(2^k - 1))
    @ensures length(total) == d.n "Derivative: the result has $(length(total)) elements, not $(d.n)"
    total
end

"""
    Record{N}(getters, p, k)

The `record_from_solution(u, q; iter, k...)` of a bifurcation problem: the named tuple of the
values `getter(u, p)` under the names `N`. BifurcationKit.jl passes the value `q` of the
continued parameter, which becomes element `k` of the parameters of the problem of `iter`, or
of `p` without `iter`; a vector `q` holds all the parameters. On a curve of bifurcation points,
where two parameters change, the parameters come from the `state` of the continuation.
"""
struct Record{N,G}
    getters::G
    p::Vector{Float64}
    k::Int
end
Record{N}(getters, p, k) where {N} = Record{N,typeof(getters)}(getters, p, k)
function (r::Record{N})(u, q; iter = nothing, state = nothing, k...) where {N}
    p = q isa AbstractVector ? q :
        two_parameters(iter, state) ? BifurcationKit.getparams(iter, state) : parameters(r, iter, q)
    NamedTuple{N}(map(g -> g(u, p), r.getters))
end
two_parameters(iter, state) = state !== nothing && iter !== nothing &&
                              BifurcationKit.getprob(iter) isa BifurcationKit.AbstractMABifurcationProblem
function parameters(r::Record, iter, q::Number)
    given = iter === nothing ? r.p : BifurcationKit.getparams(BifurcationKit.getprob(iter))
    p = given isa AbstractVector{<:Real} && length(given) == length(r.p) ? collect(promote_type(eltype(given), typeof(q)), given) : collect(promote_type(Float64, typeof(q)), r.p)
    p[r.k] = q
    p
end

"""
    reader(sys, name) -> (u, p) -> value

Return the function of the state, the parameter or the observed variable `name` of the
names `sys` of a `NonlinearFunction`.
"""
function reader(sys, name::Symbol)
    SII.is_variable(sys, name) && return (i = SII.variable_index(sys, name); (u, p) -> u[i])
    SII.is_parameter(sys, name) && return (i = SII.parameter_index(sys, name); (u, p) -> p[i])
    SII.is_observed(sys, name) && return SII.observed(sys, name)
    throw(ArgumentError("BifurcationProblem: $name is neither a state, a parameter nor a further result of the function"))
end

"""
    values_by_name(kind, given, n, index) -> Vector{Float64}

Return the vector of `n` values of `given`: a vector as it is, or pairs of a name and a value,
which `index(name)` places, and which must give one value to each element.
"""
values_by_name(kind, given::AbstractVector{<:Real}, n, index) = (@requires length(given) == n "BifurcationProblem: $kind has $(length(given)) values for $n elements"; collect(float.(given)))
function values_by_name(kind, given, n, index)
    @requires all(pair -> pair isa Pair, given) "BifurcationProblem: $kind must be a vector of values or of pairs `name => value`"
    values, seen = fill(NaN, n), falses(n)
    for (name, value) in given
        place = index(name)
        @requires !seen[place] "BifurcationProblem: $kind gives two values to the element $place"
        seen[place] = true
        values[place] = value
    end
    @requires all(seen) "BifurcationProblem: $kind gives no value to the elements $(findall(!, seen))"
    values
end

"""
    autonomous(f) -> CasADiCodegen.Function

Return `f(u, p)` itself, or for `f(u, p, t)` the function of `u` and `p` alone with the
results of `f`, which must not depend on the time.
"""
function autonomous(f::CasADiCodegen.Function)
    casadi.n_in(f) == 3 || return f
    sx = casadi.is_a(f, "SXFunction")
    inputs = [sx ? casadi.sx_in(f, i) : casadi.mx_in(f, i) for i in 0:2]
    results = casadi.n_out(f) == 1 ? [f(inputs...)] : collect(f(inputs...))
    @requires !casadi.depends_on(results[1], inputs[3]) "BifurcationProblem: the steady states of \"$(casadi.name(f))\" need a first result that does not depend on the time"
    CasADiCodegen.Function(casadi.name(f), inputs[1:2], results, [casadi.name_in(f, i) for i in 0:1], [casadi.name_out(f, o) for o in 0:casadi.n_out(f)-1])
end

"""
    BifurcationKit.BifurcationProblem(f::CasADiCodegen.Function, u0, p, parameter;
                                      record_from_solution = nothing, jac = true, jet = true,
                                      chunk_size = nothing, split_above = nothing,
                                      optlevel = nothing, expand = true, cache = false, options...)

Make a bifurcation problem for the steady states `f(u, p) = 0` of the CasADi function `f`,
continued in the parameter `parameter`. It holds generated code for the residual, its
Jacobian (`jac`) and, with `jet`, the higher derivatives that BifurcationKit.jl uses.

`f` takes the state and the parameters, and its first result is the residual, a column
vector of the size of the state. `f(u, p, t)` also works if the residual does not depend
on `t`, such as the right side of an `ODEFunction`. States and parameters are named after
the scalar symbols of `f`, as for `SciMLBase.NonlinearFunction`. Further results of `f`
are observed variables, each named after its result.

`u0`, a guess of a steady state, and `p`, the parameter values, are vectors in the order of
the symbols of `f`, or vectors of pairs `name => value` that give a value to each element.
`parameter` is the name of a scalar parameter, such as `:μ`, or its place in `p`, from 1.

`record_from_solution` sets what the branch records at each point: a name, or a vector or
tuple of names, of states, parameters and observed variables, recorded as a named tuple;
a function `(u, p; k...) -> value`; or `nothing` for the BifurcationKit.jl default, the
norm of the state.

`jac = false` leaves the Jacobian to automatic differentiation by BifurcationKit.jl. `jet`
adds the Jacobian-vector product (`jvp`), the second and third derivatives by the state in
given directions (`d2F`, `d3F`), and the derivatives by the continued parameter (`R01`,
`R11`), which the normal forms at branch points and Hopf points need. A change of the continued
parameter with `BifurcationKit.re_make` generates the last two again. With `jet = false`,
BifurcationKit.jl computes them by automatic differentiation of the generated residual,
and `R11` by finite differences.

`chunk_size`, `split_above`, `optlevel`, `expand` and `cache` go to
[`build_function`](@ref CasADiCodegen.build_function), and the other `options` to
`BifurcationKit.BifurcationProblem`.

Throws an `ArgumentError` if the CasADi options `is_diff_in` and `is_diff_out` of `f`
disable a derivative that `jac` or `jet` asks for.

# Examples
```julia
x, μ = SX.sym("x"), SX.sym("μ")
f = CasadiFunction("f", [x, μ], [μ * x - x^3])
u0 = [:x => 0.0]
params = [:μ => -1.0]
problem = BifurcationKit.BifurcationProblem(f, u0, params, :μ; record_from_solution = :x)
```
"""
function BifurcationKit.BifurcationProblem(f::CasADiCodegen.Function, u0, p, parameter::Union{Symbol,Integer};
                                           record_from_solution = nothing, jac::Bool = true, jet::Bool = true,
                                           chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true,
                                           cache = false, options...)
    S = sciml()
    @requires S !== nothing "BifurcationProblem: the extension for SciMLBase.jl is not loaded"
    @requires 2 <= casadi.n_in(f) <= 3 "BifurcationProblem: the function \"$(casadi.name(f))\" must have the arguments (u, p) or (u, p, t)"
    S.check_derivatives("BifurcationProblem", f, 0; jac, jet)
    S.check_derivatives("BifurcationProblem", f, 1; jet)
    g = autonomous(f)
    codegen = S.codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments, value, _ = S.vector_field("BifurcationProblem", g, 2)
    n, m = casadi.numel(arguments[1]), casadi.numel(arguments[2])
    nf = SciMLBase.NonlinearFunction(g; jac, codegen...)
    sys = nf.sys
    named(name) = (@requires sys !== nothing && !isempty(SII.all_symbols(sys)) "BifurcationProblem: the name $name needs distinct names for the symbols of the arguments of \"$(casadi.name(f))\""; true)
    state_index(name) = (named(name); @requires SII.is_variable(sys, name) "BifurcationProblem: $name is not a state"; SII.variable_index(sys, name))
    parameter_index(name) = (named(name); @requires SII.is_parameter(sys, name) "BifurcationProblem: $name is not a parameter"; SII.parameter_index(sys, name))
    x0 = values_by_name("u0", u0, n, i -> state_index(i))
    p0 = values_by_name("p", p, m, i -> parameter_index(i))
    k = parameter isa Integer ? Int(parameter) : parameter_index(parameter)
    @requires k isa Int && 1 <= k <= m "BifurcationProblem: the continued parameter must be one scalar parameter, not $parameter"
    record = record_from_solution === nothing ? (;) :
             record_from_solution isa Union{Symbol,AbstractVector{Symbol},Tuple{Vararg{Symbol}}} ?
                 (; record_from_solution = recorded(sys, Tuple(record_from_solution isa Symbol ? (record_from_solution,) : record_from_solution), named, p0, k)) :
             (; record_from_solution)
    by_parameter = jet ? ParameterDerivatives(S, arguments, value, codegen) : nothing
    derivatives = jet ? (; state_derivatives(S, arguments, value, codegen)..., by_parameter(k)...) : (;)
    jacobian = jac ? (; J = nf.jac, J! = nf.jac) : (;)
    problem = BifurcationKit.BifurcationProblem(Residual(nf.f, n, by_parameter), x0, p0, k; inplace = true, jacobian..., derivatives..., record..., options...)
    @ensures BifurcationKit.getparam(problem) == p0[k] "BifurcationProblem: the continued parameter is not element $k of the parameters"
    problem
end

"The `Record` of the `names` of `sys`, after `named(name)` has checked that `sys` has names."
recorded(sys, names::Tuple, named, p, k) = Record{names}(map(name -> (named(name); reader(sys, name)), names), p, k)

"A problem of this extension, whose residual can give the derivatives by another parameter."
const GeneratedProblem = BifurcationKit.BifurcationProblem{<:BifurcationKit.BifFunction{<:Any,<:Residual}}

# The derivatives by the continued parameter and the record belong to one parameter, so they change with it.
function BifurcationKit.re_make(problem::GeneratedProblem; options...)
    changed = invoke(BifurcationKit.re_make, Tuple{BifurcationKit.AbstractBifurcationProblem}, problem; options...)
    lens = BifurcationKit.getlens(changed)
    lens == BifurcationKit.getlens(problem) && return changed
    k = parameter_place(lens, length(BifurcationKit.getparams(changed)))
    record = changed.recordFromSolution
    record isa Record && (changed = BifurcationKit.setproperties(changed; recordFromSolution = at_parameter(record, k)))
    by_parameter, jet = changed.VF.F!.by_parameter, changed.VF.jet
    by_parameter === nothing && return changed
    # A derivative that the caller gave stays.
    generated = NamedTuple(name => d for (name, d) in pairs(by_parameter(k)) if getproperty(jet, name) isa Derivative)
    VF = BifurcationKit.setproperties(changed.VF; jet = BifurcationKit.setproperties(jet, generated))
    BifurcationKit.setproperties(changed; VF)
end
at_parameter(r::Record{N}, k) where {N} = Record{N}(r.getters, r.p, k)

"Return the place of the one element that `lens` selects in a vector of `m` parameters."
function parameter_place(lens, m::Int)
    places = findall(isone, BifurcationKit.set(zeros(m), lens, 1.0))
    @requires length(places) == 1 "BifurcationProblem: the continued parameter must be one element of the parameters, not $lens"
    only(places)
end

"""
    state_derivatives(S, arguments, value, codegen) -> NamedTuple

Return the generated derivatives of the residual `value` of the symbols `arguments` (state
and parameters) by the state as keywords of `BifurcationKit.BifurcationProblem`: `jvp`, `d2F`
and `d3F`.
"""
function state_derivatives(S, arguments, value, codegen)
    x, _ = arguments
    dx = directions(x, 3)
    first = casadi.jtimes(value, x, dx[1])
    second = casadi.jtimes(first, x, dx[2])
    third = casadi.jtimes(second, x, dx[3])
    (; jvp = generated(S, "jvp", [arguments; dx[1:1]], first, codegen),
       d2F = generated(S, "d2F", [arguments; dx[1:2]], second, codegen),
       d3F = generated(S, "d3F", [arguments; dx], third, codegen))
end

"The generated derivatives `R01` and `R11` of `value` by the parameter `k`, the second also by the state in a given direction."
function parameter_derivatives(S, arguments, value, k::Int, codegen)
    x, p = arguments
    dx = directions(x, 1)
    by_parameter = CasADiCodegen.densify(CasADiCodegen.jacobian(value, p)[:, k])
    (; R01 = generated(S, "R01", arguments, by_parameter, codegen),
       R11 = generated(S, "R11", [arguments; dx], casadi.jtimes(by_parameter, x, dx[1]), codegen))
end

"""
    ParameterDerivatives(S, arguments, value, codegen)

The function `k -> parameter_derivatives(S, arguments, value, k, codegen)`. A copy of a problem
shares it: it does not change, and a module and a CasADi expression have no copy. With
`bothside`, BifurcationKit.jl copies the problem with `deepcopy`.
"""
struct ParameterDerivatives{A,V,C}
    S::Module
    arguments::A
    value::V
    codegen::C
end
(d::ParameterDerivatives)(k::Int) = parameter_derivatives(d.S, d.arguments, d.value, k, d.codegen)
Base.deepcopy_internal(d::ParameterDerivatives, ::IdDict) = d

directions(x, count) = [typeof(x).sym("d$i", casadi.numel(x)) for i in 1:count]
generated(S, name, inputs, expression, codegen) =
    Derivative(S.inplace_form("bifurcation_" * name, inputs, CasADiCodegen.densify(expression); codegen...), casadi.numel(inputs[1]))

end # module CasADiCodegenBifurcationKitExt
