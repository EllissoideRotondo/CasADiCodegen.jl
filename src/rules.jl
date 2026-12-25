# CasADi functions inside Julia code that an automatic differentiation
# differentiates. The function keeps generated code for its products with the
# Jacobian, and a package extension gives them to ChainRulesCore.jl as rules.

"""
    Differentiable

A CasADi function as a Julia function with rules for ChainRulesCore.jl; `differentiable`
makes one. A call `d(arguments...)` takes one array per input and returns one array per
output, as the out-of-place function of `build_function`.
"""
struct Differentiable{G,O}
    f::casadi.Function
    value::G
    options::O
    derivatives::Dict{Symbol,Any}
    lock::ReentrantLock
end
(d::Differentiable)(arguments...) = d.value(arguments...)
Base.show(io::IO, d::Differentiable) = print(io, "the differentiable function \"", casadi.name(d.f), "\"")

"""
    differentiable(f::CasADiCodegen.Function; options...) -> Differentiable

Make the CasADi function `f` a Julia function with forward and reverse rules for
ChainRulesCore.jl. An automatic differentiation package that reads those rules, such as
Zygote.jl, then takes the derivatives of `f` from code that CasADi generates.

The result `d` takes one array per input of `f` and returns one array per output, as the
out-of-place function of [`build_function`](@ref) does. The `options` go to
`build_function`; `nonzeros = true` and `expression = Val{true}` throw an `ArgumentError`.

The rules load with ChainRulesCore.jl. The code of each derivative is generated at its
first use, which throws an `ArgumentError` if the option `is_diff_in` or `is_diff_out` of `f`
disables a derivative. The reverse rule returns the derivative by an argument in the shape and
the structure of that argument. See [Use the generated derivatives from an AD package](@ref).

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x = SX.sym("x", 2);

julia> f = CasadiFunction("f", [x], [x[1] * sin(x[2])]);

julia> d = CasADiCodegen.differentiable(f)
the differentiable function "f"

julia> d([2.0, pi / 2])
1-element Vector{Float64}:
 2.0
```
"""
function differentiable(f::casadi.Function; options...)
    @requires !get(options, :nonzeros, false) "differentiable: the function takes and returns arrays, so it does not take nonzeros = true"
    @requires !expression_flag(get(options, :expression, Val{false})) "differentiable: the function is compiled, so it needs expression = Val{false}"
    Differentiable(f, build_function(f; expression = Val{false}, options...)[1], values(options), Dict{Symbol,Any}(), ReentrantLock())
end

"""
    check_all_differentiable(f)

Throw an `ArgumentError` if the option `is_diff_in` or `is_diff_out` of `f`, or of a function
that it calls, disables the derivatives by an argument or of a result. CasADi takes such a derivative as zero, without
an error.
"""
function check_all_differentiable(f::casadi.Function)
    rules = "the rules of \"$(casadi.name(f))\""
    for i in 0:casadi.n_in(f)-1
        @requires casadi.is_diff_in(f, i) "$rules: the option `is_diff_in` disables the derivatives by \"$(casadi.name_in(f, i))\""
    end
    for o in 0:casadi.n_out(f)-1
        @requires casadi.is_diff_out(f, o) "$rules: the option `is_diff_out` disables the derivatives of \"$(casadi.name_out(f, o))\""
    end
    for i in 0:casadi.n_in(f)-1
        @requires !any(disabled_results(f, i)) "$rules: the options `is_diff_in` and `is_diff_out` of a function that it calls ($(disabled_callees(f))) disable the derivatives by \"$(casadi.name_in(f, i))\""
    end
end

"""
    directional(d, kind) -> Julia function

Return the generated out-of-place function of a product with the Jacobian of `d`.

- `kind = :pushforward`: the function takes the arguments and one change per argument. It
  returns the results followed by their changes.
- `kind = :pullback`: the function takes the arguments and one seed per result. It returns
  one sum per argument: the products of the transposed Jacobians with the seeds.
"""
function directional(d::Differentiable, kind::Symbol)
    @requires kind in (:pushforward, :pullback) "the kind of a derivative must be :pushforward or :pullback; got $kind"
    check_all_differentiable(d.f)
    lock(d.lock) do
        get!(d.derivatives, kind) do
            f = d.f
            x = [MX.sym(casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
            y = as_list(f(x...))
            g = if kind === :pushforward
                changes = [MX.sym("d_" * casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
                Front.Function(derived_name(casadi.name(f), "_pushforward"), MX[x; changes],
                               MX[y; [reduce(+, [Front.jtimes(r, a, da, false) for (a, da) in zip(x, changes)]) for r in y]])
            else
                seeds = [MX.sym("adj_" * casadi.name_out(f, o), casadi.sparsity_out(f, o)) for o in 0:casadi.n_out(f)-1]
                Front.Function(derived_name(casadi.name(f), "_pullback"), MX[x; seeds],
                               [reduce(+, [Front.jtimes(r, a, seed, true) for (r, seed) in zip(y, seeds)]) for a in x])
            end
            build_function(g; expression = Val{false}, d.options...)[1]
        end
    end
end
