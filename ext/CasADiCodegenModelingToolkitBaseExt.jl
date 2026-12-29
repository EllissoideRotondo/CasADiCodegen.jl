module CasADiCodegenModelingToolkitBaseExt

import CasADiCodegen
import ModelingToolkitBase
import Symbolics
using CasADiCodegen: SX, casadi
using CasADiCodegen.Codegen: @requires, @ensures

const M = ModelingToolkitBase
const SU = Symbolics.SymbolicUtils

"The extension for Symbolics.jl, which is loaded whenever ModelingToolkitBase.jl is."
translator() = Base.get_extension(CasADiCodegen, :CasADiCodegenSymbolicsExt)::Module

"""
    symbol_name(s) -> String

The name of the scalar symbol `s` in CasADi: that of the variable without its time argument,
with `_` for the separators of a subsystem and of a derivative (`motor₊w` gives
`motor_w`, `xˍt` gives `x_t`) and before each index of an array element (`q[2]` gives `q_2`).
"""
function symbol_name(s)
    if SU.iscall(s) && SU.operation(s) === getindex
        array, indices... = SU.arguments(s)
        return join([symbol_name(array); string.(SU.unwrap_const.(indices))], "_")
    end
    replace(string(Symbolics.tosymbol(s; escape = false)), '₊' => '_', 'ˍ' => '_')
end

"The scalar elements of the symbolic variable `s`, unwrapped, in column-major order."
scalars(s) = [Symbolics.unwrap(e) for e in first(translator().elements(s))]

"Throw an `ArgumentError` if `sys` is not a compiled system of ordinary or differential-algebraic equations alone."
function check_system(sys::M.System)
    label = "System \"$(M.nameof(sys))\""
    @requires M.iscomplete(sys) "$label: the system is not compiled; call mtkcompile first"
    @requires M.get_iv(sys) !== nothing "$label: the system has no time variable; its equations must be differential"
    @requires !M.is_discrete_system(sys) "$label: a discrete-time system has no CasADi form"
    @requires !M.is_dde(sys) "$label: a system with delays has no CasADi form"
    refuse(part, found) = @requires !found "$label: $part have no CasADi form; remove them from the system"
    refuse("events", !isempty(M.continuous_events(sys)) || !isempty(M.discrete_events(sys)))
    refuse("noise terms", M.get_noise_eqs(sys) !== nothing || !isempty(M.brownians(sys)))
    refuse("jumps", !isempty(M.jumps(sys)) || !isempty(M.poissonians(sys)))
    refuse("costs and constraints", !isempty(M.costs(sys)) || !isempty(M.constraints(sys)))
    refuse("assertions", !isempty(M.assertions(sys)))
    label
end

"""
    parts(sys) -> NamedTuple

The CasADi form of the compiled system `sys`: the symbols `states`, `parameters` and `time`,
in the order of `unknowns(sys)` and `parameters(sys)`; the right side `rows` of each
equation, in the order of `full_equations(sys)`; `place`, the state whose derivative
each row gives, or 0 for an algebraic equation; and the pairs `observed`.
"""
function parts(sys::M.System)
    label = check_system(sys)
    known = Dict{Any,Any}()
    function symbol(s)
        @requires SU.symtype(s) <: Real "$label: $s of the type $(SU.symtype(s)) is not a number"
        known[s] = SX.sym(symbol_name(s))
    end
    unknowns = reduce(vcat, map(scalars, M.unknowns(sys)); init = [])
    for p in M.parameters(sys)
        T = SU.symtype(p)
        @requires T <: Union{Real,AbstractArray{<:Real}} "$label: the parameter $p of the type $T is not a number or an array of numbers"
    end
    states = SX[symbol(s) for s in unknowns]
    parameters = SX[symbol(s) for p in M.parameters(sys) for s in scalars(p)]
    time = symbol(Symbolics.unwrap(M.get_iv(sys)))

    # An observed variable and a bound parameter have an expression in place of a value.
    definitions = Dict{Any,Any}()
    define(lhs, rhs) = for (s, e) in zip(scalars(lhs), scalars(rhs))
        definitions[s] = e
    end
    for (s, e) in M.bindings(sys)
        M.isparameter(s) && define(s, e)
    end
    equations = M.observed(sys)
    foreach(e -> define(e.lhs, e.rhs), equations)
    value(e) = SX(translator().translate(Symbolics.unwrap(e), known, definitions))

    index = Dict(s => i for (i, s) in enumerate(unknowns))
    rows, place = SX[], Int[]
    for e in M.full_equations(sys)
        lhs = Symbolics.unwrap(e.lhs)
        if SU.iscall(lhs) && SU.operation(lhs) isa Symbolics.Differential
            state = get(index, only(SU.arguments(lhs)), 0)
            @requires state != 0 && SU.operation(lhs).order == 1 "$label: $lhs is not the first derivative of an unknown; call mtkcompile first"
            push!(place, state)
            push!(rows, value(e.rhs))
        else
            push!(place, 0)
            push!(rows, value(e.rhs - e.lhs))
        end
    end
    @requires length(rows) == length(states) "$label: $(length(rows)) equations for $(length(states)) unknowns; call mtkcompile first"
    @ensures allunique(filter(!=(0), place)) "$label: two equations give the derivative of one unknown"
    observed = Pair{SX,SX}[SX.sym(symbol_name(s)) => value(s) for e in equations for s in scalars(e.lhs)]
    (; states, parameters, time, rows, place, observed)
end

column(v) = isempty(v) ? SX(0, 1) : vcat(v...)

"""
    casadi_function(name, sys::ModelingToolkitBase.System) -> CasADiCodegen.Function

Make the CasADi function `(u, p, t) -> du` of the right side of the compiled
ModelingToolkit.jl system `sys`. `u` has the order of `unknowns(sys)`, `p` that of
`parameters(sys)` with the elements of each array parameter in column-major order, and
`du` that of `full_equations(sys)`, so `calculate_massmatrix(sys)` is the mass matrix of a
system with algebraic equations.

Throws an `ArgumentError` if `sys` is not compiled, if it has events, noise, jumps, delays,
costs, constraints, assertions or a discrete time, if a parameter is not a number or an
array of numbers, or if an equation has an operation without a CasADi counterpart.

# Examples
```julia
using CasADiCodegen
import ModelingToolkit as MTK
using ModelingToolkit: @variables, @parameters, t_nounits as t, D_nounits as D

@variables x(t)
@parameters a
sys = MTK.mtkcompile(MTK.System([D(x) ~ -a * x], t; name = :decay))
f = casadi_function("f", sys)
f(casadi.DM([2.0]), casadi.DM([3.0]), casadi.DM(0.0))    # DM(-6)
```
"""
function CasADiCodegen.casadi_function(name::AbstractString, sys::M.System)
    model = parts(sys)
    CasADiCodegen.Function(name, [column(model.states), column(model.parameters), model.time], [column(model.rows)],
                           ["u", "p", "t"], ["du"])
end

"""
    CasADiCodegen.Models.System(sys::ModelingToolkitBase.System; baumgarte_pole = 0.0)

Convert the compiled ModelingToolkit.jl system `sys` into a
[`System`](@ref CasADiCodegen.Models.System) of CasADi expressions. The unknowns with a
derivative become the differential states and the others the algebraic states, each in the
order of `unknowns(sys)`; the observed variables and the parameters are kept.

A symbol has the name of its variable, with `_` in place of the separators of subsystems
and derivatives and before each index of an array: `motor.w` gives `motor_w`, `D(x)` as a
state gives `x_t`, and `q[2]` gives `q_2`. Initial values and guesses are not converted.
[`reduce_index`](@ref CasADiCodegen.reduce_index) reduces an index above 1 that `sys` still
has, with the pole `baumgarte_pole`.

Throws an `ArgumentError` for the systems that
[`casadi_function`](@ref CasADiCodegen.casadi_function(::AbstractString, ::ModelingToolkitBase.System))
refuses, and if two symbols get the same name.
"""
function CasADiCodegen.Models.System(sys::M.System; baumgarte_pole::Real = 0.0)
    model = parts(sys)
    # The states with a derivative keep their order; the others are the algebraic states.
    row = Dict(k => i for (i, k) in enumerate(model.place) if k != 0)
    differential = sort!(collect(keys(row)))
    algebraic = setdiff(eachindex(model.states), differential)
    CasADiCodegen.Models.System(string(M.nameof(sys)), model.time, model.states[differential], model.states[algebraic],
                                model.parameters, model.rows[[row[k] for k in differential]],
                                model.rows[findall(==(0), model.place)], model.observed; baumgarte_pole)
end

end # module
