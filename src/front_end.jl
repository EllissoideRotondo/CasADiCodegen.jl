# The functions of the front end to which the package adds methods. Each is a function of
# this package that passes every other call to the function of CasADi, so that the methods
# of the package extend no function of CasADiNative.jl.

"""
    integrator(args...; kwargs...)

Make an integrator of CasADi. With the name of a CasADi plugin, such as `"cvodes"`, this is
`casadi.integrator`. With a SciML algorithm, such as `Tsit5()`, the method of the package makes
a CasADi function that the SciML algorithm solves; it is defined when SciMLBase.jl is loaded.
"""
integrator(args...; kwargs...) = casadi.integrator(args...; kwargs...)

"""
    rootfinder(args...; kwargs...)

Make a rootfinder of CasADi. With the name of a CasADi plugin, such as `"kinsol"`, this is
`casadi.rootfinder`. With a SciML algorithm, the method of the package makes a CasADi function
that the SciML algorithm solves; it is defined when SciMLBase.jl is loaded.
"""
rootfinder(args...; kwargs...) = casadi.rootfinder(args...; kwargs...)

"""
    callback(args...; kwargs...)

Make a CasADi function from a callback. With a subtype of `Callback`, this is `callback` of
CasADiNative.jl. With a Julia function and the sizes of its arguments and results, the method
of the package calls the Julia function from the CasADi graph.
"""
callback(args...; kwargs...) = Front.callback(args...; kwargs...)

"""
    derived_name(name, suffix) -> String

Return the name of a CasADi function that is made from the function `name`: `name` followed by
`suffix`, which starts with an underscore. CasADi accepts no name with two underscores in a
row, so an underscore at the end of `name` is left out.
"""
derived_name(name::AbstractString, suffix::AbstractString) = rstrip(name, '_') * suffix
