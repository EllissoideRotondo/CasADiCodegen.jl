"""
    Codegen

Everything that this package adds to the CasADi front end.

It holds the code generation, the solvers of generated code, tracing and the array
behavior of CasADi matrices; `CasADiCodegen` imports its public names.
"""
module Codegen

using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, RuntimeGeneratedFunction
import LinearAlgebra
using LinearAlgebra: mul!
import NaNMath
import SHA
import SpecialFunctions
import StaticArrays
import StaticArraysCore

RuntimeGeneratedFunctions.init(@__MODULE__)

# A second context for the runtime generated functions that a generated function calls
# inside a SciML solver. Each context has its own method of `generated_callfunc`; with
# one method, inference sees the residual of a rootfinder as a recursion of the function
# that calls the solver, widens the call and boxes its arguments.
module Nested
import ..RuntimeGeneratedFunctions
RuntimeGeneratedFunctions.init(@__MODULE__)
end

"The context module of the runtime generated functions that `build_function` makes."
const CONTEXT = Base.ScopedValues.ScopedValue{Module}(@__MODULE__)

# Contexts whose generated code Julia compiles at the optimization levels 0 to 3 (keyword `optlevel`).
for level in 0:3
    @eval module $(Symbol(:OptLevel, level))
    import ..RuntimeGeneratedFunctions
    Base.Experimental.@optlevel $level
    RuntimeGeneratedFunctions.init(@__MODULE__)
    end
end
const OPTLEVEL_CONTEXTS = (OptLevel0, OptLevel1, OptLevel2, OptLevel3)

# The front end, CasADiNative.jl, whose convenience layer the package extends.
import CasADiNative as Front
const casadi = Front.casadi
const SX = casadi.SX
const MX = casadi.MX
const DM = casadi.DM

include("contracts.jl")
include("front_end.jl")
include("operations.jl")
include("algorithm.jl")
include("read_algorithm.jl")
include("nonsmooth.jl")
include("callback.jl")
include("c_code.jl")
include("external.jl")
include("blazing_spline.jl")
include("problems.jl")
include("mx_algorithm.jl")
include("overloads.jl")
include("smooth.jl")
include("traced.jl")
include("emit.jl")
include("mx_emit.jl")
include("source.jl")
include("forms.jl")
include("staged.jl")
include("sparse_lu.jl")
include("newton.jl")
include("matrix_equations.jl")
include("integrator.jl")
include("switches.jl")
include("rootfinder.jl")
include("tools.jl")
include("structure.jl")
include("index_reduction.jl")
include("rules.jl")
include("variational.jl")
include("cache.jl")

end # module Codegen
