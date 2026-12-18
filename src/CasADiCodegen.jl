"""
    CasADiCodegen

Julia code generation for CasADi functions.

The package works with CasADiNative.jl, the official Julia front end of CasADi, and
exports its names (`SX`, `MX`, `jacobian`, ...) and its module `casadi`, which holds every
function of CasADi. `build_function` and `generate_julia` turn a CasADi `Function` into
plain Julia code.
"""
module CasADiCodegen

import CasADiNative
# The exported names of CasADiNative.jl that `using CasADiCodegen` gives unchanged. `solve` is
# the function of CommonSolve.jl, and `integrator`, `rootfinder` and `callback` are functions of
# this package that pass other calls to CasADi.
using CasADiNative: Callback, CodeGenerator, DM, MX, Opti, SX, Sparsity, StringDeserializer, StringSerializer, blockcat, bounded, casadi_deserialize,
    casadi_serialize, codegen, conic, cross, deserialization_context, det, diagcat, dot, encode, external, factory, generate,
    generate_dependencies, gradient, hessian, interpolant, jacobian, jtimes, minimize, mtimes, nlpsol, norm, pack, parameter,
    qpsol, repmat, save, serialization_context, set_initial, simplify, solver, subject_to, substitute, sum1, sum2, sym,
    tangent, tr, unpack, value, variable, veccat
import CommonSolve
using CommonSolve: solve
import LinearAlgebra
using PrecompileTools: @compile_workload

"""
    casadi

The module of the CasADi front end, with every function and type of CasADi under its
Python name, such as `casadi.sumsqr`, `casadi.set_value` and `casadi.integrator`.
"""
const casadi = CasADiNative.casadi
const Function = CasADiNative.Function
const CasadiFunction = casadi.Function
# The dense matrix of an expression, for the extensions.
const densify = CasADiNative.densify

# The methods of `solve` for the types of CasADi: an `Opti` problem, a linear solver and a
# linear system with a symbolic or `DM` matrix. A linear system whose matrix is a Julia array
# takes `casadi.solve`, which keeps every method of CasADi.
CommonSolve.solve(opti::Union{casadi.Opti,casadi.OptiAdvanced}) = casadi.solve(opti)
CommonSolve.solve(linsol::casadi.Linsol, args...) = casadi.solve(linsol, args...)
CommonSolve.solve(A::Union{SX,MX,DM}, b, args...) = casadi.solve(A, b, args...)

include("codegen.jl")

using .Codegen: build_function, generate_julia, integrator, rootfinder, callback, instruction_histogram, nan_trace, differentiable, Solvers, Solver,
    Traced, traced, untraced, traced_function, block_triangular_form, linearization, linearization_function, reduce_index,
    initialization_problem, traced_problem, nonsmooth_operations, smooth_step, smooth_sign, smooth_abs, smooth_max, smooth_min,
    smoothed, natural_continuation

# The names that the manual documents with the prefix `CasADiCodegen.`.
public Function, Models, Solver, Solvers, Traced, block_triangular_form, differentiable, initialization_problem,
    instruction_histogram, linearization, linearization_function, nan_trace, natural_continuation, nonsmooth_operations,
    reduce_index, smooth_abs, smooth_max, smooth_min, smooth_sign, smooth_step, smoothed, traced, traced_function,
    traced_problem, untraced

include("models.jl")

"""
    CasadiFunction(name, inputs, outputs[, options])

Make a function of CasADi from the symbolic `inputs` and `outputs`. `CasadiFunction`
is the front end's name for `CasADiCodegen.Function`, exported because a bare
`Function` is the abstract type of Julia.

```julia
x = SX.sym("x", 2)
f = CasadiFunction("f", [x], [sin(x[1]) * x[2]])
```
"""
CasadiFunction

"""
    casadi_function(name, inputs, outputs; input_names, output_names) -> CasADiCodegen.Function

Make a function of CasADi from Symbolics.jl expressions: `inputs` is a vector of symbols and
arrays of symbols, `outputs` a vector of expressions and arrays of expressions, and each
becomes one argument or one result of the function, with the shape of the array. Every symbol
of an output must be in `inputs`. `input_names` and `output_names` are vectors of strings;
without them CasADi names the arguments and results. The method is defined when Symbolics.jl
is loaded.

```julia
using Symbolics
@variables x y
f = casadi_function("f", [x, y], [sin(x) * y, Symbolics.gradient(sin(x) * y, [x, y])])
```
"""
function casadi_function end

export build_function, generate_julia, CasadiFunction, casadi_function, casadi, solve, integrator, rootfinder, callback,
    Callback, CodeGenerator, DM, MX, Opti, SX, Sparsity, StringDeserializer, StringSerializer, blockcat, bounded, casadi_deserialize,
    casadi_serialize, codegen, conic, cross, deserialization_context, det, diagcat, dot, encode, external, factory, generate,
    generate_dependencies, gradient, hessian, interpolant, jacobian, jtimes, minimize, mtimes, nlpsol, norm, pack, parameter,
    qpsol, repmat, save, serialization_context, set_initial, simplify, solver, subject_to, substitute, sum1, sum2, sym,
    tangent, tr, unpack, value, variable, veccat

include("precompile.jl")

end # module CasADiCodegen
