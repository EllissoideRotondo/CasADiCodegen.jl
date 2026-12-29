# API reference

This page and [SciML problems and functions](@ref) list the functions and types of
CasADiCodegen.jl, grouped by task. The package exports `build_function`,
`generate_julia`, `variational`, `variational_parts`, `CasadiFunction`, `casadi_function`
and `casadi`. The other names below
are public and need the prefix `CasADiCodegen.`. The exceptions are `callback`,
`integrator` and `rootfinder`: they are front-end functions to which the package adds
methods.

## Differences from CasADi's Python API

`using CasADiCodegen` loads CasADiNative.jl, the Julia front end of CasADi 3.8.2. Its
calls follow the [CasADi documentation](https://web.casadi.org/docs/) for Python, with
these differences:

- `SX`, `MX`, `DM`, `jacobian`, `gradient`, `hessian`, `substitute`, `nlpsol`,
  `integrator`, `rootfinder`, `callback` and the `Opti` functions `Opti`, `variable`,
  `parameter`, `minimize`, `subject_to`, `bounded`, `set_initial`, `solve` and `value` are
  exported. Every other function is in the exported module `casadi`, as in Python:
  `casadi.set_value`, `casadi.sumsqr`.
- `CasadiFunction` makes a CasADi function, since `Function` is a Julia type; the type of
  the result is `CasADiCodegen.Function`.
- Operations have their Julia meaning: `*` is the matrix product, `sin.(x)` and `x .^ 2`
  act on each element, and `[a; b]` concatenates.
- Indices start at 1, except in CasADi methods that take the index of an input or output,
  such as `casadi.sparsity_out(f, 0)`.
- A chained comparison such as `-2 <= w[1] <= 2` is not a constraint, since Julia
  evaluates it with `&&`; write `bounded(-2, w[1], 2)`.
- `Matrix(d)` or `casadi.full(d)` gives the numbers of a `DM` as a Julia matrix, and
  `casadi.sparse(d)` a `SparseMatrixCSC` when SparseArrays.jl is loaded. With CasADiNative.jl
  0.2 alone, `casadi.full` and `casadi.sparse` return an invalid object, which can end the
  Julia process; CasADiCodegen.jl replaces both methods when it loads.

## Generate code from a CasADi function

```@docs
CasadiFunction
CasADiCodegen.casadi_function
CasADiCodegen.casadi_function(::AbstractString, ::ModelingToolkitBase.System)
build_function
generate_julia
```

## Models written as equations

`using CasADiCodegen.Models` gives these names. `SciMLBase.ODEProblem` of a `System` is
on [SciML problems and functions](@ref).

```@docs
CasADiCodegen.Models
CasADiCodegen.Models.Differential
CasADiCodegen.Models.Equation
CasADiCodegen.Models.System
CasADiCodegen.Models.System(::ModelingToolkitBase.System)
CasADiCodegen.Models.unknowns
CasADiCodegen.Models.algebraic
CasADiCodegen.Models.parameters
CasADiCodegen.Models.observed
CasADiCodegen.Models.equations
CasADiCodegen.Models.invariants
CasADiCodegen.Models.differentiation_index
Base.Dict(::CasADiCodegen.Models.System)
```

## Julia models traced into CasADi

```@docs
CasADiCodegen.Traced
CasADiCodegen.traced
CasADiCodegen.untraced
CasADiCodegen.traced_function(::AbstractString, ::Any, ::AbstractArray{<:Real})
CasADiCodegen.traced_function(::AbstractString, ::Union{SciMLBase.ODEProblem,SciMLBase.NonlinearProblem})
CasADiCodegen.traced_problem(::AbstractString, ::SciMLBase.ODEProblem)
Base.ifelse(::CasADiCodegen.Traced, ::Real, ::Real)
```

## Julia functions inside a model

```@docs
CasADiCodegen.callback(::Any, ::AbstractString, ::Tuple, ::Tuple)
CasADiCodegen.callback(::Callback, ::AbstractString, ::AbstractDict)
```

## Matrix exponential and Lyapunov equations

```@docs
CasADiCodegen.expm
CasADiCodegen.dplesol
```

## SciML solvers inside a model

`integrator` and `rootfinder` come from the CasADi front end. With a solver name such
as `"cvodes"` or `"kinsol"`, they make a CasADi solver object, as in Python. The
methods below take a SciML algorithm instead. They exist once SciMLBase.jl is loaded,
which every SciML solver package does.

```@docs
CasADiCodegen.integrator(::AbstractString, ::SciMLBase.AbstractODEAlgorithm, ::Any, ::Real, ::Real)
CasADiCodegen.rootfinder(::AbstractString, ::SciMLBase.AbstractNonlinearAlgorithm, ::CasADiCodegen.Function)
```

## Replace CasADi solvers in generated code

```@docs
CasADiCodegen.Solvers
CasADiCodegen.Solver
```

## Linearize, order equations and reduce the index

```@docs
CasADiCodegen.linearization
CasADiCodegen.linearization_function
CasADiCodegen.block_triangular_form
CasADiCodegen.reduce_index
```

## Derivatives of a solution by its initial state and parameters

```@docs
variational
variational_parts
CasADiCodegen.Variational
CasADiCodegen.variational_state
```

## Find and smooth switches in a model

```@docs
CasADiCodegen.nonsmooth_operations
CasADiCodegen.smooth_step
CasADiCodegen.smooth_sign
CasADiCodegen.smooth_abs
CasADiCodegen.smooth_max
CasADiCodegen.smooth_min
CasADiCodegen.smoothed
```

## AD rules and sparse patterns

```@docs
CasADiCodegen.differentiable
SparseArrays.SparseMatrixCSC(::CasADiCodegen.Sparsity)
```

## Count operations and trace NaNs

```@docs
CasADiCodegen.instruction_histogram
CasADiCodegen.nan_trace
```
