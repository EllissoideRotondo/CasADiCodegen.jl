# Use a ModelingToolkit.jl system

A compiled system of ordinary or differential-algebraic equations from
[ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/) converts into CasADi
expressions in two forms:

- `CasADiCodegen.Models.System(sys)` separates the differential and the algebraic states
  and keeps the observed variables. It gives the dictionary of a CasADi integrator and a
  SciML problem.
- `casadi_function(name, sys)` is the right side in the order of the unknowns and of the
  equations of ModelingToolkit.

The methods exist once ModelingToolkit.jl or ModelingToolkitBase.jl is loaded. The
pendulum below, with the rod force `T` as an unknown, serves as the example:

```@example mtk
using CasADiCodegen
import ModelingToolkit as MTK
import SciMLBase
using ModelingToolkit: @variables, @parameters, t_nounits as t, D_nounits as D
using OrdinaryDiffEqNonlinearSolve   # computes the consistent initial values
using OrdinaryDiffEqRosenbrock: Rodas5P
using SciMLBase: solve

@variables x(t) y(t) T(t)
@parameters g L
equations = [D(D(x)) ~ T * x, D(D(y)) ~ T * y - g, x^2 + y^2 ~ L^2]
sys = MTK.mtkcompile(MTK.System(equations, t; name = :pendulum))
nothing # hide
```

ModelingToolkit exports names that this package also uses, such as `build_function`, so
`import` it.

## Convert the system into a CasADi model

```@example mtk
model = CasADiCodegen.Models.System(sys)
```

A symbol has the name of its variable, with `_` in place of the separators of subsystems
and derivatives and before each index of an array: `motor.w` gives `motor_w`, `D(x)` as a
state gives `x_t`, and `q[2]` gives `q_2`.

```@example mtk
CasADiCodegen.Models.unknowns(model)
```

`Dict(model)` is the dictionary that CasADi's integrators and the
[`integrator`](@ref CasADiCodegen.integrator) of this package take, and its expressions
serve in an `nlpsol` problem as they are:

```@example mtk
dae = Dict(model)
CasADiCodegen.jacobian(dae["ode"], dae["x"])
```

[`SciMLBase.ODEProblem`](@ref SciMLBase.ODEProblem(::CasADiCodegen.Models.System, ::Any, ::Tuple{Real,Real}))
takes initial values and parameters by name, as for [a model written as
equations](@ref "Write a model as equations").

## Take the initial values from ModelingToolkit

The conversion leaves out initial values and guesses. ModelingToolkit computes consistent
initial values when it solves its own problem:

```@example mtk
prob = MTK.ODEProblem(sys, [x => 0.6, D(x) => 0.0, g => 9.81, L => 1.0], (0.0, 0.4);
                      guesses = [y => -0.8, D(y) => 0.0, T => 1.0])
u0 = SciMLBase.init(prob, Rodas5P()).u
p = [prob.ps[s] for s in MTK.parameters(sys)]
u0
```

## Solve with the mass matrix of ModelingToolkit

`casadi_function` keeps the order of ModelingToolkit, so `u0`, `p` and
`calculate_massmatrix(sys)` apply unchanged:

```@example mtk
f = casadi_function("f", sys)
rhs = SciMLBase.ODEFunction(f; mass_matrix = MTK.calculate_massmatrix(sys))
solution = solve(SciMLBase.ODEProblem(rhs, u0, (0.0, 0.4), p), Rodas5P(); abstol = 1e-9, reltol = 1e-9)
solution[:x][end]
```

An array parameter takes one place per element, in column-major order.

## Integrate past a singular choice of states

`mtkcompile` made `x` an algebraic state of the pendulum, found from `x^2 + y^2 = L^2`. That
equation is singular at `x = 0`, so a solver stops where the pendulum hangs vertically,
with the problem of ModelingToolkit as with the converted one. As an alternative, write the
equations with first derivatives only and call `complete` in place of `mtkcompile`. The
conversion then reduces the index with [`reduce_index`](@ref CasADiCodegen.reduce_index),
which keeps the positions and the velocities as differential states:

```@example mtk
@variables vx(t) vy(t)
first_order = [D(x) ~ vx, D(y) ~ vy, D(vx) ~ T * x, D(vy) ~ T * y - g, 0 ~ x^2 + y^2 - L^2]
completed = MTK.complete(MTK.System(first_order, t; name = :pendulum))
reduced = CasADiCodegen.Models.System(completed)
```

This form passes the vertical position:

```@example mtk
reduced_problem = SciMLBase.ODEProblem(reduced, [0.6, -0.8, 0.0, 0.0, -0.8 * 9.81], (0.0, 1.0), [9.81, 1.0])
solution = solve(reduced_problem, Rodas5P(); abstol = 1e-9, reltol = 1e-9)
solution[:x][end]
```

The reduction differentiates the constraint, so rounding and integration errors make the
length of the rod drift slowly; the keyword `baumgarte_pole` damps this drift.

## Which systems are supported

The system must come from `mtkcompile`, or from `complete` if its equations have first
derivatives only. Both forms throw an `ArgumentError` for a
system with events, noise, jumps, delays, costs, constraints, assertions or a discrete
time, for a parameter that is not a number or an array of numbers, and for
[an operation without a CasADi counterpart](@ref "Which Symbolics.jl operations are supported"),
such as a registered function.
