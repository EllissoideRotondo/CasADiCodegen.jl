# Scope and differences from CasADi

This page lists what the package supports, what it refuses at build time, and where
its results differ from those of CasADi.

## Supported functions, models and solvers

| Item | State |
|---|---|
| Scalar (SX) functions | Every scalar operation of CasADi 3.8.2 (below) |
| Matrix (MX) functions, not expanded | Elementwise operations, slices, joins, splits, transpose, reshape, projection (change of sparsity pattern), assignment to chosen nonzeros, reads at computed indices, interval search in a grid, `monitor`, calls of SX and MX functions, `map`, `mapaccum`, `fold`; `if_else` and `conditional` with `short_circuit = true` run only the selected branch |
| Special functions that CasADi runs as compiled code | Interpolants `linear` and `bspline`, the B-spline node, `blazing_spline` in one to five dimensions, `einstein`, `kron_contract`, `repsum`, `convexify`, `attachAssert`, `printme`, `dump`, `lift`, `find`, `map` (serial, threads or OpenMP) as one loop, external functions (dual numbers need derivative functions in the library, see [Compiled external functions](@ref)), rootfinder `newton`, integrators `rk` and `collocation` with first- and second-order sensitivities |
| Files of CasADi | Saved functions from CasADi 3.8.2 or older (see [Load a model from another language](@ref)) |
| Solver objects of CasADi | As SciML problems: `ODEProblem`, `NonlinearProblem`, `OptimizationProblem` (also of an `Opti` stack). In generated code through `solvers = CasADiCodegen.Solvers(...)`: `cvodes`, `idas`, `kinsol`, `fast_newton` with forward and reverse derivatives; `nlpsol` solvers, `Float64` only, forward and reverse; integrators with event functions, also with algebraic states, `Float64` only, forward only; `conic` solvers of quadratic problems. |
| Linear algebra, not expanded | Matrix product, inner product, bilinear form, rank-one update, Frobenius, 1- and infinity norms, smallest and largest element, Kronecker product, `logsumexp`, determinant, inverse, linear solve |
| Matrix equations | [`CasADiCodegen.expm`](@ref), the matrix exponential, and [`CasADiCodegen.dplesol`](@ref), the discrete periodic Lyapunov equations, with derivatives of any order; they take the place of `casadi.expm` and `casadi.dplesol`, whose plugin the CasADi binaries for Julia do not have |
| Julia functions | `callback(f, name, sizes_in, sizes_out; jacobian)`, derivatives of any order from Julia functions or a backend; `callback(object, name)` for an object of a subtype of `Callback`, not in source files |
| Julia models traced into CasADi | `traced` and `untraced` on `Traced` numbers; `traced_function` for the function of an `ODEProblem` or `NonlinearProblem`, in or out of place; `traced_problem` for the whole problem with an analytic Jacobian |
| Functions of SciML problems | `ODEFunction`, `NonlinearFunction`, `SDEFunction`, `DiscreteFunction`, `ImplicitDiscreteFunction`, `OptimizationFunction` with generated derivatives, dense by default; `specialize`; the `build_function` keywords `chunk_size`, `split_above`, `optlevel`, `expand`, `cache` |
| `ODEFunction` and `NonlinearFunction` | `sparse = true`: sparse Jacobian with `jac_prototype`; `inplace = false`: static arrays, also for `SDEFunction`, `DiscreteFunction` and `ImplicitDiscreteFunction`; in-place Jacobians also as `jac(u, p, t)`; symbol names as `sys`, further results as observed variables |
| `OptimizationFunction` and `OptimizationProblem(S::nlpsol)` | `hess = false`: no Hessian; `sparse = true`: sparse `hess`, `cons_j`, `cons_h` and Lagrangian Hessian `lag_h`, with prototypes; `grad`, `hess`, `cons`, `cons_j`, `cons_h` also out of place. Optimization.jl takes the derivatives as declared, without automatic differentiation or warning |
| Models written as equations | `Differential(t)` and `lhs ~ rhs` of `CasADiCodegen.Models`, SX only (see [Write a model as equations](@ref)). Not supported: connector types (connections are equations in Julia), rootfinding of nonlinear algebraic systems (they stay algebraic), dummy derivatives, events, consistent initial differential states (the user gives them; `BrownFullBasicInit` of OrdinaryDiffEqNonlinearSolve.jl corrects the algebraic states) |
| ModelingToolkit.jl systems | Compiled systems of ordinary and differential-algebraic equations, with numbers and arrays of numbers as parameters: `casadi_function(name, sys)` and `CasADiCodegen.Models.System(sys)` (see [Use a ModelingToolkit.jl system](@ref)). Not supported: events, noise, jumps, delays, costs, constraints, assertions, discrete time, registered functions. Initial values and guesses stay in ModelingToolkit |
| Models of a `DaeBuilder` | `ODEProblem(dae, tspan)` with start values, scalar variable names, algebraic states as a mass matrix, inputs as constant parameters; `der(dae, x)` declares a differential state. No quadratures, no `when` equations |
| Linearization, order of equations, index reduction | `linearization`, `block_triangular_form` and `reduce_index` of a semi-explicit DAE (see [Linearize a model and order its equations](@ref)) |
| Roots of equations | `rootfinder(name, alg, f)`, dense unknowns and arguments, derivatives of any order; static arrays up to 16 unknowns, vectors beyond |
| Ordinary differential equations | `integrator(name, alg, dae, t0, tf)`, with free times as `integrator(name, alg, dae)` or with a vector `tf`; quadratures, forward sensitivities, adjoint sensitivities with `adjoint = true`. With free times, events of one or several event functions, each with a state transition and a fixed or bounded count; the default `direction = 0` finds both changes of sign, where the integrators of CasADi find a change from positive to negative only. Algebraic states with `mass`, with sensitivities and events but not with a vector of times |
| Discontinuous right sides | A warning, or `ArgumentError` with `nonsmooth = :error`, for a switch on the state, or on time and a parameter together, in the integrators of this package and, with the keyword `nonsmooth` of `Solvers`, in code that replaces a CasADi integrator. Switches as events with `modes = m => S` and a bound `switches`, at fixed, free or vector times, with the switch times as results. A sliding arc throws (see [Get correct derivatives from a model with switches](@ref discontinuities)) |
| Smoothing of switches | `smooth_step`, `smooth_sign`, `smooth_abs`, `smooth_max`, `smooth_min` on numbers, SX and MX. `smoothed` of an SX or MX expression or function, also through calls, `map` and `conditional`; it leaves equality tests, `floor`, `ceil`, `fmod`, `remainder`, the index of `conditional`, `linear` interpolants, Julia callbacks, external functions and solvers unchanged. An SX function that calls another function is refused; its MX form works. `natural_continuation` in the width |
| Rules for automatic differentiation | `CasADiCodegen.differentiable(f)`: forward and reverse rules for ChainRulesCore.jl |
| Julia functions on symbols | `inv(A, lsolver)` with a CasADi linear solver, `log2`, `exp2`, `abs2`, `SpecialFunctions.erf`, `SpecialFunctions.erfinv`; `LinearAlgebra.norm(x, p)` of a symbolic matrix or an array of symbols, elementwise, for every `p`; `LinearAlgebra.opnorm` with `p = 1`, `p = Inf`, and `p = 2` of a row or column |
| Julia array code on symbols | Sums, iteration, concatenation, broadcasting and arithmetic with arrays of symbols and numbers (see [Differences from CasADi's Python API](@ref)). Concatenating `SX` with `MX` throws `ArgumentError` |
| Forms of a generated function | Out of place and in place on `Array`, `SArray`, `MArray` in matrix shape; in place on `SparseMatrixCSC`; in place on vectors of nonzeros with `nonzeros = true` |
| Number types | `Float64`, `Float32`, ForwardDiff dual numbers; any real type with `nanmath = false` of `build_function` and `generate_julia` |
| Platforms | Tested on Linux (x86), macOS (ARM) and Windows (x86) |

!!! details "Full list of supported scalar operations"
    | Kind | Operations |
    |---|---|
    | Arithmetic | `+`, `-`, `*`, `/`, negation, reciprocal, square, twice (the product `2x`), `^` with any exponent, `sqrt`, `abs`, `sign`, `copysign`, `hypot` |
    | Exponential | `exp`, `log`, `expm1`, `log1p` |
    | Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
    | Rounding | `floor`, `ceil`, `fmod`, `remainder` |
    | Comparison and logic | `<`, `<=`, `==`, `!=`, `not`, `and`, `or`, `if_else_zero`, `fmin`, `fmax` |
    | Special | `erf`, `erfinv`, `printme` |

## Additions to the front end

`using CasADiCodegen` gives the exported names of CasADiNative.jl, with these changes:

- `solve` is the function of CommonSolve.jl, which the SciML packages also export, with
  methods for an `Opti`, a linear solver and a linear system whose matrix is an `SX`, `MX`
  or `DM`. A linear system whose matrix is a Julia array takes `casadi.solve`.
- `integrator`, `rootfinder` and `callback` are functions of the package that take a
  SciML algorithm or a Julia function, and pass every other call to CasADi.
- Julia arrays of symbols join concatenations and arithmetic, broadcasting applies to
  operands of different shapes and into Julia arrays, and symbolic matrices iterate and
  sum along a dimension. These are methods of Base and LinearAlgebra for the types of
  CasADiNative.jl, which depend on internal functions of CasADiNative.jl 0.2.
- `SparseMatrixCSC` of a `Sparsity`, `ODEProblem` of a `DaeBuilder` and
  `OptimizationProblem` of an `Opti` are methods of SparseArrays.jl and SciMLBase.jl for
  the types of CasADi, defined when those packages are loaded.

## Functions the package rejects, and what to do instead

Generated code never calls CasADi, so a CasADi function without a method in the
package is refused at build time with a message that names the function and the remedy.

| Function of CasADi in the graph | Remedy |
|---|---|
| Integrator `cvodes` or `idas`, rootfinder `kinsol` or `fast_newton`, solver of `nlpsol` or of `conic` (quadratic problem, which CasADi does not differentiate either) | A SciML solver through the option `solvers` (see [Run CasADi solver objects with SciML solvers](@ref)) |
| Integrator `rk` or `collocation` with an event function | A solver through `Solvers(overrides = ...)` |
| A callback made with `CasADiNative.callback`, whose object CasADi keeps to itself | `callback` of this package |
| `conic` with cone constraints; other classes such as a Functional Mock-up Unit (FMU) | None |
| Matrix 2-norm without expansion | None: CasADi cannot evaluate it either |

## Where results differ from CasADi

- The `newton` rootfinder ignores the option `constraints`, which the Newton method of
  CasADi does not use either. A singular Jacobian is an error, where CasADi can return the
  guess or numbers that are not finite. It solves each linear system by Gaussian elimination
  with row exchanges, or by sparse LU for a Jacobian of 16 rows or more with at most a
  quarter of its elements stored, where CasADi uses QR; the roots agree to rounding
  error.
- The elementary functions are those of Julia, where CasADi calls the C library of the
  platform. On Linux and macOS they agree to the last bits; the C library of Windows rounds
  `sin`, `cos`, `tan` and `pow` less closely, and differs from Julia at large arguments
  (`sin(1e300)`) and in the leading digits of tiny results (`sin(π)`). On ARM, the C
  compiler of CasADi fuses some products and sums into one rounding, so a routine read
  from its C code, such as `kron_contract`, can differ in the last bit. A power of `-0.0`
  with an odd whole exponent below -4096 or above 24576 gives `Inf` or `0.0`, where the C
  library gives `-Inf` or `-0.0`.
- CasADi converts a number to an integer, for the index of `conditional` and the place of
  an interpolant on an equidistant grid, with a cast of C, whose result for NaN or a value
  out of range depends on the processor; the generated code follows the processor that
  runs it.
- An operation outside its domain gives `NaN` through NaNMath.jl, as in CasADi;
  `nanmath = false` selects the Base functions, which throw. `erfinv` is
  `SpecialFunctions.erfinv`, whereas that of CasADi has a relative error up to 1e-4. For a
  power with an infinite number, NaNMath.jl follows the domain of the real power:
  `(-2)^Inf`, `(-1)^Inf` and `(-Inf)^0.5` give `NaN`, where the C library gives a number.
- With `expand = true` the code comes from the SX form that CasADi makes of an MX function.
  In that form a `conditional` with short circuit compares its index with each case, so an
  index that is not a whole number selects the default case, whereas the MX form rounds it
  toward zero.
- Determinant, inverse, and linear solve with a matrix below 8 rows use dense LU where
  CasADi uses sparse QR, so results agree to rounding error and a singular matrix gives
  `Inf` or `NaN` without an error. A linear solve with a sparse matrix of 8 rows or more
  uses the sparse QR of CasADi when its factors have fewer nonzeros than half the full
  matrix; for a tridiagonal matrix, measured once:

  | Rows | Sparse QR | Dense LU | CasADi virtual machine |
  |---|---|---|---|
  | 50 | 1.9 µs | 10.3 µs | 6.6 µs |
  | 200 | 7.8 µs | 143.7 µs | 12.3 µs |
- CasADi 3.8.2 returns a wrong value, read from other memory, for the sum into nonzeros
  at a fixed slice plus computed indices, the reverse derivative of a read such as
  `get_nz(v, false, Slice(1, 5, 2), i)`; the generated code gives the correct sum.
- CasADi 3.8.2 omits a part of the Jacobian of a linear solve `A \ b` in an MX graph: when
  `A` has a diagonal or triangular sparsity pattern and `b` does not depend on the same
  input, `jacobian` gives zero for the dependence on `A`. The generated code evaluates the
  graph that CasADi returns, so it gives the same zeros. `gradient` and `jtimes` are
  correct, and so is the Jacobian after `densify(A)`.
- The C code of CasADi 3.8.2 for `blazing_spline` can return zero at an inner knot that occurs
  several times. At the second knot, it returns another value than next to the knot, unless the
  first knot occurs at least four times. The generated code returns the limit from the right at
  both. It refuses a dimension with fewer than 8 knots, for which the C code reads outside its
  arrays. Dual numbers also have the derivatives of the spline by its coefficients and knots,
  for which CasADi gives zeros.
- CasADi 3.8.2 misses a `cvodes` event that falls on an output time, so the state does
  not jump there or later. The replacing code (see
  [Replace an integrator that has events](@ref)) applies the event and returns the state
  after it at that output time.

## Compiled external functions

Compiled code takes `Float64` only, so a call with ForwardDiff dual numbers gets its
derivatives from other functions of the same library, with the names that CasADi uses:
`jac_f`, the Jacobian blocks of `f`, or else `fwd1_f`, the derivative along one direction,
which is called once per partial. Nested dual numbers need the derivatives of those
functions too, for example `jac_jac_f`. A library without them throws an error that names
the missing functions.

CasADi writes only `f` unless it is told otherwise, so the derivatives are added when the C
code is generated:

```julia
generator = casadi.CodeGenerator("model.c")
casadi.add(generator, f)
casadi.add(generator, casadi.jacobian(f))
casadi.generate(generator)
```

A library written by hand gives `fwd1_f` the arguments of `f`, its results and one direction
per argument, in this order. Without sparsity functions for `fwd1_f`, its directions and results
have the sparsity patterns of the arguments and results of `f`. The library can use `jac_f` only
with `jac_f_sparsity_out`.

## Threads

Generated code calls no function of CasADi, so several threads can run it at the same time;
a replaced solver keeps one state per task. Building it is different: the CasADi library
that this package loads counts the references to its objects without a lock, so CasADi
calls, tracing and code generation must run on one thread. Julia can also free a CasADi
object on another thread while a session builds functions; `julia -t 1,0` starts a session
with one thread, where this cannot occur.

A compiled external function that keeps memory between calls must run on one thread at a
time. The C code that CasADi generates for such a function, for example an `ipopt` solver,
holds `CASADI_MAX_NUM_THREADS` memory objects, one by default. It gives them out without a
lock, so a larger number at compilation does not make calls from several threads safe. A
call that gets no memory object throws an error.
