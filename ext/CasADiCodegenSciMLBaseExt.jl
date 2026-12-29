module CasADiCodegenSciMLBaseExt

import CasADiCodegen
import SciMLBase
import StaticArrays
import LinearAlgebra
using CasADiCodegen.Codegen: @requires, @ensures

"""
    Solver

The Julia function `(x0, q) -> final state` that integrates `rhs` from `t0` to `tf` with
the SciML algorithm `alg`. With `free`, the run is from zero to `q[end] - q[end-1]`.

Each task keeps one solver state per number type and uses it again at each call, so later
calls allocate little memory. The result is the state vector of that solver, which the
next call in the same task overwrites.

A solver chooses other steps for a number type that carries derivatives, so its values differ
by about the tolerances. With `plain_values`, the values of such a call are those of the call
with the plain numbers, which costs a second integration: the order of the events that follow
an arc then depends on the values only (see `EventSolver`).
"""
struct Solver{F,A,O}
    name::String
    rhs::F
    alg::A
    t0::Float64
    tf::Float64
    free::Bool
    specialize::DataType
    options::O
    plain_values::Bool
end

span(s::Solver, q, ::Type{T}) where {T} = s.free ? (zero(T), T(q[end]) - T(q[end-1])) : (T(s.t0), T(s.tf))

# The solver state of this task for the number type `T`. The first call makes
# it from the actual inputs, so that the solver finds its first step there.
# A solver keeps the direction of time of its first run, so the runs backward
# with free times have a state of their own.
function state(s::Solver, ::Type{T}, x0, q) where {T}
    t0, tf = s.free ? span(s, q, T) : (s.t0, s.tf)
    get!(task_local_storage(), s.free && tf < t0 ? (s, T, :backward) : (s, T)) do
        tf == t0 && (tf = t0 + one(tf))          # an arc of no length makes no first step
        u0, q0 = copyto!(Vector{T}(undef, length(x0)), x0), copyto!(Vector{T}(undef, length(q)), q)
        make_state(s, CasADiCodegen.Codegen.consistent!(u0, s.rhs, q0, t0), q0, t0, tf)
    end
end

# The option of a solver that takes the algebraic states as they are: `consistent!` makes them satisfy their equations
# at the start and after each jump. The check of the solver would refuse the state of an event, whose algebraic
# states come from the interpolation of a step, when the tolerance is tight.
const PREPARED = (; initializealg = SciMLBase.NoInit())

make_state(s, u0::Vector, q0::Vector, t0, tf) = make_state(s, s.specialize, u0, q0, t0, tf)

# The form of specialization is an argument, so that Julia knows the type of the state from the types alone.
function make_state(s::Solver, ::Type{S}, u0::Vector, q0::Vector, t0, tf) where {S}
    problem = SciMLBase.ODEProblem{true,S}(problem_function(s.rhs, S), u0, (t0, tf), q0)
    SciMLBase.init(problem, s.alg; save_everystep = false, save_start = false, save_end = false, PREPARED..., s.options...)
end

"The right side for a SciML problem: itself, or a SciML function with the mass matrix of a model with algebraic states."
problem_function(rhs, ::Type) = rhs
problem_function(rhs::CasADiCodegen.Codegen.RightSide{F,Vector{Float64}}, ::Type{S}) where {F,S} =
    SciMLBase.ODEFunction{true,S}(rhs; mass_matrix = LinearAlgebra.Diagonal(rhs.mass))

# The inputs go to the vectors of the state, so that the run is one method for each solver,
# whatever arrays the generated code gives, and the cache on disk can hold its machine code.
function integrate!(state, s::Solver, x0, q)
    copyto!(state.sol.prob.u0, x0)
    copyto!(state.p, q)
    CasADiCodegen.Codegen.consistent!(state.sol.prob.u0, s.rhs, state.p, span(s, state.p, typeof(state.t))[1])
    run!(state, s)
end

"""
    restart!(integrator, u0, options; t0, tf)

Reinitialize `integrator` at the state `u0` and the time `t0` toward `tf`, with the first
step of a new solve: the step `dt` of `options`, or else the automatic one. An event changes
the proposed step, which `SciMLBase.reinit!` keeps, so without the restart a run would
depend on the runs before it. For the same reason the largest step is that of a new solve:
`dtmax` of `options`, or else the length of the run.
"""
function restart!(integrator, u0, options; t0, tf)
    dt = get(options, :dt, zero(integrator.dt))
    haskey(options, :dtmax) || (integrator.opts.dtmax = tf - t0)
    SciMLBase.set_proposed_dt!(integrator, dt)
    iszero(dt) || (integrator.dt = integrator.tdir * abs(dt))
    # With no step in the options, the proposed step is zero, and `reinit!` finds the automatic one. A callback can
    # shorten the step as it starts, so nothing changes the step after this call.
    SciMLBase.reinit!(integrator, u0; t0, tf)
    integrator
end

function run!(state, s::Solver)
    x0 = state.sol.prob.u0
    t0, tf = span(s, state.p, typeof(state.t))
    t0 == tf && return copyto!(state.u, x0)
    # An arc between two events at the same time is too short for the steps of a solver, and has the derivatives by its times.
    almost_equal(t0, tf) && return copyto!(state.u, small_step(s.rhs, x0, state.p, t0, tf - t0))
    stop = solver_time(tf)
    restart!(state, x0, s.options; t0, tf = stop)
    SciMLBase.solve!(state)
    code = state.sol.retcode
    SciMLBase.successful_retcode(code) || error("integrator \"$(s.name)\": the solver stopped with the return code $code")
    derivative_order(typeof(tf)) > 1 && copyto!(state.u, small_step(s.rhs, state.u, state.p, stop, tf - stop))
    state.u
end

"""
    solver_time(t) -> time

Return the time of a run of the solver for the time `t`: without its derivatives when they are
of order two or more. An implicit solver divides by its step, and the second derivative of `1 / dt`
grows with `1 / dt^3`, so that the rounding errors of a short run exceed the tolerances. One
`small_step` of no length then gives the state the derivatives by the time.
"""
solver_time(t::T) where {T} = derivative_order(T) > 1 ? T(SciMLBase.value(t)) : t

"The number of floating-point steps of the time below which a run is one step of `small_step`."
const SHORT_RUN = 1024

"True when a run from `t0` to `tf` has no length, or at most `SHORT_RUN` floating-point steps of the time."
function almost_equal(t0, tf)
    from, to = SciMLBase.value(t0), SciMLBase.value(tf)
    abs(to - from) <= SHORT_RUN * eps(max(abs(from), abs(to)))
end

"""
    small_step(rhs, u, q, t, dt) -> later

Return the state at the time `t + dt` from the state `u` at `t`, with one step of the classical
Runge-Kutta method. It is for a `dt` that is zero, or almost zero, as a plain number. When
`dt` carries derivatives, such as a dual number, they are exact to order four.
"""
function small_step(rhs, u, q, t, dt)
    moved(flow, h) = CasADiCodegen.Codegen.consistent!(u .+ h .* flow, rhs, q, t + h)
    rate(v, h) = (flow = similar(v); rhs(flow, v, q, t + h); flow)
    k1 = rate(u .+ zero(dt), zero(dt))
    k2 = rate(moved(k1, dt / 2), dt / 2)
    k3 = rate(moved(k2, dt / 2), dt / 2)
    k4 = rate(moved(k3, dt), dt)
    moved((k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6, dt)
end

function (s::Solver)(x0, q)
    T = promote_type(eltype(x0), eltype(q))
    u = integrate!(state(s, T, x0, q), s, x0, q)
    s.plain_values && derivative_order(T) > 0 || return u
    values = s(SciMLBase.value.(x0), SciMLBase.value.(q))
    for _ in 1:2
        # Loop invariant: `u` keeps its derivatives, and its values come nearer to `values`; the second sum removes the rounding of the first.
        u .+= values .- SciMLBase.value.(u)
    end
    u
end

"""
    GridSolver

The solver of an integrator over a grid of times (see `CasADiCodegen.Codegen.ode_grid`): it
integrates `rhs` from `t0` through `times` with the SciML algorithm `alg`, in one run.

- `(x0, q) -> path`: the states at the `times`, where the solver stops (`tstops`),
  the first state at all the times, then the second one, and so on.
- `(x0, q, jump!) -> u`: the solver stops at each of the `times` (`tstops`), calls
  `jump!(u, k)` there, and goes on from the changed state; `u` is the state at the last time.

Each task keeps one solver state per number type and form, as `Solver` does, and the
result is memory of that state.
"""
struct GridSolver{F,A,O}
    name::String
    rhs::F
    alg::A
    t0::Float64
    times::Vector{Float64}
    specialize::DataType
    options::O
end

function grid_state(s::GridSolver, ::Type{T}, x0, q, jumps::Bool) where {T}
    get!(task_local_storage(), (s, T, jumps)) do
        u0, q0 = copyto!(Vector{T}(undef, length(x0)), x0), copyto!(Vector{T}(undef, length(q)), q)
        make_grid_state(s, s.specialize, u0, q0, jumps)
    end
end

function make_grid_state(s::GridSolver, ::Type{S}, u0::Vector{T}, q0::Vector, jumps::Bool) where {S,T}
    problem = SciMLBase.ODEProblem{true,S}(problem_function(s.rhs, S), u0, (T(s.t0), T(s.times[end])), q0)
    integrator = jumps ?
        SciMLBase.init(problem, s.alg; tstops = s.times, save_everystep = false, save_start = false, save_end = false, PREPARED..., s.options...) :
        # The solver stops at each time: the error of the interpolant between two steps is not
        # under the control of the tolerances, and an adjoint gradient multiplies it.
        SciMLBase.init(problem, s.alg; saveat = s.times, tstops = s.times, save_everystep = false, save_start = false, PREPARED..., s.options...)
    (; integrator, path = Vector{T}(undef, length(u0) * length(s.times)))
end

function restart!(integrator, s::GridSolver, x0, q)
    u0 = integrator.sol.prob.u0
    copyto!(u0, x0)
    copyto!(integrator.p, q)
    restart!(integrator, u0, s.options; t0 = integrator.sol.prob.tspan[1], tf = integrator.sol.prob.tspan[2])
end

function (s::GridSolver)(x0, q)
    state = grid_state(s, promote_type(eltype(x0), eltype(q)), x0, q, false)
    sample!(state.integrator, state.path, s, x0, q)
end

function sample!(integrator, path, s::GridSolver, x0, q)
    SciMLBase.solve!(restart!(integrator, s, x0, q))
    code = integrator.sol.retcode
    SciMLBase.successful_retcode(code) || error("integrator \"$(s.name)\": the solver stopped with the return code $code")
    saved, n, N = integrator.sol.u, length(x0), length(s.times)
    @ensures length(saved) == N "integrator \"$(s.name)\": the solver must save the state at each of the $N times; do not give saveat or save_start"
    for k in 1:N, i in 1:n
        path[(i-1)*N+k] = saved[k][i]
    end
    path
end

function (s::GridSolver)(x0, q, jump!)
    state = grid_state(s, promote_type(eltype(x0), eltype(q)), x0, q, true)
    jumped!(state.integrator, s, x0, q, jump!)
end

function jumped!(integrator, s::GridSolver, x0, q, jump!)
    restart!(integrator, s, x0, q)
    direction = sign(s.times[end] - s.t0)
    for (k, stop) in enumerate(s.times)
        # Loop invariant: the state of `integrator` follows the calls of `jump!` at the times before `k`.
        while direction * (stop - integrator.t) > 0
            SciMLBase.step!(integrator)
            code = integrator.sol.retcode
            code in (SciMLBase.ReturnCode.Default, SciMLBase.ReturnCode.Success) ||
                error("integrator \"$(s.name)\": the solver stopped with the return code $code")
        end
        jump!(integrator.u, k)
        SciMLBase.derivative_discontinuity!(integrator, true)
    end
    integrator.u
end

"""
    integrator(name, alg, dae, t0, tf; keywords...) -> CasADiCodegen.Function
    integrator(name, alg, dae, t0, times::AbstractVector; keywords...) -> CasADiCodegen.Function
    integrator(name, alg, dae; keywords...) -> CasADiCodegen.Function

Make a CasADi function that integrates an ordinary differential equation with the SciML
algorithm `alg`, for example `Vern9()` of OrdinaryDiffEqVerner.jl. CasADi differentiates
it to any order. The times select the form of the function; `p` is absent when the model
has no parameters, and a model with quadratures returns them as a second result.

| Call                                    | Function           | Result                                        |
|-----------------------------------------|--------------------|-----------------------------------------------|
| `integrator(name, alg, dae, t0, tf)`    | `F(x0, p)`         | the state at `tf`                             |
| `integrator(name, alg, dae, t0, times)` | `F(x0, p)`         | a matrix; column `k` is the state at `times[k]` |
| `integrator(name, alg, dae)`            | `G(x0, p, t0, tf)` | the state at `tf`, also differentiable by the times |

`dae` is a dictionary as for CasADi's integrators: the state `"x"` and its derivative
`"ode"`, dense columns, and optionally the parameters `"p"`, the time `"t"` and the
integrands `"quad"`. With free times, `"zero"` is a column of event functions and
`"transition"` the state after an event, one column or one column per event function.
The times are finite, `t0` and `tf` differ with fixed times, and the times of `times` may
come in any order on both sides of `t0`. `options` must not hold a saving option, such as
`saveat` or `tstops`.

With an event function, the function returns the state at the event, the quadratures,
and the event time `te` (a vector for `events > 1`); with several event functions, the
index `ie` of the function of each event; with `exact = false`, the number `ne` of events,
where a missing event has the time `tf` and the index 0. A zero at the initial time is not
an event. Event functions that change their sign at the same time are successive events at
that time, and the transition of one comes before the next. They come in the order of the
computed times, which have the error of the tolerances, and in the order of the elements when
those are equal. Either order is thus possible, which changes the state after both only when
their transitions give another result in the other order. Dual numbers through the generated
code take the order of the call with plain numbers. See [Stop at an event](@ref events).

# Keywords
- `specialize = SciMLBase.FullSpecialize`: with `SciMLBase.AutoSpecialize` the solver is
  compiled once for all integrators, and the runs are slower.
- `adjoint = false`: with `true`, a reverse derivative comes from the adjoint equations,
  integrated back from the final time.
- `mass`: the diagonal of the mass matrix of a model with algebraic states, 0 for an
  algebraic state; its element of `"ode"` is a residual, and its initial value a guess.
  `alg` must accept a mass matrix, as `Rodas5P()` does. Not with a vector of times.
- `direction = 0`: the sign change of `"zero"` that is an event: any with 0, upward with
  1, downward with -1.
- `interp_points = 10`: the points of each step, besides its end, at which the solver
  looks for a sign change.
- `events = 1`, `terminal = true`, `exact = true`: the number of events to pass; whether
  the integration ends at the last one or applies its transition and goes on to `tf`;
  whether fewer events before `tf` throw, or `events` is an upper bound.
- `nonsmooth = :warn`: a switch on the state in `"ode"` or `"quad"`, such as a comparison,
  `sign` or `abs`, gives a warning when the integrator is built, an `ArgumentError` with
  `:error`, or nothing with `:ignore`: its derivatives miss the jump at the switching time
  (see [Get correct derivatives from a model with switches](@ref discontinuities)).
- `modes = nothing`, `switches = nothing`, `switch_times = false`: a model that switches
  between modes, `m => S`, with `"ode"` using the modes `m` in place of the signs of the
  switching functions `S`; an upper bound on the switches per interval; and the switch
  times `ts`, indices `is` and count `ns` as further results. The derivatives then have
  the jump at each switch; see [Locate the switches exactly with `modes`](@ref).
- `options...`: options of the solver, for example `abstol`, `reltol` and `maxiters`. A
  vector `abstol` or `reltol` has one element per state, then one per quadrature; the
  derivatives of a state have its tolerance. It needs `adjoint = false` and no `modes`. A
  `callback` acts after that of the event function, in each integration: the search for an
  event, the state at the event and the derivatives, whose integration has the
  sensitivities after the state in `u`. The derivatives are correct for a callback that
  does not change `u`, that multiplies all of `u` by a constant, or that adds a constant to
  a state. After another change of the state, such as its square, they are wrong with no
  error; use `"transition"` for it.

Throws an `ArgumentError` when the integrator is built for a vector tolerance of another
length, or with `adjoint` or `modes`, for `modes` without `switches` or
the reverse, for `switch_times` or `mass` with a vector of times, and with
`nonsmooth = :error` for a switch on the state. A call throws when fewer than `events`
events come with `exact = true`, when more switches come than `switches`, and when the
flow slides on a switching surface.

See [Integrate a differential equation](@ref).

# Examples
```julia
using CasADiCodegen
using OrdinaryDiffEqVerner: Vern9

x = MX.sym("x", 4)
mu = MX.sym("mu")
r3 = (x[1]^2 + x[2]^2)^1.5
ode = vcat(x[3], x[4], -mu * x[1] / r3, -mu * x[2] / r3)
model = Dict("x" => x, "p" => mu, "ode" => ode)
F = integrator("F", Vern9(), model, 0.0, 3.0; abstol = 1e-13, reltol = 1e-13)

x0 = MX.sym("x0", 4)
p = MX.sym("p")
xf = F(x0, p)
f = CasadiFunction("f", [x0, p], [xf, jacobian(xf, x0)])
```
"""
function CasADiCodegen.integrator(name::AbstractString, alg::SciMLBase.AbstractODEAlgorithm, dae, t0::Real, tf::Real;
                           specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                           adjoint::Bool = false, mass::AbstractVector{<:Real} = Float64[], nonsmooth::Symbol = :warn,
                           modes::Union{Nothing,Pair} = nothing, switches::Union{Nothing,Integer} = nothing, switch_times::Bool = false, options...)
    check_modes(name, modes, switches, switch_times)
    @requires modes === nothing || !any(v -> v isa AbstractVector, tolerances(values(options))) "integrator \"$name\": abstol and reltol must be numbers with modes, not vectors"
    modes === nothing || return CasADiCodegen.Codegen.mode_integrator(name, dae, modes, free_solver(name, alg, specialize, options, 0, event_count(dae, modes) > 1),
        event_solver(name, alg, 0, 10, specialize, options, true, 0); span = (t0, tf), switches, switch_times, adjoint, mass = Vector{Float64}(mass), nonsmooth)
    N = check_tolerances(name, dae, values(options), adjoint)
    # The adjoint equations run backward, on the solver with free times.
    make_solver(rhs, n, m) = adjoint ? Solver(String(name), rhs, alg, NaN, NaN, true, specialize, values(options), false) :
                                       Solver(String(name), rhs, alg, Float64(t0), Float64(tf), false, specialize, state_options(values(options), n, N), false)
    CasADiCodegen.Codegen.ode_integrator(name, dae, t0, tf, make_solver; adjoint, mass = Vector{Float64}(mass), nonsmooth)
end

function CasADiCodegen.integrator(name::AbstractString, alg::SciMLBase.AbstractODEAlgorithm, dae, t0::Real, times::AbstractVector{<:Real};
                           specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                           adjoint::Bool = false, mass::AbstractVector{<:Real} = Float64[], nonsmooth::Symbol = :warn,
                           modes::Union{Nothing,Pair} = nothing, switches::Union{Nothing,Integer} = nothing, switch_times::Bool = false, options...)
    @requires isempty(mass) "integrator \"$name\": mass is not supported with a vector of times"
    @requires !any(in(keys(options)), (:saveat, :tstops, :save_start, :save_end, :save_everystep, :save_idxs)) "integrator \"$name\": the times give saveat and tstops; do not pass saving options"
    check_modes(name, modes, switches, switch_times)
    @requires modes === nothing || !any(v -> v isa AbstractVector, tolerances(values(options))) "integrator \"$name\": abstol and reltol must be numbers with modes, not vectors"
    modes === nothing || return CasADiCodegen.Codegen.mode_integrator(name, dae, modes, free_solver(name, alg, specialize, options, 0, event_count(dae, modes) > 1),
        event_solver(name, alg, 0, 10, specialize, options, true, 0); span = (t0, times), switches, switch_times, adjoint, nonsmooth)
    N = check_tolerances(name, dae, values(options), adjoint)
    make_solver(rhs, n, m, start, stops) = GridSolver(String(name), rhs, alg, start, stops, specialize, state_options(values(options), n, N))
    CasADiCodegen.Codegen.ode_grid(name, dae, t0, times, make_solver; adjoint, nonsmooth)
end

function CasADiCodegen.integrator(name::AbstractString, alg::SciMLBase.AbstractODEAlgorithm, dae;
                           specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                           direction::Integer = 0, interp_points::Integer = 10, adjoint::Bool = false,
                           events::Integer = 1, terminal::Bool = true, exact::Bool = true, mass::AbstractVector{<:Real} = Float64[],
                           nonsmooth::Symbol = :warn, modes::Union{Nothing,Pair} = nothing, switches::Union{Nothing,Integer} = nothing,
                           switch_times::Bool = false, options...)
    @requires direction in (-1, 0, 1) "integrator \"$name\": the direction of the event must be -1, 0 or 1; got $direction"
    @requires interp_points >= 0 "integrator \"$name\": interp_points must not be negative; got $interp_points"
    check_modes(name, modes, switches, switch_times)
    @requires modes === nothing || !any(v -> v isa AbstractVector, tolerances(values(options))) "integrator \"$name\": abstol and reltol must be numbers with modes, not vectors"
    N = check_tolerances(name, dae, values(options), adjoint)
    make_solver = free_solver(name, alg, specialize, options, N, event_count(dae, modes) > 1)
    @requires haskey(dae, "zero") || (events == 1 && terminal && exact) "integrator \"$name\": events, terminal and exact need an event function, \"zero\""
    make_event = event_solver(name, alg, direction, interp_points, specialize, options, exact, N)
    modes === nothing || return CasADiCodegen.Codegen.mode_integrator(name, dae, modes, make_solver, make_event; switches, switch_times,
                                                                      events, terminal, exact, adjoint, mass = Vector{Float64}(mass), nonsmooth)
    haskey(dae, "zero") || return CasADiCodegen.Codegen.ode_integrator(name, dae, make_solver; adjoint, mass = Vector{Float64}(mass), nonsmooth)
    CasADiCodegen.Codegen.ode_event(name, dae, make_solver, make_event; adjoint, events, terminal, exact, mass = Vector{Float64}(mass), nonsmooth)
end

check_modes(name, modes, switches, switch_times) =
    @requires modes !== nothing || (switches === nothing && !switch_times) "integrator \"$name\": switches and switch_times need modes"

"The tolerances among the `options` of a solver."
tolerances(options::NamedTuple) = (get(options, :abstol, nothing), get(options, :reltol, nothing))

"""
    check_tolerances(name, dae, options, adjoint) -> N

Return the number `N` of states and quadratures of `dae`. Throws an `ArgumentError` for a
tolerance in `options` that is a vector with a length other than `N`, or a vector with
`adjoint`: the adjoint equations have states of other kinds, with no tolerance in the vector.
"""
function check_tolerances(name, dae, options::NamedTuple, adjoint::Bool)
    N = size(dae["x"], 1) + (haskey(dae, "quad") ? size(dae["quad"], 1) : 0)
    for tolerance in tolerances(options)
        tolerance isa AbstractVector || continue
        @requires !adjoint "integrator \"$name\": abstol and reltol must be numbers with adjoint = true, not vectors"
        @requires length(tolerance) == N "integrator \"$name\": a vector abstol or reltol must have $N elements, one per state and then one per quadrature; got $(length(tolerance))"
    end
    N
end

"""
    state_options(options, n, N) -> NamedTuple

Return the `options` for a solver with `n` states, from those for the `N` states and
quadratures of the model (see `check_tolerances`). A tolerance that is a vector is repeated
for each column of sensitivities, which has `N` rows, and loses the elements of the
quadratures for the search of an event, which integrates the states only.
"""
function state_options(options::NamedTuple, n::Integer, N::Integer)
    any(v -> v isa AbstractVector, tolerances(options)) || return options
    @requires n < N || n % N == 0 "a solver with $n states has no tolerances from a vector of $N elements"
    fit(v) = v isa AbstractVector ? (n < N ? v[1:n] : repeat(v, n ÷ N)) : v
    names = filter(in(keys(options)), (:abstol, :reltol))
    merge(options, NamedTuple{names}(map(name -> fit(options[name]), names)))
end

"""
The `make_solver` of an integrator with free times (see `CasADiCodegen.Codegen.ode_integrator`), for a
model with `N` states and quadratures (see `state_options`). `plain_values` is that of `Solver`.
"""
free_solver(name, alg, specialize, options, N, plain_values::Bool) =
    (rhs, n, m) -> Solver(String(name), rhs, alg, NaN, NaN, true, specialize, state_options(values(options), n, N), plain_values)

"The number of event functions of the model `dae`, with the switching functions of its `modes`."
event_count(dae, modes) = (haskey(dae, "zero") ? size(dae["zero"], 1) : 0) + (modes === nothing ? 0 : size(modes.second, 1))

"""
The `make_event` of an integrator with an event function (see `CasADiCodegen.Codegen.ode_event`), whose
sixth argument is the number of switches of a model with modes, which need a search that may find no event.
"""
function event_solver(name, alg, direction, interp_points, specialize, options, exact, N)
    # Without full specialization the solver does not know the type of the event function,
    # so that it compiles once for all integrators with an event.
    crossing(zero) = specialize === SciMLBase.FullSpecialize ? Crossing(zero) : Crossing{Any}(zero)
    (rhs, zero, n, m, k, switching = 0) -> EventSolver(String(name), rhs, crossing(zero), alg, Int(direction), Int(interp_points), specialize,
                                                       state_options(values(options), n, N), k, exact && switching == 0, Int(switching))
end

"""
    Crossing(zero)

The event function `zero((out,), (u, q, (t,)))` of an integrator as the condition of a SciML
callback: `(u, t, integrator)` for one element, and `(out, u, t, integrator)` for several.
"""
struct Crossing{Z}
    zero::Z
end
(c::Crossing)(u, t, integrator) = (T = promote_type(eltype(u), typeof(t)); number(c.zero, T, (u, integrator.p, (t,)))::T)
(c::Crossing)(out, u, t, integrator) = (c.zero((out,), (u, integrator.p, (t,))); nothing)

"""
    EventSolver

The Julia function `(z0, x0, p, before, t0, tf) -> (te, i)`, or the same without `p`, that
integrates `rhs` from `t0` toward `tf` with the SciML algorithm `alg` and returns the time of
the first event, where an element of the event function `zero` changes its sign, and the
place `i` of that element, from 1. The second element of the guess `z0` is the place of the
event at `t0`, or 0 when the search does not start at an event (see `near_surface!`). With
`exact`, a call throws
when no event comes before `tf`; otherwise it returns `(tf, 0)`. A call throws when the
solver stops before `tf` for another reason, such as `maxiters`.

`before` holds the elements of `zero` at the state before the transition of the event at `t0`.
That state comes from another integration than the search that found the event, so its elements
that are zero in the search have the difference of the two integrations here. This difference can
be much larger than the tolerances at `x0`, for example for a coordinate that was large
earlier. The search takes an element within `BEFORE_MARGIN` times that difference as on its surface.

`direction` selects the change of sign: any with 0, from negative to positive with 1, and
from positive to negative with -1. The last `switching` elements, the switches of a model
with modes, change their sign from positive to negative only. The solver looks for the
change at `interp_points` points of each step and at its end. `width` is the number of
elements of `zero`.

With more than one element, the result is `(te, i, key)` and the guess has the `key` of the
search that found the event at `t0`, or 0. When several elements change their sign at the
same time, each of them is an event at that time: a search that starts at an event returns the
next one of them at once, from the record that `key` names (see `record_event!`). The elements
come in the order of their computed times, and in the order of their places when the computed
times are equal. For a number type that carries derivatives, the search runs on the plain
numbers, so that the order depends on the values only, and `event_derivatives` adds the
derivatives.

Each task keeps one solver state per number type and per direction of time, as `Solver` does.
"""
struct EventSolver{F,Z,A,O}
    name::String
    rhs::F
    zero::Z
    alg::A
    direction::Int
    interp_points::Int
    specialize::DataType
    options::O
    width::Int
    exact::Bool
    switching::Int
end

function (s::EventSolver)(guess, x0, rest...)
    q = length(rest) == 4 ? rest[1] : CasADiCodegen.Codegen.NO_PARAMETERS
    T = float(promote_type(eltype(guess), eltype(x0), eltype(q), eltype(rest[end-1]), eltype(rest[end])))
    t0, tf = T(rest[end-1][1]), T(rest[end][1])
    if s.width > 1 && derivative_order(T) > 0
        plain(v) = SciMLBase.value.(v)
        found = s(plain(guess), plain(x0), plain(q), plain(rest[end-2]), plain(rest[end-1]), plain(rest[end]))
        te = iszero(found[2]) ? tf : event_derivatives(s, T, x0, q, t0, tf, found)
        return StaticArrays.SVector{3,T}(te, found[2], found[3])
    end
    if SciMLBase.value(tf) != SciMLBase.value(t0)
        state = search_state!(s, T, x0, q, t0, tf)
        state.before .= SciMLBase.value.(rest[end-2])
        # The second element of the guess is the place of the event at `t0`, or 0 when there is none.
        previous = something(findfirst(j -> abs(guess[2] - j) < 0.5, 1:s.width), 0)
        if s.width == 1
            run!(state, s, t0, tf, previous) && return StaticArrays.SVector{2,T}(event_time(state, s, T), T(state.place[]))
        else
            state.key[] = previous > 0 ? Float64(guess[3]) : 0.0
            key = search_key(T, state, t0, tf, previous)
            run!(state, s, t0, tf, previous) &&
                return StaticArrays.SVector{3,T}(state.integrator.t, T(state.place[]), T(record_event!(state, s, key)))
        end
    end
    s.exact && error("integrator \"$(s.name)\": no event between the initial time $t0 and the final time $tf")
    s.width == 1 ? StaticArrays.SVector{2,T}(tf, zero(T)) : StaticArrays.SVector{3,T}(tf, zero(T), zero(T))
end

# The solver state of this task for the number type `T` and the direction of time, with the inputs of a search.
function search_state!(s::EventSolver, ::Type{T}, x0, q, t0, tf) where {T}
    state = get!(task_local_storage(), tf < t0 ? (s, T, :backward) : (s, T)) do
        u0, q0 = copyto!(Vector{T}(undef, length(x0)), x0), copyto!(Vector{T}(undef, length(q)), q)
        make_state(s, CasADiCodegen.Codegen.consistent!(u0, s.rhs, q0, t0), q0, t0, tf)
    end
    integrator = state.integrator
    copyto!(integrator.sol.prob.u0, x0)
    copyto!(integrator.p, q)
    CasADiCodegen.Codegen.consistent!(integrator.sol.prob.u0, s.rhs, integrator.p, t0)
    state
end

"""
    search_key(T, state, t0, tf, previous) -> key

Return the number that names the record of a search (see `record_event!`): a hash of all that
the result of the search depends on. Two trajectories with an event at the same time then have
records of their own, and a search gives the same number each time. The number is a positive
integer that the number type `T` holds, at most 2^51, so that `floor(key + 0.5)` is exact.
"""
function search_key(::Type{T}, state, t0, tf, previous::Int) where {T}
    integrator = state.integrator
    bits = hash(integrator.sol.prob.u0, hash(integrator.p, hash(state.before, hash((t0, tf, previous, state.key[])))))
    Float64(T((bits >> 13) | 1))
end

"""
    event_derivatives(s::EventSolver, T, x0, q, t0, tf, found) -> te

Return the time `found[1]` of the event of the element `found[2]` with the derivatives of the
number type `T`: those of the root of that element on the trajectory from `x0` at `t0`, which a
run without a search for events integrates to that time (see `event_time`).
"""
function event_derivatives(s::EventSolver, ::Type{T}, x0, q, t0, tf, found) where {T}
    state = search_state!(s, T, x0, q, t0, tf)
    integrator, te = state.integrator, T(found[1])
    state.start[], state.place[] = t0, Int(found[2])
    # An event at the start of the run has the state there. Two equal times can carry different derivatives.
    at_once = found[1] == SciMLBase.value(t0)
    short = !at_once && almost_equal(t0, te)
    if short
        # The solver has no step for this length (see `Solver`).
        restart!(integrator, small_step(s.rhs, integrator.sol.prob.u0, integrator.p, t0, te - t0), s.options; t0 = te, tf = te + (tf - t0))
    elseif at_once
        restart!(integrator, integrator.sol.prob.u0, s.options; t0, tf)
    else
        start, u0 = solver_time(t0), integrator.sol.prob.u0
        derivative_order(T) > 1 && (u0 = small_step(s.rhs, u0, integrator.p, t0, start - t0))
        restart!(integrator, u0, s.options; t0 = start, tf = te)
    end
    if !(at_once || short)
        SciMLBase.solve!(integrator)
        code = integrator.sol.retcode
        SciMLBase.successful_retcode(code) && SciMLBase.value(integrator.t) == found[1] ||
            error("integrator \"$(s.name)\": the integration to the event at the time $(found[1]) stopped at the time $(SciMLBase.value(integrator.t)) with the return code $code")
    end
    event_time(state, s, T)
end

"""
    event_time(state, s::EventSolver, T)

Return the time of the event that ended the run of `state`; `state.integrator.u` and
`state.integrator.t` are then the state and the time of the event, and `state.place[]` the
element of the event function that changed its sign. For a number type without derivatives the
result is the time of the solver.

The root search of the solver does not give exact derivatives for a number type that
carries them, such as a dual number. For such a type, one Newton step on that element of
the event function along the trajectory makes the derivatives those of the implicit
function. The value does not change, because the element is zero there. Its slope comes
from a finite difference, which is sufficient because it multiplies a residual that is
almost zero. A number type that carries derivatives to the order `k > 1`, such as nested
dual numbers, takes `k` more of these steps, each with the state at the last time: every step
multiplies the error of the higher derivatives by the relative error of the slope.
"""
event_time(state, s::EventSolver, ::Type{Float64}) = state.integrator.t
function event_time(state, s::EventSolver, ::Type{T}) where {T}
    integrator = state.integrator
    u, t = integrator.u, integrator.t
    flow = similar(u)
    s.rhs(flow, u, integrator.p, t)
    h = T(time_step(t))
    residual = element(s, state, u, t)
    # The rows of the algebraic states hold residuals, so those states follow from their equations at the later time.
    moved = CasADiCodegen.Codegen.consistent!(u .+ h .* flow, s.rhs, integrator.p, t + h)
    slope = (element(s, state, moved, t + h) - residual) / h
    # The element is zero to the tolerances only at the start of the run, and where another run found the event.
    offset = s.width > 1 || SciMLBase.value(t) == SciMLBase.value(state.start[]) ? SciMLBase.value(residual) : zero(Float64)
    te = t - (residual - offset) / slope
    order = derivative_order(T)
    order > 1 || return te
    for _ in 1:order
        # Loop invariant: `te` is the root to the order one, and each step makes the higher derivatives more accurate.
        te -= (element(s, state, small_step(s.rhs, u, integrator.p, t, te - t), te) - offset) / slope
    end
    te
end

"The order of the derivatives that the number type `T` carries: the number of its nested dual numbers, and 0 for a plain number."
derivative_order(::Type{T}) where {T} = (V = SciMLBase.value(T); V === T ? 0 : 1 + derivative_order(V))

"""
    time_step(t) -> Float64

Return the step of a finite difference from the time `t`: the square root of the spacing of
the numbers at `t`, or at 1 for a smaller `t`. It is a multiple of that spacing, so that
rounding does not change the time after the step.
"""
function time_step(t)
    spacing = eps(Float64(max(1, abs(SciMLBase.value(t)))))
    round(sqrt(spacing) / spacing) * spacing
end

"The element of the event function that ended the run of `state`, at the state `u` and the time `t`."
element(s::EventSolver, state, u, t) = s.width == 1 ? s.zero(u, t, state.integrator) :
    (values = similar(u, promote_type(eltype(u), typeof(t)), s.width); s.zero(values, u, t, state.integrator); values[state.place[]])

"""
    run!(state, s::EventSolver, t0, tf, previous = 0) -> Bool

Integrate from `t0` toward `tf`: true when an event ended the run, false when the run
reached `tf`. `previous` is the place of the event at `t0`, or 0 (see `near_surface!`).
Throws an error for any other end of the run, such as `maxiters`, and when the solver missed
an event soon after `t0` (see `leave_surface!`).
"""
function run!(state, s::EventSolver, t0, tf, previous::Int = 0)
    integrator, near = state.integrator, state.near
    state.start[], state.place[] = t0, 0
    restart!(integrator, integrator.sol.prob.u0, s.options; t0, tf)
    state.scale .= abs.(SciMLBase.value.(integrator.u))
    s.width > 1 && next_at_once!(state, s, t0, previous) && return true
    # An element that leaves its surface can come back at once, and that second change of its sign is an event.
    returns(j) = j > s.width - s.switching ? near[j] == 1 : near[j] != 0 && s.direction != near[j]
    near_surface!(near, s.zero.zero, s.rhs, integrator, j -> true; far = true)
    any(returns, eachindex(near)) && returns_soon(s.zero.zero, s.rhs, integrator, s.width, returns) && short_step!(integrator, integrator.dt)
    near_surface!(near, s.zero.zero, s.rhs, integrator, j -> (j == previous || state.cluster[j] != 0) && j <= s.width - s.switching; state.before)
    # The return code after a step is `Success` when the run can continue.
    continues() = integrator.sol.retcode in (SciMLBase.ReturnCode.Default, SciMLBase.ReturnCode.Success)
    while any(!iszero, near) && continues() && integrator.tdir * integrator.t < integrator.tdir * tf
        SciMLBase.step!(integrator)
        widen_scale!(state)
        continues() && leave_surface!(near, s.name, s.zero.zero, s.rhs, integrator, returns)
    end
    # Only the record of an event of several elements needs the scale (see `record_event!`).
    while s.width > 1 && continues() && integrator.tdir * integrator.t < integrator.tdir * tf
        SciMLBase.step!(integrator)
        widen_scale!(state)
    end
    continues() && SciMLBase.solve!(integrator)
    code = integrator.sol.retcode
    code == SciMLBase.ReturnCode.Terminated && state.place[] > 0 && return true
    code == SciMLBase.ReturnCode.Terminated && error("integrator \"$(s.name)\": a callback of the options stopped the search for an event at the time $(integrator.t)")
    code == SciMLBase.ReturnCode.Success && return false
    error("integrator \"$(s.name)\": the search for an event stopped at the time $(integrator.t) with the return code $code")
end

"Make `state.scale` the largest magnitude of each state at the ends of the steps of the run so far."
widen_scale!(state) = (state.scale .= max.(state.scale, abs.(SciMLBase.value.(state.integrator.u))))

"""
    Stop(place, start, direction, switches, near, crossed, before, after, zero, rhs)

The affect of the callback of an `EventSolver`: it ends the run at the first element whose
change of sign has the `direction` (0 for any), and keeps the place of that element in
`place[]`. The elements from the place `switches` on change their sign from positive to
negative only. With one element, `Crossed` calls it with the direction of the change.
`crossed[j]` is the direction of the change of element `j` when it is an event at this time,
and 0 otherwise; more than one element can have one (see `record_event!`). The root search
reports the elements with the first computed time only, and the next step starts too late for
an element that is past its surface already, so the affect finds the others itself (see
`unreported`). `before` and `after` are memory for the elements of the event function `zero`.

A change of sign within `START_STEPS` floating-point steps of the time `start[]` of the run
is not an event: the run starts on the surface of an event or a switch found before it. The
first change of sign of element `j` in the direction `near[j]`, set by `near_surface!`, is
not an event either: it is the event at the start of the run, found again.
"""
struct Stop{T,Z,F}
    place::Base.RefValue{Int}
    start::Base.RefValue{T}
    direction::Int
    switches::Int
    near::Vector{Int}
    crossed::Vector{Int}
    before::Vector{T}
    after::Vector{T}
    zero::Z
    rhs::F
end

"True when the change of sign `crossing` (+1 or -1) of element `j` is an event (see `Stop`)."
counts(a::Stop, j, crossing) = j >= a.switches ? crossing == -1 : a.direction == 0 || crossing == a.direction

"The number of floating-point steps of the time after the start of a run in which a change of sign is not an event (see `Stop`)."
const START_STEPS = 8

"""
The number of floating-point steps of the time after an event within which another element that
is near its surface is the next event at that time (see `next_at_once!`). It is more than
`START_STEPS`, in which the search does not see a change of sign: the time from the slope of the element
has an error, and the spacing of the numbers doubles at a power of two.
"""
const NEXT_STEPS = 4 * START_STEPS

"True when the time of `integrator` is within `START_STEPS` floating-point steps of the start of the run."
at_start(a::Stop, integrator) = abs(integrator.t - a.start[]) <= START_STEPS * eps(max(abs(integrator.t), abs(a.start[])))

"""
    unreported(a::Stop, integrator, j) -> direction

Return the direction in which element `j` changed its sign from the start of the last step to
the state of `integrator`, or 0: `a.before` and `a.after` hold the elements at both. An element
that is zero at the end changed its sign when it moves on to the other side.
"""
function unreported(a::Stop, integrator, j)
    from, to = sign(SciMLBase.value(a.before[j])), SciMLBase.value(a.after[j])
    if iszero(to) && !iszero(from)
        _, rate = surface_motion(a.zero.zero, a.rhs, integrator, length(a.near))
        iszero(SciMLBase.value(rate[j])) && (rate = later_rate(a.zero.zero, a.rhs, integrator, length(a.near)))
        to = SciMLBase.value(rate[j])
    end
    from * to < 0 ? -Int(from) : 0
end

function (a::Stop)(integrator, crossings)
    # `crossings[i]` is -1 when element `i` changes its sign from positive to negative, +1 for the opposite change, and 0 otherwise.
    several = length(crossings) > 1
    if several
        a.zero(a.before, integrator.uprev, integrator.tprev, integrator)
        a.zero(a.after, integrator.u, integrator.t, integrator)
    end
    for j in eachindex(a.crossed)
        # Loop invariant: the elements of `a.crossed` before `j` hold their events at this time, and each of
        # those elements that changed its sign has `a.near` 0: the first change of sign of an element that
        # starts on its surface is that zero at the start.
        c = Int(crossings[j])
        c == 0 && several && (c = unreported(a, integrator, j))
        a.crossed[j] = c != 0 && c != a.near[j] && counts(a, j, c) ? c : 0
        c != 0 && (a.near[j] = 0)
    end
    i = findfirst(!iszero, a.crossed)
    # A change in the other direction, or at the start, leaves the state and its derivative as they are.
    if i === nothing || at_start(a, integrator)
        # The element can come back through zero at once.
        short_step!(integrator, SciMLBase.get_proposed_dt(integrator))
        return SciMLBase.derivative_discontinuity!(integrator, false)
    end
    a.place[] = i
    SciMLBase.terminate!(integrator)
end

# As with `Crossing`, the solver knows the type of the right side in the callback with full specialization only.
known_type(rhs, ::Type) = Any
known_type(rhs, ::Type{SciMLBase.FullSpecialize}) = typeof(rhs)

function make_state(s::EventSolver, ::Type{S}, u0::Vector, q0::Vector, t0, tf) where {S}
    T = promote_type(eltype(u0), typeof(t0))
    stop = Stop{typeof(t0),typeof(s.zero),known_type(s.rhs, S)}(Ref(0), Ref(t0), s.direction, s.width - s.switching + 1, zeros(Int, s.width), zeros(Int, s.width),
                                                              zeros(T, s.width), zeros(T, s.width), s.zero, s.rhs)
    direction = s.switching > 0 ? -1 : s.direction             # one element: the switch of a model with modes, or an event function
    # The state of an event is just past the root, so that a switch, whose flip moves its element
    # away from zero, is not found again; for an event function, `near_surface!` covers the case
    # in which the next run starts on the near side of the surface.
    rootfind = SciMLBase.RightRootFind
    callback = s.width == 1 ?
        SciMLBase.ContinuousCallback(s.zero, direction >= 0 ? Crossed(stop, 1) : nothing, direction <= 0 ? Crossed(stop, -1) : nothing;
                                     save_positions = (false, false), s.interp_points, rootfind) :
        SciMLBase.VectorContinuousCallback(s.zero, stop, s.width; save_positions = (false, false), s.interp_points, rootfind)
    problem = SciMLBase.ODEProblem{true,S}(problem_function(s.rhs, S), u0, (t0, tf), q0)
    # With several elements, a number type that carries derivatives integrates to an event that is known (see `event_derivatives`).
    options = s.width > 1 && derivative_order(T) > 0 ? s.options : with_callback(callback, s.options)
    integrator = SciMLBase.init(problem, s.alg; save_everystep = false, save_start = false, save_end = false, PREPARED..., options...)
    (; integrator, stop, place = stop.place, start = stop.start, near = stop.near, key = Ref(0.0),
       before = zeros(s.width), scale = zeros(length(u0)),
       cluster = zeros(Int, s.width), clusters = Dict{Float64,Vector{Int}}(), keys = Float64[], oldest = Ref(1))
end

"The `options` of a solver with the `callback` of an event, which comes before a callback that the options hold."
with_callback(callback, options::NamedTuple) =
    haskey(options, :callback) ? merge(options, (; callback = SciMLBase.CallbackSet(callback, options.callback))) : merge(options, (; callback))

"The most records that a solver state keeps of elements that change their sign at the same time (see `record_event!`)."
const MOST_CLUSTERS = 1024

"""
    record_event!(state, s::EventSolver, key) -> key

Record in `state.clusters`, with the key `key` of the search, the elements of the event function
that change their sign at the time of the event that `state` found, for the search that starts
at this event (see `next_at_once!`). When there is no other element, return 0 and keep no
record. A new record replaces the oldest one when there are `MOST_CLUSTERS`.

The record has a number for each element, and its sign is the side of the surface from which
the element comes: ±2 for an element whose event was returned, ±1 for one whose event is
next, and 0 for one that is away from its surface. An event is next for an element that
changed its sign in the last step before the event, because the search returns one element
only, and its times have an error. It is also next for an element so near to its surface that
the search that starts here can begin on the other side: the state there comes from another
integration, and differs by about the tolerances for the largest states of the run (see `surface_band`).

A number from the start of the run stays only while the element is in the same passage of its
surface: it moves in the same direction, and moved less than the width of the band since then.
An element that came back has another event.
"""
function record_event!(state, s::EventSolver, key::Float64)
    (; integrator, stop, cluster) = state
    t, place = Float64(SciMLBase.value(integrator.t)), state.place[]
    elapsed = abs(t - Float64(SciMLBase.value(state.start[])))
    g, rate = surface_motion(s.zero.zero, s.rhs, integrator, s.width)
    band = surface_band(s.zero.zero, integrator, g, state.scale)
    before = similar(g)                                   # the elements at the start of the last step
    s.zero(before, integrator.uprev, integrator.tprev, integrator)
    for j in eachindex(cluster)
        # Loop invariant: the elements of `cluster` before `j` have the numbers of the record, and the others those of the start of the run.
        x, v = SciMLBase.value(g[j]), SciMLBase.value(rate[j])
        near = max(band[j], NEXT_STEPS * eps(t) * abs(v), cluster[j] == 0 ? 0.0 : BEFORE_MARGIN * abs(state.before[j]))
        coming = !iszero(v) && !isnan(v) && counts(stop, j, v > 0 ? 1 : -1) && state.near[j] * v <= 0
        # An element with ±2 went on through its surface, and one with ±1 that is not next turned back from it.
        onward = abs(cluster[j]) == 2 ? -sign(cluster[j]) : sign(cluster[j])
        same = cluster[j] != 0 && (elapsed == 0 || (onward * v > 0 && elapsed * abs(v) <= near))
        cluster[j] = if j == place
            -2 * stop.crossed[j]
        elseif stop.crossed[j] != 0
            -stop.crossed[j]
        elseif abs(x) > near
            0
        elseif same
            cluster[j]
        elseif coming && (x * v < 0 || SciMLBase.value(before[j]) * v < 0)
            v > 0 ? -1 : 1
        else
            0
        end
    end
    any(j -> j != place && cluster[j] != 0, eachindex(cluster)) || return 0.0
    if haskey(state.clusters, key)
        copyto!(state.clusters[key], cluster)
    else
        # `keys` holds the keys of `clusters`; when it is full, the oldest is at the place `oldest[]`.
        if length(state.keys) < MOST_CLUSTERS
            push!(state.keys, key)
        else
            delete!(state.clusters, state.keys[state.oldest[]])
            state.keys[state.oldest[]] = key
            state.oldest[] = mod1(state.oldest[] + 1, MOST_CLUSTERS)
        end
        state.clusters[key] = copy(cluster)
    end
    key
end

"""
    next_at_once!(state, s::EventSolver, t0, previous) -> Bool

True when the search from the time `t0` of the event of the element `previous` finds another
event at that time in the record `state.key[]` (see `record_event!`), with its place in
`state.place[]`: the first element
that is next, reached its surface within `START_STEPS` floating-point steps of the time, and moves on through it, or else the
one that reaches it first within `NEXT_STEPS`. The transition of the event before
it can turn an element back, which then has no event, or move it to its surface again, which
is one.

`state.cluster` becomes the record of the elements that are on their surface at `t0`, whose
change of sign at the start of the run is not an event (see `near_surface!`).
"""
function next_at_once!(state, s::EventSolver, t0, previous::Int)
    (; integrator, stop, cluster) = state
    start = Float64(SciMLBase.value(t0))
    record = previous == 0 || iszero(state.key[]) ? nothing : get(state.clusters, state.key[], nothing)
    record === nothing && (fill!(cluster, 0); return false)
    copyto!(cluster, record)
    g, rate = surface_motion(s.zero.zero, s.rhs, integrator, s.width)
    band = surface_band(s.zero.zero, integrator, g, state.scale)
    side(j) = sign(cluster[j])
    distance(j) = side(j) * SciMLBase.value(g[j])
    motion(j) = side(j) * SciMLBase.value(rate[j])
    reach(j, steps) = steps * eps(start) * abs(motion(j))
    for j in eachindex(cluster)
        # Loop invariant: the elements before `j` that are away from their surface have the number 0,
        # and those that a transition turned back to the side from which they came have ±1.
        abs(distance(j)) <= max(band[j], reach(j, NEXT_STEPS), BEFORE_MARGIN * abs(state.before[j])) || (cluster[j] = 0)
        motion(j) > 0 && (cluster[j] = side(j))
    end
    comes(j, steps) = abs(cluster[j]) == 1 && motion(j) < 0 && distance(j) <= reach(j, steps)
    next = findfirst(j -> comes(j, START_STEPS), eachindex(cluster))
    if next === nothing
        soon = filter(j -> comes(j, NEXT_STEPS), eachindex(cluster))
        isempty(soon) || (next = argmin(j -> distance(j) / abs(motion(j)), soon))
    end
    if next === nothing
        # The run finds the event of an element that still moves to its surface.
        foreach(j -> abs(cluster[j]) == 1 && motion(j) < 0 && (cluster[j] = 0), eachindex(cluster))
        return false
    end
    fill!(state.near, 0)
    fill!(stop.crossed, 0)
    stop.crossed[next] = -side(next)
    state.place[] = next
    true
end

"The affect of a `ContinuousCallback` for the change of sign `crossing` of its one element: +1 from negative to positive, -1 for the opposite."
struct Crossed{S<:Stop}
    stop::S
    crossing::Int
end
(a::Crossed)(integrator) = a.stop(integrator, (a.crossing,))

"The number of times the tolerances of the solver within which an event function at the start of a run is on its surface (see `near_surface!`)."
const NEAR_TOLERANCES = 100

"""
The number of times the value of an element before the transition of an event within which the element is on its
surface at the start of the next search (see `EventSolver`). A transition can change that value by a factor.
"""
const BEFORE_MARGIN = 4

"""
    surface_motion(zero, rhs, integrator, k, u = integrator.u, t = integrator.t) -> (g, rate)

Return the `k` elements of the event function `zero!((e,), (u, p, (t,)))` at the state `u`
and the time `t`, and their rates in the direction of the integration.
"""
function surface_motion(zero, rhs, integrator, k::Int, u = integrator.u, t = integrator.t)
    q = integrator.p
    T = promote_type(eltype(u), typeof(t))
    value(v, τ) = (out = similar(u, T, k); zero((out,), (v, q, (τ,))); out)
    flow = similar(u)
    rhs(flow, u, q, t)
    h = T(integrator.tdir * time_step(t))   # a step in the direction of the integration
    g = value(u, t)
    g, (value(CasADiCodegen.Codegen.consistent!(u .+ h .* flow, rhs, q, t + h), t + h) .- g) ./ abs(h)
end

"""
    later_rate(zero, rhs, integrator, k) -> rate

Return the rates of `surface_motion` a finite-difference step after the state of `integrator`.
For an element with a zero rate, their sign is that of its second derivative.
"""
function later_rate(zero, rhs, integrator, k::Int)
    u, q, t = integrator.u, integrator.p, integrator.t
    h = integrator.tdir * time_step(t)
    flow = similar(u)
    rhs(flow, u, q, t)
    surface_motion(zero, rhs, integrator, k, CasADiCodegen.Codegen.consistent!(u .+ h .* flow, rhs, q, t + h), t + h)[2]
end

"""
    surface_band(zero, integrator, g, scale) -> band

Return, for each element of the event function with the values `g` at the state of
`integrator`, `NEAR_TOLERANCES` times the change that the tolerances of the solver allow in
the state, where `scale` holds the magnitudes of the states for the relative tolerance.
"""
function surface_band(zero, integrator, g, scale)
    u, q, t = integrator.u, integrator.p, integrator.t
    tolerance(x, i) = x isa Number ? x : x[i]
    band = fill!(similar(g), 0)
    for i in eachindex(u)
        # Loop invariant: `band` sums the changes of the elements for the tolerances of the states before `i`.
        shifted = copy(u)
        shifted[i] += tolerance(integrator.opts.abstol, i) + tolerance(integrator.opts.reltol, i) * scale[i]
        out = similar(g)
        zero((out,), (shifted, q, (t,)))
        band .+= abs.(out .- g)
    end
    band .*= NEAR_TOLERANCES
end

"""
    near_surface!(near, zero, rhs, integrator, found; far = false, before = nothing) -> near

Set `near[j]` to the direction, +1 or -1, in which the flow moves the element `j` of the
event function away from its surface, and to 0 for an element that is not on its surface.
`zero` and `rhs` are the functions of `surface_motion`.

An element that is zero is on its surface. The element of an event, for which `found(j)`
holds, is on its surface when it is within the distance of `surface_band`, or of `BEFORE_MARGIN` times its value
`before[j]` before the transition of the event: the arc integrator
that gives the state at the event and the search that found it differ by about the
tolerances, so the next search can start on the near side of the surface. The change of sign of that element in the direction
`near[j]` is then the same event. With `far`, such an element can also be on the side to
which it moves.
"""
function near_surface!(near::Vector{Int}, zero, rhs, integrator, found; far::Bool = false, before = nothing)
    fill!(near, 0)
    u, q, t = integrator.u, integrator.p, integrator.t
    T, k = promote_type(eltype(u), typeof(t)), length(near)
    value(v) = (out = similar(u, T, k); zero((out,), (v, q, (t,))); out)
    any(found, eachindex(near)) || any(x -> iszero(SciMLBase.value(x)), value(u)) || return near
    g, rate = surface_motion(zero, rhs, integrator, k)
    band = any(found, eachindex(near)) ? surface_band(zero, integrator, g, abs.(u)) : fill!(similar(g), 0)
    # An element that is zero with a zero rate leaves its surface in the direction of its rate a little later.
    resting = any(j -> iszero(SciMLBase.value(g[j])) && iszero(SciMLBase.value(rate[j])), eachindex(near))
    later = resting ? later_rate(zero, rhs, integrator, k) : rate
    for j in eachindex(near)
        x, v = SciMLBase.value(g[j]), SciMLBase.value(rate[j])
        iszero(x) && iszero(v) && (v = SciMLBase.value(later[j]))
        width = max(SciMLBase.value(band[j]), before === nothing ? 0.0 : BEFORE_MARGIN * abs(before[j]))
        on_surface = iszero(x) || (found(j) && (far || x * v <= 0) && abs(x) <= width)
        on_surface && !iszero(v) && !isnan(v) && (near[j] = v > 0 ? 1 : -1)
    end
    near
end

"""
    leave_surface!(near, name, zero, rhs, integrator, returns)

Set `near[j]` to 0 for each element `j` that left its surface in the direction `near[j]`
(see `near_surface!`) in the steps of `integrator` since then.

An element that is on the other side of its surface and moves away from it came back within
one step, and the solver did not see it. This is an error when `returns(j)` holds, that is,
when this change of sign is an event.
"""
function leave_surface!(near::Vector{Int}, name, zero, rhs, integrator, returns)
    g, rate = surface_motion(zero, rhs, integrator, length(near))
    for j in eachindex(near)
        # Loop invariant: the elements before `j` that left their surface, or came back to it, have the direction 0.
        near[j] == 0 && continue
        side, motion = near[j] * SciMLBase.value(g[j]), near[j] * SciMLBase.value(rate[j])
        side < 0 && motion < 0 && returns(j) &&
            error("integrator \"$name\": element $j of the event function changed its sign twice within one step before the time $(integrator.t), so the solver missed an event; the events follow each other too fast for its steps")
        (side > 0 || (side < 0 && motion < 0)) && (near[j] = 0)
    end
    near
end

"The number of first steps within which an element that comes back to its surface makes the first step short (see `returns_soon`)."
const RETURN_STEPS = 10

"""
    returns_soon(zero, rhs, integrator, k, returns) -> Bool

True when an element `j` of the `k` event functions with `returns(j)`, which leaves its
surface at the state of `integrator`, can be back within `RETURN_STEPS` times the next step.
The estimate takes the second derivative of the element as constant. `leave_surface!`
finds a return that comes earlier than the estimate.
"""
function returns_soon(zero, rhs, integrator, k::Int, returns)
    u, t, dt = integrator.u, integrator.t, integrator.dt
    iszero(dt) && return true
    h = dt / 8
    flow = similar(u)
    rhs(flow, u, integrator.p, t)
    _, rate = surface_motion(zero, rhs, integrator, k)
    _, later = surface_motion(zero, rhs, integrator, k, CasADiCodegen.Codegen.consistent!(u .+ h .* flow, rhs, integrator.p, t + h), t + h)
    any(1:k) do j
        returns(j) || return false
        v, change = SciMLBase.value(rate[j]), SciMLBase.value(later[j] - rate[j])
        # The element is v τ + (change / h) τ^2 / 2 after the time τ; a comparison with NaN gives a short step.
        !(-sign(v) * change * RETURN_STEPS * 8 < 2 * abs(v))
    end
end

"The first step after an event, as a part of the step that the solver proposes (see `short_step!`)."
const SHORT_STEP = 1e-8

"""
    short_step!(integrator, dt)

Make the next step of an adaptive `integrator` the part `SHORT_STEP` of the proposed step
`dt`, but not less than 1024 floating-point steps of the time. The solver sees one change of
sign per step, and none of an element that starts at zero. The steps then grow by a limited
factor, so that a step ends between an event and the next one.
"""
function short_step!(integrator, dt)
    opts = integrator.opts
    (hasproperty(opts, :adaptive) && opts.adaptive) || return nothing
    least = max(1024 * eps(abs(integrator.t)), abs(oftype(integrator.t, opts.dtmin)))
    if iszero(dt)
        # A solver that starts has no first step yet.
        SciMLBase.auto_dt_reset!(integrator)
        dt = integrator.dt
    end
    step = integrator.tdir * min(max(SHORT_STEP * abs(dt), least), max(abs(dt), least))
    SciMLBase.set_proposed_dt!(integrator, step)
    integrator.iter == 0 && (integrator.dt = step)
    nothing
end

"""
    CasADiCodegen.Codegen.warm(s::Union{Solver,EventSolver})

Compile the solver for `Float64`, with no run: the code that makes its state, and the
integration of that state. A package of the cache on disk calls it when Julia compiles the
package, so that the machine code is stored.
"""
function CasADiCodegen.Codegen.warm(s::Union{Solver,EventSolver})
    types = (typeof(s), Type{s.specialize}, Vector{Float64}, Vector{Float64}, Float64, Float64)
    precompile(make_state, types)
    made = Base.return_types(make_state, types)
    length(made) == 1 && isconcretetype(made[1]) &&
        precompile(run!, s isa Solver ? (made[1], typeof(s)) : (made[1], typeof(s), Float64, Float64, Int))
    nothing
end

function CasADiCodegen.Codegen.warm(s::GridSolver)
    precompile(make_grid_state, (typeof(s), Type{s.specialize}, Vector{Float64}, Vector{Float64}, Bool))
    nothing
end

"""
    Risers(events)

The directions `near` of `event_callback` for a problem that several integrators solve, also
in different tasks: each integrator has its own vector of `events` elements, until the
garbage collector frees the integrator.
"""
struct Risers
    events::Int
    own::WeakKeyDict{Any,Vector{Int}}
end
Risers(events::Int) = Risers(events, WeakKeyDict{Any,Vector{Int}}())
# A copy belongs to a copy of the problem, which has no integrators.
Base.deepcopy_internal(r::Risers, copies::IdDict) = get!(() -> Risers(r.events), copies, r)::Risers

risers(near::Vector{Int}, integrator) = near
risers(r::Risers, integrator) = get!(() -> zeros(Int, r.events), r.own, integrator)

"""
    event_callback(name, rhs, zero, jump, marks, events, count, limit)

Return the SciML callback of the event functions `zero!((e,), (u, p, (t,)))` of an
integrator of CasADi (see `CasADiCodegen.Codegen.event_functions`): when `e[i]` changes its sign
from positive to negative, the state becomes that of
`jump!((after,), (before, p, (t,), (i - 1,), z))`, where `z` holds the algebraic states
after the event. The algebraic states then satisfy the algebraic equations of `rhs` again
(see `CasADiCodegen.Codegen.consistent!`). With algebraic states, `jump!` runs twice: first
with those before the event as `z`, then with those that satisfy the algebraic equations
after it, which the derivatives of the states need.

Each event increments `count[]`, and the event after `limit` of them throws an error. An
event that the solver missed soon after another one is an error too (see `leave_surface!`).
`marks` is the vector `near` of the only integrator of the callback, or a `Risers` object
that has one for each integrator. `near` has one element for each of the `events` event
functions: 1 for one that rises from its surface, and 0 otherwise (see `rising!`).
"""
function event_callback(name::String, rhs, zero, jump, marks::Union{Vector{Int},Risers}, events::Int, count::Base.RefValue{Int}, limit::Int)
    algebraic = rhs.mass === nothing ? Int[] : findall(iszero, rhs.mass)
    condition(out, u, t, integrator) = (zero((out,), (u, integrator.p, (t,))); nothing)
    # `crossings[i]` is -1 when value `i` changes its sign from positive to negative, and +1 for the opposite change.
    function event!(integrator, crossings)
        near = risers(marks, integrator)
        foreach(i -> crossings[i] != 0 && (near[i] = 0), eachindex(near))
        any(!iszero, near) && leave_surface!(near, name, zero, rhs, integrator, i -> true)
        from_surface(i) = crossings[i] != 0 || near[i] != 0
        if !any(<(0), crossings)
            rising!(near, zero, rhs, integrator, from_surface)
            return SciMLBase.derivative_discontinuity!(integrator, false)
        end
        for i in eachindex(crossings)
            # Loop invariant: the state of `integrator` follows the events before `i`.
            crossings[i] < 0 || continue
            count[] += 1
            count[] > limit && error("integrator \"$name\": more than $limit events, the last one at the time $(integrator.t)")
            before = copy(integrator.u)
            z = before[algebraic]
            jump((integrator.u,), (before, integrator.p, (integrator.t,), (Float64(i - 1),), z))
            isempty(algebraic) && continue
            CasADiCodegen.Codegen.consistent!(integrator.u, rhs, integrator.p, integrator.t)
            z .= view(integrator.u, algebraic)
            jump((integrator.u,), (before, integrator.p, (integrator.t,), (Float64(i - 1),), z))
            integrator.u[algebraic] .= z
        end
        CasADiCodegen.Codegen.consistent!(integrator.u, rhs, integrator.p, integrator.t)
        rising!(near, zero, rhs, integrator, from_surface)
        nothing
    end
    function start!(callback, u, t, integrator)
        rising!(risers(marks, integrator), zero, rhs, integrator, i -> false)
        SciMLBase.derivative_discontinuity!(integrator, false)
    end
    # The solver evaluates this condition after each step; the callback has no effect of its own.
    function check(u, t, integrator)
        near = risers(marks, integrator)
        any(!iszero, near) && leave_surface!(near, name, zero, rhs, integrator, i -> true)
        false
    end
    SciMLBase.CallbackSet(SciMLBase.VectorContinuousCallback(condition, event!, events; initialize = start!, save_positions = (false, false)),
                          SciMLBase.DiscreteCallback(check, identity; save_positions = (false, false)))
end

"""
    rising!(near, zero, rhs, integrator, found)

Set `near[i]` to 1 for each event function `i` that rises from its surface at the state of
`integrator`, and to 0 for the others (see `near_surface!`), and make the next step short
when there is one: the function can fall through zero again at once, which is an event.
"""
function rising!(near::Vector{Int}, zero, rhs, integrator, found)
    before = map(found, eachindex(near))
    near_surface!(near, zero, rhs, integrator, i -> true; far = true)
    any(==(1), near) && short_step!(integrator, integrator.iter == 0 ? integrator.dt : SciMLBase.get_proposed_dt(integrator))
    near_surface!(near, zero, rhs, integrator, i -> before[i]; far = true)
    replace!(near, -1 => 0)
    nothing
end

"""
    EventIntegration

The Julia function `(x0, p, u) -> path` of an integrator of CasADi with an event function
(see `CasADiCodegen.Codegen.solver_events`). It integrates `rhs` from `t0` to each output time of
`times` with the SciML algorithm `alg`, with the callback of `event_callback`. `path` has
the state at each output time, one after the other.

- `u` has the controls of each interval, which follow the parameters `p` in the
  parameters of the solver; they change at each output time.
- `sizes` are the number of states, of parameters, of controls of one interval, of event
  functions, and the most events of one call.

Each task keeps one solver state and uses it again at each call, as `Solver` does; the
result is memory of that state. The numbers must be `Float64`: the derivatives come from
the forward directions of CasADi, not from a number type.
"""
struct EventIntegration{F,Z,J,A,O}
    name::String
    rhs::F
    zero::Z
    jump::J
    alg::A
    t0::Float64
    times::Vector{Float64}
    sizes::NTuple{5,Int}
    specialize::DataType
    options::O
end

function CasADiCodegen.Codegen.event_integrator(name::AbstractString, alg, rhs, zero, jump, problem, options)
    specialize = get(options, :specialize, SciMLBase.FullSpecialize)
    others = Base.structdiff(options, NamedTuple{(:specialize,)})
    sizes = (problem.n, problem.np, problem.nu, problem.events, problem.max_events)
    EventIntegration(String(name), rhs, zero, jump, alg, Float64(problem.t0), Vector{Float64}(problem.times), sizes, specialize, others)
end

function (s::EventIntegration)(x0, p, u)
    for v in (x0, p, u)
        eltype(v) === Float64 || error("integrator \"$(s.name)\" with an event function: the numbers must be Float64, not $(eltype(v)); use the derivatives of CasADi")
    end
    n, np, nu = s.sizes
    state = get!(task_local_storage(), s) do
        q0 = Vector{Float64}([p; u[1:nu]])
        make_state(s, s.specialize, CasADiCodegen.Codegen.consistent!(Vector{Float64}(x0), s.rhs, q0, s.t0), q0)
    end
    integrate!(state, s, x0, p, u)
end

"The last output time, or a later time when it is the initial one, because an integration of no length makes no first step."
final_time(s::EventIntegration) = s.times[end] == s.t0 ? s.t0 + 1 : s.times[end]

function make_state(s::EventIntegration, ::Type{S}, u0::Vector{Float64}, q0::Vector{Float64}) where {S}
    count, near = Ref(0), zeros(Int, s.sizes[4])
    callback = event_callback(s.name, s.rhs, s.zero, s.jump, near, s.sizes[4], count, s.sizes[5])
    problem = SciMLBase.ODEProblem{true,S}(problem_function(s.rhs, S), u0, (s.t0, final_time(s)), q0)
    integrator = SciMLBase.init(problem, s.alg; save_everystep = false, save_start = false, save_end = false, PREPARED..., with_callback(callback, s.options)...)
    (; integrator, count, near, path = zeros(s.sizes[1] * length(s.times)))
end

function integrate!(state, s::EventIntegration, x0, p, u)
    integrator, path, near = state.integrator, state.path, state.near
    n, np, nu = s.sizes
    q, u0 = integrator.p, integrator.sol.prob.u0
    copyto!(q, 1, p, 1, np)
    copyto!(q, np + 1, u, 1, nu)
    CasADiCodegen.Codegen.consistent!(copyto!(u0, x0), s.rhs, q, s.t0)
    state.count[] = 0
    restart!(integrator, u0, s.options; t0 = s.t0, tf = final_time(s))
    for stop in unique(s.times)
        s.t0 < stop < s.times[end] && SciMLBase.add_tstop!(integrator, stop)
    end
    for (k, stop) in enumerate(s.times)
        # Loop invariant: `path` holds the states at the output times before `k`, and the controls are those of interval `k`.
        while integrator.t < stop
            SciMLBase.step!(integrator)
            code = integrator.sol.retcode
            code in (SciMLBase.ReturnCode.Default, SciMLBase.ReturnCode.Success) ||
                error("integrator \"$(s.name)\": the solver stopped with the return code $code")
        end
        copyto!(path, (k - 1) * n + 1, stop == s.t0 ? u0 : integrator.u, 1, n)
        if k < length(s.times) && nu > 0
            copyto!(q, np + 1, u, k * nu + 1, nu)
            SciMLBase.derivative_discontinuity!(integrator, true)
            rising!(near, s.zero, s.rhs, integrator, i -> near[i] != 0)
        end
    end
    path
end

"The largest number of unknowns for which the SciML problem of a rootfinder is on static arrays."
const STATIC_ROOT_SIZE = 16

"""
    RootSolver{N}

The Julia function `(z0, p1, p2, ...) -> root` that solves the equations of `residual` for
`N` unknowns with the SciML algorithm `alg`. Up to `STATIC_ROOT_SIZE` unknowns the problem
is on static arrays, so a small system allocates little memory, and the algorithm
differentiates the residual itself: with the Jacobian as a second function,
SimpleNonlinearSolve.jl was measured 40 times slower on one equation. A larger problem is
on vectors, with the Jacobian `slope` of the generated code.
"""
struct RootSolver{N,G,J,A,O}
    name::String
    residual::G
    slope::J
    alg::A
    options::O
end

function (s::RootSolver{N})(z0, parameters...) where {N}
    problem = if N <= STATIC_ROOT_SIZE
        SciMLBase.NonlinearProblem{false}((u, q) -> s.residual(u, q...), StaticArrays.SVector{N}(z0), parameters)
    else
        f = SciMLBase.NonlinearFunction{false}((u, q) -> s.residual(u, q...); jac = (u, q) -> s.slope(u, q...))
        SciMLBase.NonlinearProblem{false}(f, collect(z0), parameters)
    end
    solution = SciMLBase.solve(problem, s.alg; s.options...)
    code = solution.retcode
    SciMLBase.successful_retcode(code) || error("rootfinder \"$(s.name)\": the solver stopped with the return code $code")
    solution.u
end

"""
    rootfinder(name, alg, f; options...) -> CasADiCodegen.Function

Make a CasADi function that solves `f(z, p1, p2, ...) = 0` for `z` with the SciML algorithm
`alg`, for example `SimpleNewtonRaphson()` of SimpleNonlinearSolve.jl. The function takes a
first guess of `z` and the other arguments of `f`, and returns the root.

`f` is a CasADi function with dense arguments. Its first argument `z` is a non-empty
column vector, and its only result, the residual, has the size of `z`. `name` is a
valid identifier. The `options` go to the solver, for example `abstol` and `maxiters`.

Up to 16 unknowns the solver works on static arrays and differentiates the residual
itself. With more unknowns it works on vectors and gets the dense Jacobian from the
generated code.

CasADi differentiates the root to any order by the implicit function theorem.
`build_function` emits code that calls the solver directly. See
[Solve a nonlinear equation inside a model](@ref).

# Examples
```julia
using CasADiCodegen
using SimpleNonlinearSolve: SimpleNewtonRaphson

E = SX.sym("E")
M = SX.sym("M")
e = SX.sym("e")
kepler = CasadiFunction("kepler", [E, M, e], [E - e * sin(E) - M])
anomaly = rootfinder("anomaly", SimpleNewtonRaphson(), kepler; abstol = 1e-14)

m = MX.sym("m")
ec = MX.sym("ec")
f = CasadiFunction("f", [m, ec], [anomaly(m, m, ec)])   # the mean anomaly is the guess
```
"""
function CasADiCodegen.rootfinder(name::AbstractString, alg::SciMLBase.AbstractNonlinearAlgorithm, f::CasADiCodegen.Function; options...)
    make_solver(residual, slope, n) =
        RootSolver{n,typeof(residual),typeof(slope),typeof(alg),typeof(values(options))}(String(name), residual, slope, alg, values(options))
    CasADiCodegen.Codegen.root_function(name, f, make_solver)
end

# The solvers in a source file: each is made again from its parts, with the code of its
# functions, the algorithm and the options. The file gets the extension from CasADiCodegen.jl.
const G = CasADiCodegen.Codegen
G.writable(::Union{Solver,GridSolver,EventSolver,EventIntegration,RootSolver,Crossing}) = true
extension(writer) = (G.module_path(writer, SciMLBase); :(Base.get_extension($(G.module_path(writer, CasADiCodegen)), :CasADiCodegenSciMLBaseExt)))
parts(writer, values...) = map(value -> G.value_source(writer, value), values)

G.object_source(writer::G.SourceWriter, s::Solver) = :($(extension(writer)).Solver(
    $(parts(writer, s.name, s.rhs, s.alg, s.t0, s.tf, s.free, s.specialize, s.options, s.plain_values)...)))
G.object_source(writer::G.SourceWriter, s::GridSolver) = :($(extension(writer)).GridSolver(
    $(parts(writer, s.name, s.rhs, s.alg, s.t0, s.times, s.specialize, s.options)...)))
G.object_source(writer::G.SourceWriter, s::EventSolver) = :($(extension(writer)).EventSolver(
    $(parts(writer, s.name, s.rhs, s.zero, s.alg, s.direction, s.interp_points, s.specialize, s.options, s.width, s.exact, s.switching)...)))
G.object_source(writer::G.SourceWriter, s::EventIntegration) = :($(extension(writer)).EventIntegration(
    $(parts(writer, s.name, s.rhs, s.zero, s.jump, s.alg, s.t0, s.times, s.sizes, s.specialize, s.options)...)))
G.object_source(writer::G.SourceWriter, c::Crossing{Z}) where {Z} =
    Z === Any ? :($(extension(writer)).Crossing{Any}($(G.source(writer, c.zero)))) : :($(extension(writer)).Crossing($(G.source(writer, c.zero))))
G.object_source(writer::G.SourceWriter, s::RootSolver{N}) where {N} = :(
    let residual = $(G.source(writer, s.residual)), slope = $(G.source(writer, s.slope)), alg = $(G.value_source(writer, s.alg)),
        options = $(G.value_source(writer, s.options))
        $(extension(writer)).RootSolver{$N,typeof(residual),typeof(slope),typeof(alg),typeof(options)}($(s.name), residual, slope, alg, options)
    end)

# CasADi functions as the functions of SciML problems. Each wrapper calls the
# in-place generated function with the arguments that the CasADi function has.

const casadi = CasADiCodegen.casadi

"A generated in-place function `g!` as a SciML function of `N` of the arguments (u, p, t)."
struct Call{N,G}
    g!::G
end
# The calls of `g!` are inline, so that the tuples of arrays stay in registers; the code of a
# small function comes inline with them (see `Codegen.Inlined`). The methods themselves are
# not inline: inline in the step of a solver, the length checks and their error paths make a
# step of a small system about a quarter slower (Tsit5, three states), and one call per
# evaluation costs less.
@noinline (c::Call{1})(out, u, p, t) = (@inline c.g!((out,), (u,)); nothing)
@noinline (c::Call{2})(out, u, p, t) = (@inline c.g!((out,), (u, given(p))); nothing)
@noinline (c::Call{3})(out, u, p, t) = (@inline c.g!((out,), (u, given(p), t)); nothing)
@noinline (c::Call{1})(out, u, p) = (@inline c.g!((out,), (u,)); nothing)
@noinline (c::Call{2})(out, u, p) = (@inline c.g!((out,), (u, given(p))); nothing)

"""
    given(p)

The parameters `p` as the generated code takes them: a problem without parameters
(`SciMLBase.NullParameters`) gives an empty vector, which a parameter argument without
elements accepts.
"""
given(p) = p
given(::SciMLBase.NullParameters) = StaticArrays.SVector{0,Float64}()

"""
    Product{N,K}(g)

The generated function `g` of a product with a Jacobian or a Hessian as a SciML function of
`K` arguments, of which `g` takes the first `N`: `(v, u, p, t)` for a differential equation,
`(v, u, p)` for a residual and `(x, v, p)` for an optimization problem. The call with a
result first is in place. With `G = Any` the type of the product is the same for each model,
and a call costs a dynamic dispatch, as for `Opaque`.
"""
struct Product{N,K,G}
    g::G
end
"The generated out-of-place function `g` of a product, which returns static arrays, as `Product`."
struct StaticProduct{N,K,G}
    g::G
end
(c::Product{N,4})(out, v, u, p, t) where {N} = (c.g((out,), taken(Val(N), v, u, p, t)); nothing)
(c::Product{N,3})(out, v, u, p) where {N} = (c.g((out,), taken(Val(N), v, u, p)); nothing)
(c::StaticProduct{N,4})(v, u, p, t) where {N} = c.g(taken(Val(N), v, u, p, t)...)
(c::StaticProduct{N,3})(v, u, p) where {N} = c.g(taken(Val(N), v, u, p)...)
"The first `N` of the arguments of a product."
taken(::Val{2}, v, u, rest...) = (v, u)
taken(::Val{3}, v, u, p, rest...) = (v, u, given(p))
taken(::Val{4}, v, u, p, t) = (v, u, given(p), t)

"""
    Allocating{K}(call, shape)

The in-place function `call(out, u, p, t)` (`K = 3`) or `call(out, u, p)` (`K = 2`) of a
SciML function, with an out-of-place method `(u, p, t)` or `(u, p)` that returns a new
result. `shape` gives the result: `Val(dims)` for a dense array of the dimensions `dims`,
`Each{m}(Val(dims))` for a vector of `m` such arrays, a sparse matrix whose pattern the
result copies, or a vector of sparse matrices. The element type is that of the arguments,
at least `Float64`. A dense shape keeps the wrapper of a function without fields free of
fields too, so that a call through dynamic dispatch allocates no memory.
"""
struct Allocating{K,F,S}
    call::F
    shape::S
end
Allocating{K}(call, shape) where {K} = Allocating{K,typeof(call),typeof(shape)}(call, shape)
(a::Allocating{3})(out, u, p, t) = a.call(out, u, p, t)
(a::Allocating{2})(out, u, p) = a.call(out, u, p)
function (a::Allocating{3})(u, p, t)
    out = new_result(a.shape, float(promote_type(eltype(u), number_type(p), typeof(t))))
    a.call(out, u, p, t)
    out
end
function (a::Allocating{2})(u, p)
    out = new_result(a.shape, float(promote_type(eltype(u), number_type(p))))
    a.call(out, u, p)
    out
end

"`M` dense arrays of the dimensions `D`, as the result of an `Allocating` function."
struct Each{M,D} end
Each{M}(::Val{D}) where {M,D} = Each{M,D}()
number_type(p::AbstractArray) = eltype(p)
number_type(p::Number) = typeof(p)
number_type(p::Union{Tuple,NamedTuple}) = promote_type(Bool, map(number_type, values(p))...)
number_type(p) = Bool
new_result(::Val{D}, ::Type{T}) where {D,T} = zeros(T, D)
new_result(prototype::AbstractArray{<:Number}, ::Type{T}) where {T} = fill!(similar(prototype, T), zero(T))
new_result(prototypes::Vector, ::Type{T}) where {T} = [new_result(prototype, T) for prototype in prototypes]
new_result(::Each{M,D}, ::Type{T}) where {M,D,T} = [zeros(T, D) for _ in 1:M]

"""
    Static{N,S}(g)

A generated out-of-place function `g` with static arrays as a SciML function of `N` of the
arguments (u, p, t). `S` is `Nothing` for a vector, or `Tuple{R,C}` for an R x C matrix,
which the result of `g` has whatever the number of its columns.
"""
struct Static{N,S,G}
    g::G
end
(s::Static{1})(u, p, t) = shaped(s, s.g(u))
(s::Static{2})(u, p, t) = shaped(s, s.g(u, given(p)))
(s::Static{3})(u, p, t) = shaped(s, s.g(u, given(p), t))
(s::Static{1})(u, p) = shaped(s, s.g(u))
(s::Static{2})(u, p) = shaped(s, s.g(u, given(p)))
shaped(::Static{N,Nothing}, a) where {N} = a
shaped(::Static{N,Tuple{R,C}}, a) where {N,R,C} = StaticArrays.SMatrix{R,C}(Tuple(a))

"The value of a generated function with one number as its result, for the arguments (x, p)."
struct Scalar{N,G} <: CasADiCodegen.Codegen.GeneratedObjective
    g!::G
end
(s::Scalar{1})(x, p) = number(s.g!, float(eltype(x)), (x,))
(s::Scalar{2})(x, p) = number(s.g!, float(promote_type(eltype(x), number_type(p))), (x, given(p)))

"One place in memory as a vector, so that the result of a generated function can stay on the stack."
struct Slot{T} <: AbstractVector{T}
    pointer::Ptr{T}
end
Base.size(::Slot) = (1,)
Base.getindex(s::Slot, i::Int) = unsafe_load(s.pointer)
Base.setindex!(s::Slot, value, i::Int) = unsafe_store!(s.pointer, value)

"""
    number(g!, T, arguments) -> T

Return the one number that the in-place function `g!` gives for `arguments`, with no memory
from the heap. `T` must be a bits type, and `g!` must have one result with one element.
"""
function number(g!::G, ::Type{T}, arguments) where {G,T}
    @requires isbitstype(T) "the numbers of the arguments must have a bits type; got $T"
    cell = Ref{T}()
    GC.@preserve cell g!((Slot{T}(Base.unsafe_convert(Ptr{T}, cell)),), arguments)
    cell[]
end

"The Hessians of the constraints, one matrix per constraint, for the arguments (x, p)."
struct Hessians{N,G}
    g!::G
end
(h::Hessians{1})(H, x, p) = (@inline h.g!(H, (x,)); nothing)
(h::Hessians{2})(H, x, p) = (@inline h.g!(H, (x, given(p))); nothing)

"""
    LagrangeHessian{N}(g)

The Hessian of the Lagrange function `σ f(x, p) + μ' g(x, p)` by `x` as the `lag_h(h, x, σ, μ, p)`
of a SciML function, for an objective of `N` arguments. `g` is the generated function on
nonzeros of the arguments (x, σ, μ) or (x, p, σ, μ), whose result is the upper triangle of
the Hessian; `h` receives its stored values.
"""
struct LagrangeHessian{N,G} <: CasADiCodegen.Codegen.GeneratedLagrangeHessian
    g::G
end
(l::LagrangeHessian{1})(h, x, σ, μ, p) = (l.g((h,), (x, σ, μ)); nothing)
(l::LagrangeHessian{2})(h, x, σ, μ, p) = (l.g((h,), (x, given(p), σ, μ)); nothing)

"""
    Opaque(f)

The in-place function `f(out, u, p, t)` behind a field of abstract type, so that the type
of a SciML function that holds it is the same for each model. A call costs a dynamic
dispatch.
"""
struct Opaque
    f::Any
end
(o::Opaque)(out, u, p, t) = (o.f(out, u, p, t); nothing)
(o::Opaque)(u, p, t) = o.f(u, p, t)
"The in-place function `f(out, u, p)`, with its out-of-place method `f(u, p)`, behind a field of abstract type, as `Opaque` is for (u, p, t)."
struct OpaqueNonlinear
    f::Any
end
(o::OpaqueNonlinear)(out, u, p) = (o.f(out, u, p); nothing)
(o::OpaqueNonlinear)(u, p) = o.f(u, p)

# The numbers of arguments of the methods of each wrapper. SciMLBase finds them by reflection
# otherwise, at each construction of a SciML function and so at each `remake` of a problem.
SciMLBase.numargs(::Union{Call{1},Call{2}}) = [4, 3]
SciMLBase.numargs(::Call{3}) = [4]
SciMLBase.numargs(::Union{Static{1},Static{2}}) = [3, 2]
SciMLBase.numargs(::Static{3}) = [3]
SciMLBase.numargs(::Scalar) = [2]
SciMLBase.numargs(::Hessians) = [3]
SciMLBase.numargs(::LagrangeHessian) = [5]
SciMLBase.numargs(::Opaque) = [4, 3]
SciMLBase.numargs(::OpaqueNonlinear) = [3, 2]
SciMLBase.numargs(::Allocating{3}) = [4, 3]
SciMLBase.numargs(::Allocating{2}) = [3, 2]
SciMLBase.numargs(::Product{N,K}) where {N,K} = [K + 1]
SciMLBase.numargs(::StaticProduct{N,K}) where {N,K} = [K]

# SX symbols for an SX function, whose call on them gives its expressions again; MX symbols
# would make a call node that the code generator expands back to SX, at a cost in time and memory.
function symbols(f::CasADiCodegen.Function)
    T = casadi.is_a(f, "SXFunction") ? CasADiCodegen.SX : CasADiCodegen.MX
    [T.sym(casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
end
"The keywords of the code generation that the SciML constructors pass on."
codegen_options(; chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false) =
    (; chunk_size, split_above, optlevel, expand, cache)

# CasADi does not accept the function names "jac" and "hess", thus each name gets a prefix.
# The in-place function comes alone, without the out-of-place forms, unless it comes from the cache.
function inplace_form(name, arguments, values::Vector; cache = false, options...)
    f = CasADiCodegen.Function("sciml_" * name, arguments, values)
    cache === false ? G.build_inplace(f; options...) : G.build_function(f; expression = Val{false}, cache, options...)[2]
end
inplace_form(name, arguments, value; options...) = inplace_form(name, arguments, [value]; options...)

"""
    outofplace(name, arguments, value; matrix, options...) -> Static

Return the out-of-place function of `value` that returns static arrays, as a SciML function
of the `arguments`. With `matrix` it returns an `SMatrix` also for one column.
"""
function outofplace(name, arguments, value; matrix::Bool, options...)
    elements = prod(shape(casadi.sparsity(value)))
    @requires elements <= G.STATIC_LIMIT "$name: inplace = false returns static arrays of at most $(G.STATIC_LIMIT) elements, and this one has $elements; use inplace = true"
    g = G.build_function(CasADiCodegen.Function("sciml_" * name, arguments, [value]); expression = Val{false}, force_SA = true, options...)[1]
    Static{length(arguments),matrix ? Tuple{shape(casadi.sparsity(value))...} : Nothing,typeof(g)}(g)
end

"The function `name` of `value` for a SciML function: a `Call` in place, or else a `Static`."
sciml_function(name, arguments, value, inplace::Bool; matrix::Bool = false, codegen...) =
    inplace ? concrete(Call{length(arguments),Any}(inplace_form(name, arguments, value; codegen...))) :
              outofplace(name, arguments, value; matrix, codegen...)
shape(sp) = (casadi.size1(sp), casadi.size2(sp))

"""
    product_function(name, arguments, value, K, inplace, specialize; codegen...)

Return the product `value`, an expression of the `arguments`, as a SciML function of `K`
arguments: a `Product` in place, or else a `StaticProduct`.
"""
function product_function(name, arguments, value, K::Int, inplace::Bool, specialize; codegen...)
    N, dense = length(arguments), CasADiCodegen.densify(value)
    inplace || (g = outofplace(name, arguments, dense; matrix = false, codegen...).g; return StaticProduct{N,K,typeof(g)}(g))
    g = inplace_form(name, arguments, dense; codegen...)
    Product{N,K,specialize === SciMLBase.FullSpecialize ? typeof(g) : Any}(g)
end

"""
    products(kind, arguments, value, K, codegen; jvp, vjp, vjp_p = false, inplace, specialize) -> NamedTuple

Return the products of the Jacobians of `value` that the flags ask for, as keywords of a
SciML function: `jvp` and `vjp` with the Jacobian by the state, `vjp_p` with that by the
parameters. Each is a function of a vector `v`, then the `K - 1` arguments of the SciML function.
"""
function products(kind, arguments, value, K::Int, codegen; jvp::Bool, vjp::Bool, vjp_p::Bool = false, inplace::Bool, specialize)
    @requires !vjp_p || length(arguments) >= 2 "$kind: vjp_p = true needs a function with a parameter argument"
    T = typeof(arguments[1])
    along, across = T.sym("v", casadi.size1(arguments[1])), T.sym("v", casadi.size1(value))
    product(name, v, i, transposed) = (; Symbol(name) => product_function(name, [v, arguments...], casadi.jtimes(value, arguments[i], v, transposed),
                                                                          K, inplace, specialize; codegen...))
    (; (jvp ? product("jvp", along, 1, false) : (;))..., (vjp ? product("vjp", across, 1, true) : (;))...,
       (vjp_p ? product("vjp_p", across, 2, true) : (;))...)
end

"""
    sparse_prototype(kind, J) -> SparseMatrixCSC

Return a sparse matrix of stored zeros with the sparsity pattern of the expression `J`, as
the `jac_prototype` of a SciML function. It needs SparseArrays.jl loaded.
"""
function sparse_prototype(kind, J)
    sparse_extension = Base.get_extension(CasADiCodegen, :CasADiCodegenSparseArraysExt)
    @requires sparse_extension !== nothing "$kind: sparse = true needs SparseArrays.jl; load it with `using SparseArrays`"
    sparse_extension.SparseArrays.SparseMatrixCSC(casadi.sparsity(J))
end

function check_sparse(kind, sparse::Bool, jac::Bool, inplace::Bool, options)
    @requires !sparse || (jac && inplace && !haskey(options, :jac_prototype)) "$kind: sparse = true needs jac = true and inplace = true, and makes jac_prototype itself"
end

"""
    check_derivatives(kind, f, i; keywords...)

Throw an `ArgumentError` if `f` has its derivatives by the argument `i` disabled and one of
the Boolean `keywords` of the constructor `kind` asks for them. The message names the
keywords to set to `false`. An `f` without that argument or without a result passes: the
constructor has its own message for it.
"""
function check_derivatives(kind, f::CasADiCodegen.Function, i::Int; keywords...)
    asked = ["`$name = false`" for (name, value) in keywords if value]
    isempty(asked) || i >= casadi.n_in(f) || casadi.n_out(f) == 0 || G.check_differentiable(kind, f, i; remedy = "; pass " * join(asked, " and "))
end

"""
    vector_field(kind, f, most; square = true) -> (arguments, value, observed)

Return the arguments of `f` as symbols, its first result on them, which is a column vector
of the size of the first argument (of any size without `square`), and its other results on
them, which are column vectors.
"""
function vector_field(kind, f::CasADiCodegen.Function, most::Int; square::Bool = true)
    @requires 1 <= casadi.n_in(f) <= most && casadi.n_out(f) >= 1 "$kind: the function \"$(casadi.name(f))\" must have 1 to $most arguments and at least one result"
    n = casadi.size1(casadi.sparsity_in(f, 0))
    m = square ? n : casadi.size1(casadi.sparsity_out(f, 0))
    @requires shape(casadi.sparsity_in(f, 0)) == (n, 1) && shape(casadi.sparsity_out(f, 0)) == (m, 1) "$kind: the first argument and the first result of \"$(casadi.name(f))\" must be column vectors$(square ? " of one size" : "")"
    @requires casadi.n_in(f) < 3 || shape(casadi.sparsity_in(f, 2)) == (1, 1) "$kind: the time of \"$(casadi.name(f))\" must have one element"
    @requires all(casadi.size2(casadi.sparsity_out(f, o)) == 1 for o in 1:casadi.n_out(f)-1) "$kind: the other results of \"$(casadi.name(f))\" must be column vectors"
    arguments = symbols(f)
    values = casadi.n_out(f) == 1 ? [f(arguments...)] : collect(f(arguments...))
    arguments, CasADiCodegen.densify(values[1]), map(CasADiCodegen.densify, values[2:end])
end

# Names of the variables of a solution, from the names of the symbols of CasADi.

import SymbolicIndexingInterface as SII

"""
    element_names(f, i) -> Vector{Symbol} or nothing

Return the names of the elements of argument `i` (from 0) of `f`: the names of its scalar
symbols, and for an MX symbol of several elements, its name and the index from 0, as CasADi
names the elements of an SX symbol. An MX argument may join column symbols with `vertcat`.
Return `nothing` when the argument has other symbols or is not dense.
"""
function element_names(f::CasADiCodegen.Function, i::Int)
    casadi.is_dense(casadi.sparsity_in(f, i)) || return nothing
    if casadi.is_a(f, "SXFunction")
        e = casadi.sx_in(f, i)
        n = casadi.numel(e)
        all(k -> casadi.is_symbolic(e[k]), 1:n) || return nothing
        return [Symbol(casadi.name(e[k])) for k in 1:n]
    end
    e = casadi.mx_in(f, i)
    n = casadi.numel(e)
    if casadi.is_symbolic(e)
        return n == 1 ? [Symbol(casadi.name(e))] : [Symbol(casadi.name(e), "_", k - 1) for k in 1:n]
    end
    casadi.is_valid_input(e) || return nothing
    parts = casadi.primitives(e)
    all(part -> casadi.size2(part) == 1 && casadi.is_dense(casadi.sparsity(part)), parts) && sum(casadi.numel, parts; init = 0) == n || return nothing
    names = [casadi.numel(part) == 1 ? [Symbol(casadi.name(part))] : [Symbol(casadi.name(part), "_", k - 1) for k in 1:casadi.numel(part)] for part in parts]
    reduce(vcat, names; init = Symbol[])
end

"""
    symbol_blocks(names) -> Vector{Pair{Symbol,UnitRange{Int}}}

Return `x => i:j` for each run `names[i:j] == [x_0, x_1, ...]` of more than one name, the
names of the elements of one symbol `x` of several elements.
"""
function symbol_blocks(names::AbstractVector)
    blocks = Pair{Symbol,UnitRange{Int}}[]
    i = 1
    while i <= length(names)
        head = match(r"^(.+)_0$", String(names[i]))
        stop = i
        while head !== nothing && stop < length(names) && names[stop+1] == Symbol(head[1], "_", stop + 1 - i)
            stop += 1
        end
        stop > i && push!(blocks, Symbol(head[1]) => i:stop)
        @assert stop >= i
        i = stop + 1
    end
    blocks
end

"The name of an observed variable as a property of `Names`, through which SciMLBase looks up a `Symbol`."
struct ObservedName
    name::Symbol
end

"""
    Names

The symbolic system of a SciML function made from a CasADi function: a
`SciMLBase.SymbolCache` with the names of the states, the parameters and the time, and the
functions `(u, p, t) -> value`, or `(u, p) -> value` without time, of the observed
variables by name; `SII.observed` also gives such a function for a state, a parameter or
the time by name. A property of it is an `ObservedName`, as SciMLBase expects of the
system of an observed variable. `blocks` holds the indices of each parameter symbol of
several elements by its name; these names are parameters but not `parameter_symbols`, so
that `remake` writes each element once.
"""
struct Names{S}
    cache::S
    observed::Dict{Symbol,Any}
    blocks::Dict{Symbol,UnitRange{Int}}
end
Base.getproperty(n::Names, name::Symbol) = ObservedName(name)
Base.propertynames(n::Names) = collect(keys(getfield(n, :observed)))

SII.symbolic_container(n::Names) = getfield(n, :cache)
SII.is_time_dependent(n::Names) = SII.is_time_dependent(getfield(n, :cache))
SII.constant_structure(::Names) = true
SII.all_symbols(n::Names) = [SII.all_symbols(getfield(n, :cache)); collect(keys(getfield(n, :observed)))]
SII.is_parameter(n::Names, name::Symbol) = haskey(getfield(n, :blocks), name) || SII.is_parameter(getfield(n, :cache), name)
SII.is_parameter(n::Names, other) = SII.is_parameter(getfield(n, :cache), other)
SII.parameter_index(n::Names, name::Symbol) = get(() -> SII.parameter_index(getfield(n, :cache), name), getfield(n, :blocks), name)
SII.parameter_index(n::Names, other) = SII.parameter_index(getfield(n, :cache), other)
SII.is_observed(n::Names, name::Symbol) = haskey(getfield(n, :observed), name)
SII.is_observed(::Names, ::ObservedName) = true
SII.is_observed(n::Names, names::Union{AbstractArray,Tuple}) = any(name -> SII.is_observed(n, name), names)
SII.is_observed(n::Names, other) = SII.is_observed(getfield(n, :cache), other)
# A state, a parameter or the time by name is also an observed function, as in ModelingToolkit.jl;
# `observe_state` of DynamicalSystemsBase.jl asks for it.
function SII.observed(n::Names, name::Symbol)
    haskey(getfield(n, :observed), name) && return getfield(n, :observed)[name]
    cache = getfield(n, :cache)
    @requires SII.is_variable(cache, name) || SII.is_parameter(n, name) || SII.is_independent_variable(cache, name) "the system has no state, parameter or observed variable named $name"
    getter(n, name)
end
SII.observed(n::Names, name::ObservedName) = SII.observed(n, name.name)
SII.observed(n::Names, other) = SII.observed(getfield(n, :cache), other)
function SII.observed(n::Names, names::Union{AbstractArray,Tuple})
    getters = map(name -> getter(n, name), names)
    (arguments...) -> map(g -> g(arguments...), getters)
end
function SII.get_all_timeseries_indexes(n::Names, name::Union{Symbol,ObservedName})
    observed = name isa ObservedName || SII.is_observed(n, name)
    !observed ? SII.get_all_timeseries_indexes(getfield(n, :cache), name) :
    SII.is_time_dependent(n) ? Set([SII.ContinuousTimeseries()]) : Set()
end

"The function `(u, p, t...) -> value` of the state, the parameter, the time or the observed variable `name` of `n`."
function getter(n::Names, name)
    SII.is_observed(n, name) && !(name isa Union{AbstractArray,Tuple}) && return SII.observed(n, name)
    cache = getfield(n, :cache)
    SII.is_variable(cache, name) && return (index = SII.variable_index(cache, name); (u, p, t...) -> u[index])
    SII.is_parameter(n, name) && return (index = SII.parameter_index(n, name); (u, p, t...) -> p[index])
    SII.is_independent_variable(cache, name) && return (u, p, t) -> t
    SII.observed(cache, name)
end

"""
    observed_functions(f, arguments, values, codegen) -> Dict{Symbol,Any}

Return the observed variables of the other results `values` of `f` on the symbols
`arguments`: result `o` with the name `y` gives `y`, its value, and for more than one
element also `y_0`, `y_1`, ..., each element.
"""
function observed_functions(f::CasADiCodegen.Function, arguments, values, codegen)
    observed = Dict{Symbol,Any}()
    for (o, value) in enumerate(values)
        name = casadi.name_out(f, o)
        # A result can have a name that CasADi refuses for a function, such as "θ".
        g = G.build_function(CasADiCodegen.Function("sciml_observed_$o", arguments, [value]); expression = Val{false}, codegen...)[1]
        call = length(arguments) == 1 ? (u, p, t...) -> g(u) : length(arguments) == 2 ? (u, p, t...) -> g(u, given(p)) : (u, p, t) -> g(u, given(p), t)
        n = casadi.size1(casadi.sparsity(value))
        observed[Symbol(name)] = n == 1 ? (arguments...) -> call(arguments...)[1] : (arguments...) -> collect(vec(call(arguments...)))
        for k in 1:(n == 1 ? 0 : n)
            observed[Symbol(name, "_", k - 1)] = (arguments...) -> call(arguments...)[k]
        end
    end
    observed
end

"""
    named_system(f, arguments, values, time, codegen; places = (0, 1, 2)) -> NamedTuple

Return the option `sys` of the SciML function of `f`, with the names of the elements of
its arguments (see `element_names`) and the observed variables of its other results
`values`, or no option when an argument has no names or a name occurs twice. Throw an
`ArgumentError` in that case when `f` has further results, since an observed variable
needs the names. `places` are the arguments of `f`, from 0, that hold the state, the
parameters and the time; the arguments after the state are optional.
"""
function named_system(f::CasADiCodegen.Function, arguments, values, time::Bool, codegen; places::NTuple{3,Int} = (0, 1, 2))
    states = element_names(f, places[1])
    parameters = casadi.n_in(f) > places[2] ? element_names(f, places[2]) : Symbol[]
    clock = !time ? Symbol[] : casadi.n_in(f) > places[3] ? element_names(f, places[3]) : [:t]
    outputs = [Symbol(casadi.name_out(f, o)) for o in 1:length(values)]
    elements = [Symbol(casadi.name_out(f, o), "_", k - 1) for (o, v) in enumerate(values) if casadi.size1(casadi.sparsity(v)) > 1 for k in 1:casadi.size1(casadi.sparsity(v))]
    named = !any(isnothing, (states, parameters, clock)) && (!time || length(clock) == 1) &&
            allunique([states; parameters; clock; outputs; elements])
    @requires named || isempty(values) "the further results of \"$(casadi.name(f))\" are observed variables, which need distinct names for the symbols of its arguments and for its results"
    named || return (;)
    # A parameter symbol of several elements is also one parameter, the vector of its elements.
    taken = Set([states; parameters; clock; outputs; elements])
    blocks = Dict{Symbol,UnitRange{Int}}(filter(block -> first(block) ∉ taken, symbol_blocks(parameters)))
    cache = time ? SII.SymbolCache(states, parameters, only(clock)) : SII.SymbolCache(states, parameters)
    (; sys = Names(cache, isempty(values) ? Dict{Symbol,Any}() : observed_functions(f, arguments, values, codegen), blocks))
end

"""
    SciMLBase.ODEFunction(f::CasADiCodegen.Function; jac = true, paramjac = true, jvp = false,
                          vjp = false, vjp_p = false, sparse = false, inplace = true,
                          specialize = SciMLBase.FullSpecialize, chunk_size = nothing, split_above = nothing,
                          optlevel = nothing, expand = true, cache = false, initialization = nothing,
                          solved_parameters = Symbol[], options...)

Make the SciML function of the ODE whose right side is the CasADi function `f(u)`,
`f(u, p)` or `f(u, p, t)`. It holds generated code for the right
side and for its Jacobians by the state (`jac`) and by the parameters (`paramjac`), which
`jac = false` or `paramjac = false` leaves out.

The first result of `f` is the right side, a column of the size of its first argument;
each further result, a column, is an observed variable. The states, the parameters, the
time and the observed variables have the names of the scalar symbols and of the results of
`f`, so a solution and a problem are indexed by name; a vector parameter is also one
parameter by its own name. A function of the time without parameters takes an empty
parameter argument, such as `SX(0, 1)`. A `sys` among the `options` replaces the names.
See [Use the generated code with SciML packages](@ref) for the naming rules.

# Keywords
- `jvp = false`, `vjp = false`, `vjp_p = false`: with `true`, the function has generated code
  for a product with a Jacobian, which forms no matrix: `jvp(Jv, v, u, p, t)` for `J v`,
  `vjp(Jv, v, u, p, t)` for `J' v`, and `vjp_p(Jv, v, u, p, t)` for `P' v`, where `J` is the
  Jacobian by the state and `P` that by the parameters. See
  [Solve large systems without a Jacobian matrix](@ref).
- `sparse = false`: with `true`, the function has a `jac_prototype`, a `SparseMatrixCSC`
  with the pattern of the Jacobian, into whose stored values `jac` writes. It needs
  SparseArrays.jl loaded, `jac = true` and `inplace = true`. The Jacobians also have an
  out-of-place method `jac(u, p, t)`, dense or of that pattern.
- `inplace = false`: out-of-place functions that return an `SVector` for the right side
  and for each product, and an `SMatrix` for each Jacobian, for an `SVector` state.
- `specialize = SciMLBase.FullSpecialize`: with `SciMLBase.AutoSpecialize`, the solver
  compiled for one model serves the next (see
  [Solver compile time for each new model](@ref)).
- `initialization = nothing`: a CasADi function with the arguments of `f` whose first
  result holds conditions `c(u, p, t) = 0` on the initial values, which the default
  `initializealg` solves with the algebraic equations (the zero rows of `mass_matrix`)
  before the first step. The unknowns are the state, whose values are a guess, and the
  parameters in `solved_parameters`, by name or by place; see
  [`initialization_problem`](@ref CasADiCodegen.initialization_problem) and
  [Initialize differential-algebraic equations](@ref).
- `chunk_size`, `split_above`, `optlevel`, `expand` and `cache` go to
  [`build_function`](@ref CasADiCodegen.build_function), the other `options` to
  `SciMLBase.ODEFunction`.

Throws an `ArgumentError` if a further result of `f` has no name to take (its arguments
are not made of named symbols, or a name occurs twice), if `vjp_p = true` comes with a
function `f(u)` without parameters, if the CasADi options `is_diff_in` and `is_diff_out`
of `f` disable a derivative that a keyword asks for, if `sparse = true` comes with
`jac = false` or `inplace = false` or without SparseArrays.jl, or with `inplace = false` if
an array has more than 1024 elements, which allows at most 32 states with `jac`.

# Examples
```julia
using CasADiCodegen
import SciMLBase

x = SX.sym("x")
v = SX.sym("v")
k = SX.sym("k")
t = SX.sym("t")
u = vcat(x, v)
du = vcat(v, -k * x)
energy = (v^2 + k * x^2) / 2
rhs = CasadiFunction("rhs", [u, k, t], [du, energy], ["u", "k", "t"], ["du", "energy"])
f = SciMLBase.ODEFunction(rhs)
u0 = [1.0, 0.0]
tspan = (0.0, pi)
p = [4.0]
problem = SciMLBase.ODEProblem(f, u0, tspan, p)
# After `solution = solve(problem, Tsit5())`: solution[:x], solution[:energy]
```
"""
function SciMLBase.ODEFunction(f::CasADiCodegen.Function; jac::Bool = true, paramjac::Bool = true, jvp::Bool = false,
                               vjp::Bool = false, vjp_p::Bool = false, sparse::Bool = false,
                               inplace::Bool = true, specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                               chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false,
                               initialization::Union{Nothing,CasADiCodegen.Function} = nothing,
                               solved_parameters::AbstractVector = Symbol[], options...)
    check_sparse("ODEFunction", sparse, jac, inplace, options)
    check_derivatives("ODEFunction", f, 0; jac, jvp, vjp)
    check_derivatives("ODEFunction", f, 1; paramjac, vjp_p)
    @requires initialization !== nothing || isempty(solved_parameters) "ODEFunction: solved_parameters needs initialization"
    @requires initialization === nothing || !haskey(options, :initialization_data) "ODEFunction: give initialization or initialization_data, not both"
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments, value, rhs, keywords = drift("ODEFunction", f, codegen; jac, paramjac, sparse, inplace, specialize, user_sys = haskey(options, :sys))
    start = initialization === nothing ? (;) :
            (; initialization_data = initialization_data(f, initialization, solved_parameters, get(options, :mass_matrix, LinearAlgebra.I), inplace, specialize, codegen))
    along = products("ODEFunction", arguments, value, 4, codegen; jvp, vjp, vjp_p, inplace, specialize)
    SciMLBase.ODEFunction{inplace,specialize}(rhs; start..., keywords..., along..., options...)
end
concrete(c::Call{N}) where {N} = Call{N,typeof(c.g!)}(c.g!)

"""
    drift(kind, f, codegen; jac, paramjac, sparse, inplace, specialize, user_sys) -> (arguments, value, rhs, keywords)

Return what the SciML function of a differential equation with the right side `f` takes
from it: the symbols of the arguments of `f`, the right side as an expression of them and as
generated code, and the keywords
`jac`, `paramjac`, `jac_prototype` (with `sparse`) and, unless `user_sys`, `sys`.
"""
function drift(kind, f::CasADiCodegen.Function, codegen; jac::Bool, paramjac::Bool, sparse::Bool, inplace::Bool, specialize, user_sys::Bool)
    arguments, value, observed = vector_field(kind, f, 3)
    wrap(name, expression; matrix = true) = sciml_function(name, arguments, expression, inplace; matrix, codegen...)
    # In place, a Jacobian also has an out-of-place method, which returns a new matrix of the shape of `result`.
    matrix_function(name, M, result) = inplace ? Allocating{3}(wrap(name, M), result) : wrap(name, M)
    J = jac ? CasADiCodegen.jacobian(value, arguments[1]) : nothing
    prototype = sparse ? (; jac_prototype = sparse_prototype(kind, J)) : (;)
    names = user_sys ? (;) : named_system(f, arguments, observed, true, codegen)
    # OrdinaryDiffEq.jl wraps the right side and the Jacobian of a function that is not
    # FullSpecialize, but not the Jacobian by the parameters, whose type would stay in that of the solver.
    pJ = paramjac && length(arguments) >= 2 ? (P = CasADiCodegen.jacobian(value, arguments[2]); matrix_function("paramjac", P, Val(shape(casadi.sparsity(P))))) : nothing
    keywords = (; jac = jac ? matrix_function("jac", J, sparse ? prototype.jac_prototype : Val(shape(casadi.sparsity(J)))) : nothing,
                paramjac = pJ !== nothing && inplace && specialize !== SciMLBase.FullSpecialize ? Opaque(pJ) : pJ,
                prototype..., names...)
    arguments, value, wrap("rhs", value; matrix = false), keywords
end

"""
    SciMLBase.SDEFunction(f::CasADiCodegen.Function, g::CasADiCodegen.Function; jac = true, paramjac = true,
                          sparse = false, inplace = true, specialize = SciMLBase.FullSpecialize,
                          chunk_size = nothing, split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML function of the stochastic differential equation
`du = f(u, p, t) dt + g(u, p, t) dW` from the CasADi drift `f` and noise `g`. It holds
generated code for the drift, the noise and the Jacobians of the drift.

`f` is as for [`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)), and the
keywords mean the same as there; its further results are observed variables.
`g` has the arguments of `f` and one result with a row per state:

- a column vector gives diagonal noise, with one Wiener process per state, or scalar noise,
  with one Wiener process for all, when the problem has a scalar Wiener process as its
  option `noise`, such as `WienerProcess(0.0, 0.0, 0.0)` of DiffEqNoiseProcess.jl, whose
  third value starts the auxiliary process that methods of high order such as `SRIW1` need;
- a matrix gives non-diagonal noise, with one Wiener process per column. The problem needs
  the option `noise_rate_prototype`, a matrix of the size of `g`, which
  [`SDEProblem`](@ref SciMLBase.SDEProblem(::CasADiCodegen.Function, ::CasADiCodegen.Function, ::Any, ::Any))
  makes.

The noise `g(out, u, p, t)` writes a dense matrix or a `SparseMatrixCSC` of any pattern,
which then takes the sparsity pattern of `g`. Its out-of-place method `g(u, p, t)` returns
a new vector or matrix. With `inplace = false` the noise returns an `SVector` or an
`SMatrix`.

# Examples
```julia
using CasADiCodegen
import SciMLBase

x = SX.sym("x")
mu = SX.sym("mu")
sigma = SX.sym("sigma")
t = SX.sym("t")
q = vcat(mu, sigma)
drift = CasadiFunction("drift", [x, q, t], [mu * x])
noise = CasadiFunction("noise", [x, q, t], [sigma * x])
f = SciMLBase.SDEFunction(drift, noise)          # geometric Brownian motion
```
"""
function SciMLBase.SDEFunction(f::CasADiCodegen.Function, g::CasADiCodegen.Function; jac::Bool = true, paramjac::Bool = true,
                               sparse::Bool = false, inplace::Bool = true,
                               specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                               chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    check_sparse("SDEFunction", sparse, jac, inplace, options)
    check_derivatives("SDEFunction", f, 0; jac)
    check_derivatives("SDEFunction", f, 1; paramjac)
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments, _, rhs, keywords = drift("SDEFunction", f, codegen; jac, paramjac, sparse, inplace, specialize, user_sys = haskey(options, :sys))
    SciMLBase.SDEFunction{inplace,specialize}(rhs, noise_function(f, g, arguments, inplace, codegen); keywords..., options...)
end

"""
    SciMLBase.SDEProblem(f::CasADiCodegen.Function, g::CasADiCodegen.Function, u0, tspan, p = SciMLBase.NullParameters();
                         jac = true, paramjac = true, sparse = false, inplace = true,
                         specialize = SciMLBase.FullSpecialize, chunk_size = nothing, split_above = nothing,
                         optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the stochastic differential equation with the drift `f` and the
noise `g` from the initial state `u0` over `tspan`. The function of the problem is
[`SDEFunction(f, g)`](@ref SciMLBase.SDEFunction(::CasADiCodegen.Function, ::CasADiCodegen.Function))
with the keywords before `options`, which go to `SciMLBase.SDEProblem`.

For a noise matrix, the problem has a `noise_rate_prototype` of zeros of the size of `g`:
a `Matrix`, with `sparse = true` a `SparseMatrixCSC` with the sparsity pattern of `g`, and
with `inplace = false` an `SMatrix`. An option `noise_rate_prototype` replaces it.

# Examples
```julia
using CasADiCodegen
import SciMLBase
using StochasticDiffEqLowOrder: LambaEM

x = SX.sym("x", 2)
drift = CasadiFunction("drift", [x], [-x])
G = [0.1 * x[1] 0.0 0.2; 0.0 0.3 * x[2] 0.2]       # three Wiener processes
noise = CasadiFunction("noise", [x], [G])
u0 = [1.0, 1.0]
tspan = (0.0, 1.0)
problem = SciMLBase.SDEProblem(drift, noise, u0, tspan)
solution = SciMLBase.solve(problem, LambaEM(); seed = 1)
```
"""
function SciMLBase.SDEProblem(f::CasADiCodegen.Function, g::CasADiCodegen.Function, u0, tspan, p = SciMLBase.NullParameters();
                              jac::Bool = true, paramjac::Bool = true, sparse::Bool = false, inplace::Bool = true,
                              specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                              chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    sde = SciMLBase.SDEFunction(f, g; jac, paramjac, sparse, inplace, specialize, chunk_size, split_above, optlevel, expand, cache)
    SciMLBase.SDEProblem(sde, float.(u0), tspan, p; noise_rate_prototype = noise_prototype(g, inplace, sparse), options...)
end

"""
    noise_shape(f, g) -> (rows, columns)

Return the size of the result of the noise `g` of the drift `f`, after a check that `g`
has the arguments of `f`, one result, and a row per state.
"""
function noise_shape(f::CasADiCodegen.Function, g::CasADiCodegen.Function)
    @requires casadi.n_in(g) == casadi.n_in(f) && all(shape(casadi.sparsity_in(g, i)) == shape(casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1) &&
              casadi.n_out(g) == 1 "SDEFunction: the noise \"$(casadi.name(g))\" must have the arguments of \"$(casadi.name(f))\" and one result"
    n = casadi.size1(casadi.sparsity_in(f, 0))
    @requires casadi.size1(casadi.sparsity_out(g, 0)) == n "SDEFunction: the noise \"$(casadi.name(g))\" must have $n rows, one per state; got $(casadi.size1(casadi.sparsity_out(g, 0)))"
    shape(casadi.sparsity_out(g, 0))
end

"""
    noise_prototype(g, inplace, sparse) -> AbstractMatrix or nothing

Return the `noise_rate_prototype` of a problem with the noise `g`: `nothing` for a column,
and for a matrix, zeros of its size: a `Matrix`, a `SparseMatrixCSC` of its pattern with
`sparse`, or an `SMatrix` out of place.
"""
function noise_prototype(g::CasADiCodegen.Function, inplace::Bool, sparse::Bool)
    n, m = shape(casadi.sparsity_out(g, 0))
    m == 1 && return nothing
    !inplace ? zero(StaticArrays.SMatrix{n,m,Float64}) : sparse ? sparse_prototype("SDEProblem", g(symbols(g)...)) : zeros(n, m)
end

"The generated noise of `g` on the symbols `arguments` of the drift `f`, as the `g` of a SciML function."
function noise_function(f::CasADiCodegen.Function, g::CasADiCodegen.Function, arguments, inplace::Bool, codegen)
    n, m = noise_shape(f, g)
    value = g(arguments...)
    m == 1 && (value = CasADiCodegen.densify(value))
    call = sciml_function("noise", arguments, value, inplace; matrix = m > 1, codegen...)
    inplace || return call
    m == 1 && return Allocating{3}(call, Val((n,)))
    _, _, colptr, rowval = G.sparsity_tuple(casadi.sparsity_out(g, 0))
    Allocating{3}(Patterned(call, colptr, rowval), Val((n, m)))
end

"""
    Patterned(call, colptr, rowval)

The in-place noise `call(out, u, p, t)` of a matrix whose sparsity pattern has the column
pointers `colptr` and the rows `rowval`, from 1. It first gives a sparse `out` that pattern:
a solver makes the matrices of its caches with `zero` of the prototype, which has no stored
entries.
"""
struct Patterned{F}
    call::F
    colptr::Vector{Int}
    rowval::Vector{Int}
end
function (n::Patterned)(out, u, p, t)
    # `is_stored` is true for a sparse matrix only, whose methods the extension for SparseArrays.jl defines.
    G.Helpers.is_stored(out) && Base.get_extension(CasADiCodegen, :CasADiCodegenSparseArraysExt).take_pattern!(out, n.colptr, n.rowval)
    n.call(out, u, p, t)
end

"""
    SciMLBase.DiscreteFunction(f::CasADiCodegen.Function; inplace = true, specialize = SciMLBase.FullSpecialize,
                               chunk_size = nothing, split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML function of the map `u⁺ = f(u, p, t)` of a discrete-time system from the
CasADi function `f(u)`, `f(u, p)` or `f(u, p, t)`. It holds generated code for the map.

The first result of `f` is the next state, a column vector of the size of its first
argument. The solver `FunctionMap` of OrdinaryDiffEqFunctionMap.jl calls the map with the
time of the next state, `t + dt`. Each further result, a column vector, is an observed
variable, which a solution computes from each saved state at the time of that state. The
states, the parameters, the time and the observed variables have names as for
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)), and the keywords
mean the same as there. With `inplace = false` the map returns an `SVector`. The other
`options` go to `SciMLBase.DiscreteFunction`.

# Examples
```julia
using CasADiCodegen
import SciMLBase

using OrdinaryDiffEqFunctionMap: FunctionMap

x = SX.sym("x")
r = SX.sym("r")
logistic = CasadiFunction("logistic", [x, r], [r * x * (1 - x)])
f = SciMLBase.DiscreteFunction(logistic)
u0 = [0.2]
tspan = (0.0, 50.0)
p = [3.2]
problem = SciMLBase.DiscreteProblem(f, u0, tspan, p)
solution = SciMLBase.solve(problem, FunctionMap())
solution[:x]
```
"""
function SciMLBase.DiscreteFunction(f::CasADiCodegen.Function; inplace::Bool = true,
                                    specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                                    chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments, value, observed = vector_field("DiscreteFunction", f, 3)
    names = haskey(options, :sys) ? (;) : named_system(f, arguments, observed, true, codegen)
    SciMLBase.DiscreteFunction{inplace,specialize}(sciml_function("map", arguments, value, inplace; codegen...); names..., options...)
end

"""
    SciMLBase.DiscreteProblem(f::CasADiCodegen.Function, u0, tspan, p = SciMLBase.NullParameters();
                              inplace = true, specialize = SciMLBase.FullSpecialize, chunk_size = nothing,
                              split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the map `u⁺ = f(u, p, t)` from the initial state `u0` over
`tspan`. The function of the problem is
[`DiscreteFunction(f)`](@ref SciMLBase.DiscreteFunction(::CasADiCodegen.Function)) with the
keywords before `options`, which go to `SciMLBase.DiscreteProblem`. `FunctionMap` steps with
`dt = 1` unless `solve` receives another `dt`.
"""
function SciMLBase.DiscreteProblem(f::CasADiCodegen.Function, u0, tspan, p = SciMLBase.NullParameters();
                                   inplace::Bool = true, specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                                   chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    map = SciMLBase.DiscreteFunction(f; inplace, specialize, chunk_size, split_above, optlevel, expand, cache)
    SciMLBase.DiscreteProblem(map, float.(u0), tspan, p; options...)
end

"A generated in-place function `g!` of `N` of the arguments (u⁺, u, p, t), as the residual `(out, u⁺, u, p, t)` of an implicit map."
struct ImplicitCall{N,G}
    g!::G
end
(c::ImplicitCall{2})(out, v, u, p, t) = (@inline c.g!((out,), (v, u)); nothing)
(c::ImplicitCall{3})(out, v, u, p, t) = (@inline c.g!((out,), (v, u, given(p))); nothing)
(c::ImplicitCall{4})(out, v, u, p, t) = (@inline c.g!((out,), (v, u, given(p), t)); nothing)
"A generated out-of-place function `g` of `N` of the arguments (u⁺, u, p, t), which returns a static vector."
struct ImplicitStatic{N,G}
    g::G
end
(s::ImplicitStatic{2})(v, u, p, t) = s.g(v, u)
(s::ImplicitStatic{3})(v, u, p, t) = s.g(v, u, given(p))
(s::ImplicitStatic{4})(v, u, p, t) = s.g(v, u, given(p), t)
SciMLBase.numargs(::ImplicitCall) = [5]
SciMLBase.numargs(::ImplicitStatic) = [4]

"""
    SciMLBase.ImplicitDiscreteFunction(f::CasADiCodegen.Function; inplace = true,
                                       specialize = SciMLBase.FullSpecialize, chunk_size = nothing,
                                       split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML function of the implicit map `0 = f(u⁺, u, p, t)` of a discrete-time system
from the CasADi function `f(u⁺, u)`, `f(u⁺, u, p)` or `f(u⁺, u, p, t)`. It holds generated
code for the residual.

The first two arguments are the next and the current state, column vectors of one size.
The one result, a column vector, is the residual. The solver `IDSolve` of
ImplicitDiscreteSolve.jl solves `f(u⁺, u, p, t + dt) = 0` for `u⁺` at each step; its
nonlinear solver differentiates the residual with dual numbers, since a
`SciMLBase.ImplicitDiscreteFunction` holds no Jacobian. A residual of more elements than
the state gives the function a `resid_prototype` of zeros of its size, and the step is
then a least-squares problem.

By default `IDSolve` takes the initial state `u0` of the problem as the state before the
first time: it solves `f(u, u0, p, t0) = 0` and starts from `u`. With
`initializealg = SciMLBase.NoInit()` it starts from `u0`, whose algebraic elements must
then satisfy their equations. `IDSolve` adapts its steps to the convergence of the
nonlinear solver unless it receives `adaptive = false` and a `dt`.

The states have the names of the elements of `u⁺`, and the parameters and the time those
of `p` and `t`, as for
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)), whose keywords have
the same meaning here. With `inplace = false` the residual returns an
`SVector`; `IDSolve` does not take that form, since it writes the state in place. The
other `options` go to `SciMLBase.ImplicitDiscreteFunction`.
"""
function SciMLBase.ImplicitDiscreteFunction(f::CasADiCodegen.Function; inplace::Bool = true,
                                            specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                                            chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    @requires 2 <= casadi.n_in(f) <= 4 && casadi.n_out(f) == 1 "ImplicitDiscreteFunction: the function \"$(casadi.name(f))\" must have 2 to 4 arguments and one result"
    n = casadi.size1(casadi.sparsity_in(f, 0))
    @requires shape(casadi.sparsity_in(f, 0)) == (n, 1) && shape(casadi.sparsity_in(f, 1)) == (n, 1) && casadi.size2(casadi.sparsity_out(f, 0)) == 1 "ImplicitDiscreteFunction: the next and the current state of \"$(casadi.name(f))\" must be column vectors of the same size, and its result a column vector"
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments = symbols(f)
    value = CasADiCodegen.densify(f(arguments...))
    m = casadi.size1(casadi.sparsity(value))
    names = haskey(options, :sys) ? (;) : named_system(f, arguments, [], true, codegen; places = (0, 2, 3))
    prototype = m == n || haskey(options, :resid_prototype) ? (;) :
                (; resid_prototype = inplace ? zeros(m) : zero(StaticArrays.SVector{m,Float64}))
    residual = if inplace
        g! = inplace_form("residual", arguments, value; codegen...)
        ImplicitCall{length(arguments),typeof(g!)}(g!)
    else
        g = outofplace("residual", arguments, value; matrix = false, codegen...).g
        ImplicitStatic{length(arguments),typeof(g)}(g)
    end
    SciMLBase.ImplicitDiscreteFunction{inplace,specialize}(residual; prototype..., names..., options...)
end

"""
    SciMLBase.ImplicitDiscreteProblem(f::CasADiCodegen.Function, u0, tspan, p = SciMLBase.NullParameters();
                                      inplace = true, specialize = SciMLBase.FullSpecialize, chunk_size = nothing,
                                      split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the implicit map `0 = f(u⁺, u, p, t)` from the initial state `u0`
over `tspan`. The function of the problem is
[`ImplicitDiscreteFunction(f)`](@ref SciMLBase.ImplicitDiscreteFunction(::CasADiCodegen.Function))
with the keywords before `options`, which go to `SciMLBase.ImplicitDiscreteProblem`.
"""
function SciMLBase.ImplicitDiscreteProblem(f::CasADiCodegen.Function, u0, tspan::Tuple, p = SciMLBase.NullParameters();
                                           inplace::Bool = true, specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                                           chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    residual = SciMLBase.ImplicitDiscreteFunction(f; inplace, specialize, chunk_size, split_above, optlevel, expand, cache)
    SciMLBase.ImplicitDiscreteProblem(residual, float.(u0), tspan, p; options...)
end

"""
    algebraic_rows(mass) -> Vector{Int}

Return the rows of zeros of the mass matrix `mass`, which are the algebraic equations.
"""
algebraic_rows(mass::LinearAlgebra.UniformScaling) = Int[]
algebraic_rows(mass::AbstractMatrix) = [i for i in axes(mass, 1) if all(iszero, view(mass, i, :))]

"""
    parameter_places(f, solved) -> Vector{Int}

Return the places, from 1, of the parameters `solved` of `f`, each given by its place or by
its name (see `element_names`).
"""
function parameter_places(f::CasADiCodegen.Function, solved::AbstractVector)
    np = casadi.n_in(f) >= 2 ? casadi.nnz_in(f, 1) : 0
    names = np > 0 ? element_names(f, 1) : Symbol[]
    place(i::Integer) = (@requires 1 <= i <= np "ODEFunction: $i is not a parameter of \"$(casadi.name(f))\", which has $np"; Int(i))
    function place(name::Symbol)
        found = names === nothing ? nothing : findfirst(==(name), names)
        @requires found !== nothing "ODEFunction: $name is not a parameter of \"$(casadi.name(f))\""
        found
    end
    places = map(place, solved)
    @requires allunique(places) "ODEFunction: a parameter occurs twice in solved_parameters"
    collect(Int, places)
end

"""
    Initialization(n, solved, fixed, time, static)

The maps between a SciML problem and its initialization problem. The problem has a state
of `n` elements, a static array when `static`. The initialization problem has the unknowns
`[u; p[solved]]` and the parameters `[p[fixed]; t]`, or `p[fixed]` without `time`, in
vectors of `Float64`. Called as `update_initializeprob!`, it writes into them the current
state, parameters and time of a problem or an integrator. It writes in place because
`remake` of a SciML problem rebuilds the initialization data with an in-place update;
`StateMap` and `ParameterMap` take the solution back.
"""
struct Initialization
    n::Int
    solved::Vector{Int}
    fixed::Vector{Int}
    time::Bool
    static::Bool
end
parameter_vector(p::AbstractArray) = vec(p)
parameter_vector(p) = Float64[]
function (s::Initialization)(problem, provider)
    u, p = SII.state_values(provider), parameter_vector(SII.parameter_values(provider))
    w, q = problem.u0, problem.p
    T = promote_type(eltype(u), eltype(p))
    @requires T <: Float64 || Float64 <: T "initialization: the state and the parameters have the number type $T, and the initialization problem holds Float64"
    @requires length(u) == s.n && length(w) == s.n + length(s.solved) "initialization: the state has $(length(u)) elements, and the initialization problem was made for $(s.n)"
    copyto!(w, 1, vec(u), 1, s.n)
    copyto!(w, s.n + 1, p[s.solved], 1, length(s.solved))
    copyto!(q, 1, p[s.fixed], 1, length(s.fixed))
    s.time && (q[end] = SII.current_time(provider))
    nothing
end
"The state of the solution of the initialization problem of `Initialization`."
struct StateMap
    s::Initialization
end
(m::StateMap)(solution) = m.s.static ? StaticArrays.SVector{m.s.n}(solution.u[1:m.s.n]) : solution.u[1:m.s.n]
"The parameters of a problem with the solved parameters of the solution of its initialization problem."
struct ParameterMap
    s::Initialization
end
function (m::ParameterMap)(provider, solution)
    p = SII.parameter_values(provider)
    q = Vector{promote_type(eltype(p), eltype(solution.u))}(vec(p))
    q[m.s.solved] .= solution.u[m.s.n+1:end]
    p isa StaticArrays.StaticArray ? StaticArrays.SVector{length(q)}(q) : q
end

"""
    CasADiCodegen.initialization_problem(problem::SciMLBase.ODEProblem) -> SciMLBase.NonlinearProblem or SciMLBase.NonlinearLeastSquaresProblem

Return the initialization problem of `problem`, whose function comes from
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)) with `initialization`,
at the initial state, parameters and time of `problem`.

Its unknowns are the state and then the solved parameters, which start from their values in
`problem`; its parameters are the other parameters and then the initial time. Its residual
holds the algebraic equations and then the conditions. The solver of the ODE solves this
problem before its first step; solve it alone to see whether the conditions can be met, and
read its residual at the solution.

# Examples
```julia
initial = CasADiCodegen.initialization_problem(problem)
solution = SciMLBase.solve(initial, SimpleNewtonRaphson())
solution.resid
```
"""
function CasADiCodegen.initialization_problem(problem::SciMLBase.ODEProblem)
    data = problem.f.initialization_data
    @requires data isa SciMLBase.OverrideInitData && data.update_initializeprob! isa Initialization "initialization_problem: the function of the problem has no initialization of CasADiCodegen; give initialization to ODEFunction"
    stored = data.initializeprob
    data.update_initializeprob!(stored, problem)
    # A copy, since the solver of the ODE writes into the stored problem.
    stored isa SciMLBase.NonlinearLeastSquaresProblem ? SciMLBase.NonlinearLeastSquaresProblem(stored.f, copy(stored.u0), copy(stored.p)) :
                                                         SciMLBase.NonlinearProblem(stored.f, copy(stored.u0), copy(stored.p))
end

"""
    CasADiCodegen.natural_continuation(problem::SciMLBase.AbstractNonlinearProblem, alg, values; parameter, halvings = 3, options...) -> Vector{Pair{Float64,<:SciMLBase.NonlinearSolution}}

Solve `problem` with `alg` for each value of one parameter in `values`, in order, each
solve starting from the solution of the one before. This is natural continuation, as for
the width of a smoothed switch falling toward zero. The method exists once SciMLBase.jl is
loaded.

`parameter` is an `Integer`, the place of the parameter in `problem.p`, a vector, or a
`Symbol` or a `String`, the name of a parameter of the problem. A problem whose function
is the
[`NonlinearFunction`](@ref SciMLBase.NonlinearFunction(::CasADiCodegen.Function)) of a
CasADi function `f(u, p)` names each parameter after its scalar symbol in `p`. The first
solve starts from `problem.u0`. `options` go to `solve`.

When a solve fails, values between the last solved one and the failed one are tried
first: the geometric mean when both are positive, else the arithmetic mean, at most
`halvings` times for each value of `values`, while a floating-point number lies between
the two. Each value is rounded to the floating-point type of the parameter. Before the first value, the value of the
parameter in `problem`, with `problem.u0`, stands for the last one solved. A solve fails
when its return code is not successful, or when the solve throws `AssertionError` (a
failed check of generated code), `DomainError` or `LinearAlgebra.SingularException`; other
errors propagate.

Return one pair `value => solution` for each value solved, intermediate ones included. The
sequence stops at the first value that fails after its `halvings` tries. Its pair is the
last one, with the return code of the solve, or `ReturnCode.Failure` for an error; so
`SciMLBase.successful_retcode(last(path).second)` tells whether it reached the last value.
For a path with turning points, use the extension for BifurcationKit.jl.

Throws an `ArgumentError` if `values` is empty or not finite in that type, if `halvings` is negative,
if a place is outside `problem.p` or the parameters are not a vector, if a name is
unknown, or if `parameter` has another type.

# Examples
```julia
using CasADiCodegen
using SimpleNonlinearSolve: SimpleNewtonRaphson
import SciMLBase

z = MX.sym("z")
width = MX.sym("width")
equation = z - 3 + CasADiCodegen.smooth_sign(z - 1, width)
residual = CasadiFunction("residual", [z, width], [equation])
f = SciMLBase.NonlinearFunction(residual)
problem = SciMLBase.NonlinearProblem(f, [0.0], [1.0])
widths = [0.1, 0.01, 1e-3]
path = CasADiCodegen.natural_continuation(problem, SimpleNewtonRaphson(), widths;
                                          parameter = :width)
root = last(path).second.u                                  # near [2.0]
```
"""
function CasADiCodegen.natural_continuation(problem::SciMLBase.AbstractNonlinearProblem, alg, values; parameter,
                                            halvings::Integer = 3, options...)
    @requires !isempty(values) && all(v -> v isa Real && isfinite(v), values) "natural_continuation: the values must be finite numbers, at least one"
    @requires halvings >= 0 "natural_continuation: halvings must be 0 or more; got $halvings"
    value_of, remade = continuation_parameter(problem, parameter)
    # The parameter stores each value in its own type, so the values of the path are of that type.
    T = float(typeof(value_of(problem)))
    targets = T.(values)
    @requires all(isfinite, targets) "natural_continuation: a value is too large for the type $T of the parameter"
    path = Pair{Float64,Any}[]
    function record!(value, solution)
        @ensures value_of(solution.prob) == value "natural_continuation: the solution at $value has the parameter $(value_of(solution.prob))"
        push!(path, Float64(value) => solution)
    end
    solved, u = T(value_of(problem)), problem.u0
    for target in targets
        attempt, tries = target, 0
        while true
            # Loop invariant: `u` solves the problem at the value `solved`, or is the start.
            solution = continuation_step(remade(problem, u, attempt), alg; options...)
            if SciMLBase.successful_retcode(solution)
                record!(attempt, solution)
                solved, u = attempt, solution.u
                attempt == target && break
                attempt = target
            else
                middle = tries < halvings ? value_between(solved, attempt) : nothing
                if middle === nothing
                    record!(attempt, solution)
                    return [value => s for (value, s) in path]
                end
                tries += 1
                attempt = middle
            end
        end
    end
    [value => s for (value, s) in path]
end

"""
    value_between(a, b) -> value or nothing

The geometric mean of two positive numbers, else the arithmetic mean, without overflow or
underflow; `nothing` when no number between `a` and `b` is found.
"""
function value_between(a::T, b::T) where {T}
    low, high = minmax(a, b)
    if low > 0
        middle = sqrt(low) * sqrt(high)
        low < middle < high && return middle
    end
    middle = low / 2 + high / 2
    low < middle < high ? middle : nothing
end

"""
    continuation_parameter(problem, parameter) -> (value_of, remade)

The functions that read the parameter `parameter` of a problem, a place in a vector of
parameters or a name, and that remake the problem with a start and a value of it.
"""
function continuation_parameter(problem, parameter)
    parameter isa AbstractString && (parameter = Symbol(parameter))
    if parameter isa Symbol
        @requires SII.is_parameter(problem, parameter) "natural_continuation: the problem has no parameter named $(repr(parameter))"
        read = SII.getp(problem, parameter)
        return (p -> read(p)), ((p, u, value) -> SciMLBase.remake(p; u0 = copy(u), p = [parameter => value]))
    end
    @requires parameter isa Integer "natural_continuation: the parameter must be a place or a name; got $(repr(parameter))"
    @requires problem.p isa AbstractVector "natural_continuation: the parameters of the problem are not a vector; give the parameter by name"
    @requires parameter in eachindex(problem.p) "natural_continuation: the problem has $(length(problem.p)) parameters; the place $parameter is not one of them"
    function remade(p, u, value)
        q = p.p isa StaticArrays.StaticArray ? StaticArrays.setindex(float(p.p), value, parameter) : (r = float(collect(p.p)); r[parameter] = value; r)
        SciMLBase.remake(p; u0 = copy(u), p = q)
    end
    (p -> p.p[parameter]), remade
end

"Solve `problem`; an error of the generated code or of a singular step gives a failed solution."
function continuation_step(problem, alg; options...)
    try
        SciMLBase.solve(problem, alg; options...)
    catch err
        err isa Union{AssertionError,DomainError,LinearAlgebra.SingularException} || rethrow()
        SciMLBase.build_solution(problem, alg, problem.u0, nothing; retcode = SciMLBase.ReturnCode.Failure)
    end
end

"""
    initialization_data(f, conditions, solved, mass, inplace, specialize, codegen) -> SciMLBase.OverrideInitData

Return the initialization of the SciML function of `f` with the mass matrix `mass`: the
problem of the algebraic equations of `f` and the conditions `conditions(u, p, t) = 0`,
with the unknowns `u` and the parameters `solved`. It is a `NonlinearProblem` when it has
as many equations as unknowns, and a `NonlinearLeastSquaresProblem` otherwise.
"""
function initialization_data(f::CasADiCodegen.Function, conditions::CasADiCodegen.Function, solved::AbstractVector, mass, inplace::Bool, specialize, codegen)
    k = casadi.n_in(f)
    @requires casadi.n_in(conditions) == k && all(shape(casadi.sparsity_in(conditions, i)) == shape(casadi.sparsity_in(f, i)) for i in 0:k-1) &&
              casadi.n_out(conditions) >= 1 && casadi.size2(casadi.sparsity_out(conditions, 0)) == 1 "ODEFunction: the conditions \"$(casadi.name(conditions))\" must have the arguments of \"$(casadi.name(f))\" and a column vector as their first result"
    places = parameter_places(f, solved)
    # The equations are the algebraic rows of `f` and the conditions; the unknowns are the state and the solved parameters.
    for g in (isempty(algebraic_rows(mass)) ? (conditions,) : (f, conditions)), i in (isempty(places) ? (0,) : (0, 1))
        G.check_differentiable("ODEFunction: the initialization", g, i)
    end
    n, np = casadi.nnz_in(f, 0), k >= 2 ? casadi.nnz_in(f, 1) : 0
    fixed = setdiff(1:np, places)
    T = casadi.is_a(f, "SXFunction") && casadi.is_a(conditions, "SXFunction") ? CasADiCodegen.SX : CasADiCodegen.MX
    # Scalar symbols with the names of the state and of the parameters, so that the initialization problem has them.
    states, parameters = element_names(f, 0), np > 0 ? element_names(f, 1) : Symbol[]
    named = states !== nothing && parameters !== nothing
    scalar(name, i) = T.sym(named ? string(name) : "w_$i")
    u = [scalar(named ? states[i] : nothing, i) for i in 1:n]
    p = Vector{T}(undef, np)
    for (j, i) in enumerate(places)
        p[i] = scalar(named ? parameters[i] : nothing, n + j)
    end
    for i in fixed
        p[i] = T.sym(named ? string(parameters[i]) : "q_$i")
    end
    t = T.sym("t")
    arguments = [vcat(u...), vcat(p...), t][1:k]
    call(g) = (r = g(arguments...); CasADiCodegen.densify(casadi.n_out(g) == 1 ? r : r[1]))
    column(parts) = isempty(parts) ? T(0, 1) : vcat(parts...)
    value, extra = call(f), call(conditions)
    equations = column([[value[i] for i in algebraic_rows(mass)]; [extra[i] for i in 1:casadi.size1(casadi.sparsity(extra))]])
    unknowns = column([u; p[places]])
    known = column(k >= 3 ? [p[fixed]; t] : p[fixed])
    residual = CasADiCodegen.Function("initialization", [unknowns, known], [equations])
    # The problem is in place also for an out-of-place ODE, since its update writes into its vectors.
    g = SciMLBase.NonlinearFunction(residual; specialize, codegen...)
    # Without full specialization, the type of the function, and so of the ODEFunction, does
    # not depend on the conditions, so that the solvers compiled for one set of conditions serve the next.
    if specialize !== SciMLBase.FullSpecialize
        g = SciMLBase.NonlinearFunction{true,specialize}(OpaqueNonlinear(g.f); jac = OpaqueNonlinear(g.jac), g.resid_prototype, g.sys)
    end
    m, w = casadi.size1(casadi.sparsity(equations)), zeros(n + length(places))
    problem = m == length(w) ? SciMLBase.NonlinearProblem(g, w, zeros(casadi.numel(known))) :
              SciMLBase.NonlinearLeastSquaresProblem(g, w, zeros(casadi.numel(known)))
    s = Initialization(n, places, fixed, k >= 3, !inplace)
    SciMLBase.OverrideInitData(problem, s, StateMap(s), isempty(places) ? nothing : ParameterMap(s))
end

"""
    SciMLBase.NonlinearFunction(f::CasADiCodegen.Function; jac = true, jvp = false, vjp = false,
                                sparse = false, inplace = true,
                                specialize = SciMLBase.FullSpecialize, chunk_size = nothing,
                                split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML function of the equations `f(u) = 0` or `f(u, p) = 0`, where `f` is
a CasADi function. It holds generated code for the residual and for its Jacobian (`jac`).

The first result of `f` is the residual, a column vector; each further result is an
observed variable. A residual of another size than the first argument of `f` gives the
function a `resid_prototype` of zeros of that size, for a
`SciMLBase.NonlinearLeastSquaresProblem`. Set `jac = false` to leave the Jacobian out.
The names, the keywords `jvp`, `vjp`, `sparse`, `inplace`, `specialize` and those of the code mean what
they mean for `ODEFunction`, without the time; in place, the Jacobian also has the
out-of-place method `jac(u, p)`. The other `options` go to
`SciMLBase.NonlinearFunction`.

Throws an `ArgumentError` if the CasADi options `is_diff_in` and `is_diff_out` of `f`
disable a derivative that a keyword asks for.

# Examples
```julia
residual = CasADiCodegen.Function("r", [z, q], [equations])
problem = SciMLBase.NonlinearProblem(SciMLBase.NonlinearFunction(residual), z0, q0)
```
"""
function SciMLBase.NonlinearFunction(f::CasADiCodegen.Function; jac::Bool = true, jvp::Bool = false, vjp::Bool = false,
                                     sparse::Bool = false, inplace::Bool = true,
                                     specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                                     chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    check_sparse("NonlinearFunction", sparse, jac, inplace, options)
    check_derivatives("NonlinearFunction", f, 0; jac, jvp, vjp)
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    arguments, value, observed = vector_field("NonlinearFunction", f, 2; square = false)
    wrap(name, expression; matrix = true) = sciml_function(name, arguments, expression, inplace; matrix, codegen...)
    J = jac ? CasADiCodegen.jacobian(value, arguments[1]) : nothing
    m = casadi.size1(casadi.sparsity(value))
    residual = m == casadi.size1(arguments[1]) || haskey(options, :resid_prototype) ? (;) :
               (; resid_prototype = inplace ? zeros(m) : zeros(StaticArrays.SVector{m,Float64}))
    prototype = sparse ? (; jac_prototype = sparse_prototype("NonlinearFunction", J), residual...) : residual
    names = haskey(options, :sys) ? (;) : named_system(f, arguments, observed, false, codegen)
    # In place, the Jacobian also has an out-of-place method, which returns a new matrix.
    jacobian = !jac ? nothing : inplace ? Allocating{2}(wrap("jac", J), sparse ? prototype.jac_prototype : Val(shape(casadi.sparsity(J)))) : wrap("jac", J)
    SciMLBase.NonlinearFunction{inplace,specialize}(wrap("residual", value; matrix = false);
        jac = jacobian, products("NonlinearFunction", arguments, value, 3, codegen; jvp, vjp, inplace, specialize)...,
        prototype..., names..., options...)
end

"""
    SciMLBase.OptimizationFunction(objective::CasADiCodegen.Function, constraints = nothing; hess = true,
                                   hv = false, cons_jvp = false, cons_vjp = false,
                                   sparse = false, lag_h = sparse && hess, chunk_size = nothing,
                                   split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML function of an optimization problem from the CasADi functions `objective(x)`
or `objective(x, p)` and, if the problem has them, `constraints` with the same arguments.

The result holds generated code for the objective, its gradient (`grad`) and its Hessian
(`hess`). With constraints it also holds `cons`, their Jacobian `cons_j`, and, unless
`lag_h`, `cons_h(H, x, p)`, where `H` has one matrix per constraint. `hess = false` leaves
out the second derivatives, for a solver that uses first derivatives only; their code can
take long to build.

`hv = true`, `cons_jvp = true` and `cons_vjp = true` add generated code for products that
form no matrix: `hv(Hv, x, v, p)` with the Hessian of the objective, `cons_jvp(Jv, x, v, p)`
with the Jacobian of the constraints, and `cons_vjp(Jv, x, v, p)` with its transpose. The
last two need constraints.

Each of `grad`, `hess`, `cons`, `cons_j` and `cons_h` is in place, as `hess(H, x, p)`, and
also has the out-of-place method `hess(x, p)`, which returns a new array. Optimization.jl
calls these functions and differentiates nothing, also for a solver that needs the
second derivatives.

The matrices are dense unless `sparse = true`. Then `hess`, `cons_j` and `cons_h` write the
stored values of a `SparseMatrixCSC` with CasADi's sparsity pattern, which the result
holds as `hess_prototype`, `cons_jac_prototype` and `cons_hess_prototype`; `options` must
not hold a prototype then. It needs SparseArrays.jl loaded.

`lag_h = true` needs `sparse = true` and `hess = true`. It adds the Hessian of the Lagrange
function `σ f + μ' g`, as `lag_h(h, x, σ, μ, p)`, in place of `cons_h`: `h` receives the
stored values of its upper triangle, whose pattern is `lag_hess_prototype`. Ipopt, through
OptimizationIpopt.jl, then makes one call per iteration in place of one Hessian per
constraint.

`chunk_size`, `split_above`, `optlevel`, `expand` and `cache` go to
[`build_function`](@ref CasADiCodegen.build_function). The other `options` go to
`SciMLBase.OptimizationFunction`. `x` must be a column vector, and the objective one number.
The constraints must be a column vector.

Throws an `ArgumentError` if the CasADi options `is_diff_in` and `is_diff_out` of
`objective` or `constraints` disable the derivatives by `x`.

# Examples
```julia
using SparseArrays

x = SX.sym("x", 2)
objective = CasADiCodegen.Function("cost", [x], [(x[1] - 1)^2 + x[2]^2])
constraints = CasADiCodegen.Function("cons", [x], [x[1] + x[2]])
f = SciMLBase.OptimizationFunction(objective, constraints; sparse = true)
x0 = [0.0, 0.0]
problem = SciMLBase.OptimizationProblem(f, x0; lcons = [1.0], ucons = [1.0])
```
"""
function SciMLBase.OptimizationFunction(objective::CasADiCodegen.Function, constraints::Union{Nothing,CasADiCodegen.Function} = nothing;
                                        hess::Bool = true, hv::Bool = false, cons_jvp::Bool = false, cons_vjp::Bool = false,
                                        sparse::Bool = false, lag_h::Bool = sparse && hess,
                                        chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    @requires !lag_h || (sparse && hess) "OptimizationFunction: lag_h = true needs sparse = true and hess = true"
    @requires !sparse || !any(haskey(options, k) for k in (:hess_prototype, :cons_jac_prototype, :cons_hess_prototype, :lag_hess_prototype)) "OptimizationFunction: sparse = true makes the prototypes itself"
    @requires constraints !== nothing || !(cons_jvp || cons_vjp) "OptimizationFunction: cons_jvp = true and cons_vjp = true need constraints"
    codegen = codegen_options(; chunk_size, split_above, optlevel, expand, cache)
    n = casadi.n_in(objective)
    @requires 1 <= n <= 2 && casadi.n_out(objective) == 1 && shape(casadi.sparsity_out(objective, 0)) == (1, 1) "OptimizationFunction: the objective must have 1 or 2 arguments and one number as its result"
    @requires casadi.size2(casadi.sparsity_in(objective, 0)) == 1 "OptimizationFunction: the unknown must be a column vector"
    G.check_differentiable("OptimizationFunction", objective, 0)
    arguments = symbols(objective)
    x = arguments[1]
    cost = CasADiCodegen.densify(objective(arguments...))
    # Each function is in place, with an out-of-place method that returns a new array: dense, or a copy of the sparse prototype.
    result(M) = sparse ? sparse_prototype("OptimizationFunction", M) : Val(shape(casadi.sparsity(M)))
    call(name, expression, new) = Allocating{2}(sciml_function(name, arguments, expression, true; codegen...), new)
    # A prototype for each sparse matrix; the dense form has none.
    prototype(name, M) = sparse ? (; name => sparse_prototype("OptimizationFunction", M)) : (;)
    # The generated product `make(v)`, a function (x, v, p), for a vector `v` of `m` elements.
    function product(name, m, make)
        v = typeof(x).sym("v", m)
        (; Symbol(name) => product_function(name, [x, v, arguments[2:end]...], make(v), 3, true, SciMLBase.FullSpecialize; codegen...))
    end
    H = hess ? first(CasADiCodegen.hessian(cost, x)) : nothing
    given = (; grad = call("grad", CasADiCodegen.gradient(cost, x), Val((casadi.size1(x),))), hess = hess ? call("hess", H, result(H)) : nothing,
             (hess ? prototype(:hess_prototype, H) : (;))...,
             (hv ? product("hv", casadi.size1(x), v -> casadi.jtimes(CasADiCodegen.gradient(cost, x), x, v)) : (;))...)
    value = nothing
    if constraints !== nothing
        @requires casadi.n_in(constraints) == n && casadi.n_out(constraints) == 1 && casadi.size2(casadi.sparsity_out(constraints, 0)) == 1 &&
                  all(shape(casadi.sparsity_in(constraints, i)) == shape(casadi.sparsity_in(objective, i)) for i in 0:n-1) "OptimizationFunction: the constraints must be a column vector and have the arguments of the objective"
        G.check_differentiable("OptimizationFunction", constraints, 0)
        value = CasADiCodegen.densify(constraints(arguments...))
        J = CasADiCodegen.jacobian(value, x)
        given = (; given..., cons = call("cons", value, Val((casadi.size1(value),))), cons_j = call("cons_j", J, result(J)), prototype(:cons_jac_prototype, J)...,
                 (cons_jvp ? product("cons_jvp", casadi.size1(x), v -> casadi.jtimes(value, x, v)) : (;))...,
                 (cons_vjp ? product("cons_vjp", casadi.size1(value), v -> casadi.jtimes(value, x, v, true)) : (;))...)
        if hess && !lag_h
            # The dense form has m·n² entries: with `sparse` only the stored values are written.
            each = [first(CasADiCodegen.hessian(value[j], x)) for j in 1:size(value, 1)]
            cons_h = inplace_form("cons_h", arguments, sparse ? each : map(CasADiCodegen.densify, each); codegen...)
            given = (; given..., cons_h = Allocating{2}(Hessians{n,typeof(cons_h)}(cons_h), sparse ? map(result, each) : Each{length(each)}(result(H))),
                     (sparse ? (; cons_hess_prototype = [sparse_prototype("OptimizationFunction", Hj) for Hj in each]) : (;))...)
        end
    end
    if lag_h
        T = typeof(x)
        σ, μ = T.sym("sigma"), T.sym("mu", value === nothing ? 0 : size(value, 1))
        upper = casadi.triu(first(CasADiCodegen.hessian(value === nothing ? σ * cost : σ * cost + casadi.dot(μ, value), x)))
        lagrange = G.build_function(CasADiCodegen.Function("sciml_lag_h", [arguments..., σ, μ], [upper]);
                                    expression = Val{false}, nonzeros = true, codegen...)
        given = (; given..., lag_h = LagrangeHessian{n,typeof(lagrange)}(lagrange), prototype(:lag_hess_prototype, upper)...)
    end
    scalar = Scalar{n,Any}(inplace_form("cost", arguments, cost; codegen...))
    SciMLBase.OptimizationFunction{true}(Scalar{n,typeof(scalar.g!)}(scalar.g!), SciMLBase.NoAD(); given..., options...)
end

# The problems of the solver objects of CasADi as SciML problems, which the
# user solves with a solver of the SciML ecosystem.

function check_count(label, what, values, n)
    @requires length(values) == n "$label: $what must have $(G.numbers(n)); got $(length(values))"
end

"""
    SciMLBase.ODEProblem(I::CasADiCodegen.Function, x0, p = Float64[]; z0 = Float64[], u = Float64[],
                         specialize = SciMLBase.FullSpecialize, options...)

Make the SciML problem of the CasADi integrator `I` (`cvodes`, `idas`, `rk` or
`collocation`), with generated code for its right side and its Jacobians.

- The state has the differential states from `x0`, then the algebraic states from `z0`,
  then the quadratures, which start at zero. `z0` must satisfy the algebraic equations at
  the initial time: the default initialization of the SciML solvers checks it and stops.
- The parameters are `p` and then the controls of the current interval. `u` has one block
  of controls per output time of `I`, as for CasADi's integrators: block `k` holds
  from output time `k - 1`, or from the initial time, to output time `k`. With more than
  one block the problem has a callback that changes the controls at each output time, and
  the algebraic states with them.
- The time span is from the initial time of `I` to its last output time. The output times
  are the option `saveat`, so the solution has one state per output time of `I`.
- The tolerances of `cvodes` and of `idas` are the options `abstol` and `reltol`.
- With algebraic states the problem has a mass matrix, so it needs a solver for such
  problems, for example `Rodas5P()` of OrdinaryDiffEqRosenbrock.jl.
- `specialize` is the specialization of the function of the problem. With
  `SciMLBase.AutoSpecialize`, the problems of several integrators with the same kind of
  mass matrix and callback share one compiled solver.

The other `options` go to the problem, and replace these ones.

An event function gives a callback: when one of its values changes its sign from positive
to negative, the state becomes that of the option `transition` of `I`. The vectors must
have the sizes of `I`. A `callback` among the options runs after the one that changes the
controls and after that of the events. The callback writes the controls into the
parameters of the integrator. With more than one block of controls the option `alias` is
`ODEAliasSpecifier(alias_p = false)`, so that each integrator of OrdinaryDiffEq.jl has its
own copy. A solver that does not have this option, such as those of Sundials.jl, writes into
the parameters of the problem; do not solve one problem with it from two tasks at the same
time. See [Run CasADi solver objects with SciML solvers](@ref).

# Examples
```julia
x0 = [1.0, 0.0, 0.0, 1.0]
p = [1.0]
problem = SciMLBase.ODEProblem(I, x0, p)      # I is a `cvodes` integrator
solution = SciMLBase.solve(problem, Vern9(); abstol = 1e-13, reltol = 1e-13)
```
"""
function SciMLBase.ODEProblem(I::CasADiCodegen.Function, x0::AbstractVector{<:Real}, p::AbstractVector{<:Real} = Float64[];
                              z0::AbstractVector{<:Real} = Float64[], u::AbstractVector{<:Real} = Float64[],
                              specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize, options...)
    model = G.integrator_model(I)
    label = "integrator \"$(model.name)\""
    intervals = length(model.times)
    check_count(label, "the initial state", x0, model.nx)
    check_count(label, "the algebraic states", z0, model.nz)
    check_count(label, "the parameters", p, model.np)
    check_count(label, "the controls", u, model.nu * intervals)
    mass = model.nz == 0 ? (;) : (; mass_matrix = LinearAlgebra.Diagonal([ones(model.nx); zeros(model.nz); ones(model.nq)]))
    f = SciMLBase.ODEFunction(G.right_side(model); specialize, mass...)
    controls = reshape(float(collect(u)), model.nu, intervals)
    first_controls = controls[:, control_interval(model.times, model.t0, 1)]
    callback = get(options, :callback, nothing)
    rhs = model.nz == 0 && model.events == 0 ? G.RightSide(nothing) : G.emitted_right_side(model)
    if model.events > 0
        transition = casadi.has_function(I, "transition") ? casadi.get_function(I, "transition") : nothing
        events = G.event_functions(model, transition)
        emitted(g) = G.Emitted(G.build_function(g; expression = Val{false}, nonzeros = true), g, :nonzeros)
        found = event_callback(model.name, rhs, emitted(events.zero), emitted(events.jump), Risers(model.events), model.events, Ref(0), typemax(Int))
        callback = callback === nothing ? found : SciMLBase.CallbackSet(found, callback)
    end
    # Each integrator changes its own parameters, so a solve that stops inside an interval leaves those of the problem as they are.
    own = (;)
    if model.nu > 0 && intervals > 1
        callback = control_changes(controls, first_controls, model.times, model.np, rhs, callback)
        own = (; alias = SciMLBase.ODEAliasSpecifier(alias_p = false))
    end
    changes = callback === nothing ? (;) : (; callback)
    SciMLBase.ODEProblem(f, float([x0; z0; zeros(model.nq)]), (model.t0, model.times[end]), float([p; first_controls]);
                         saveat = model.times, own..., model.tolerances..., options..., changes...)
end

"""
    SciMLBase.ODEProblem(dae::casadi.DaeBuilder, tspan = nothing; jac = true, paramjac = true,
                         sparse = false, specialize = SciMLBase.FullSpecialize, chunk_size = nothing,
                         split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the CasADi model `dae`, with generated code for its right side
and its Jacobians, and with the start values of its variables.

- The state has the differential states `x`, then the algebraic states `z` of `dae`. The
  initial state is their start values. The algebraic start values must satisfy the
  algebraic equations, as for `ODEProblem(I; z0)` of an integrator.
- The parameters are `p`, then the inputs `u`, from their start values. The inputs are
  constant over the solve.
- The time span is `tspan`, or the start and stop times of `dae` when `tspan` is
  `nothing`.
- With algebraic states the problem has a mass matrix, so it needs a solver for such
  problems, for example `Rodas5P()` of OrdinaryDiffEqRosenbrock.jl.
- When each variable is a scalar, the problem has the names of the variables, so that
  `solution[:x]` gives the values of the variable `x`.

The dependent variables `w` and the constants `c` of `dae` are substituted into the
equations; CasADi takes the value of a constant from `set(dae, name, value)`, not from its
start value. A model with quadratures `q` or with `when` equations is not supported. The
keywords from `jac` to `cache` go to
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)); the other `options`
go to the problem.

# Examples
```julia
dae = casadi.DaeBuilder("decay")
x = casadi.add(dae, "x", "local", "continuous")
k = casadi.add(dae, "k", "parameter", "tunable")
casadi.eq(dae, casadi.der(dae, x), -k * x)
casadi.set_start(dae, "x", 1.0)
casadi.set_start(dae, "k", 0.5)
tspan = (0.0, 2.0)
problem = SciMLBase.ODEProblem(dae, tspan)
solution = SciMLBase.solve(problem, Vern9())
solution[:x]
```
"""
function SciMLBase.ODEProblem(dae::casadi.DaeBuilder, tspan::Union{Nothing,Tuple{Real,Real}} = nothing;
                              jac::Bool = true, paramjac::Bool = true, sparse::Bool = false,
                              specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                              chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    name = casadi.name(dae)
    label = "DaeBuilder \"$name\""
    @requires isempty(casadi.q(dae)) "$label: a model with quadratures is not supported"
    @requires casadi.nzero(dae) == 0 "$label: a model with when equations is not supported"
    span = tspan === nothing ? (casadi.start_time(dae), casadi.stop_time(dae)) : tspan
    @requires all(isfinite, span) "$label: give the time span, or set the start and stop times of the DaeBuilder"
    g = casadi.create(dae, G.derived_name(name, "_dae"), ["x", "z", "p", "u", "t"], ["ode", "alg"])
    nx, nz, np, nu = (casadi.nnz_in(g, i) for i in 0:3)
    state, parameters, t = CasADiCodegen.MX.sym("u", nx + nz), CasADiCodegen.MX.sym("p", np + nu), CasADiCodegen.MX.sym("t")
    # A model that does not use the time has a time of no element.
    time = casadi.nnz_in(g, 4) == 0 ? CasADiCodegen.MX(casadi.sparsity_in(g, 4)) : t
    ode, alg = g(G.part(state, 0, nx), G.part(state, nx, nz), G.part(parameters, 0, np), G.part(parameters, np, nu), time)
    rhs = CasADiCodegen.Function(name, [state, parameters, t], [vcat(ode, alg)])
    differential, algebraic, constant, inputs = casadi.x(dae), casadi.z(dae), casadi.p(dae), casadi.u(dae)
    u0, p0 = casadi.start(dae, [differential; algebraic]), casadi.start(dae, [constant; inputs])
    @ensures length(u0) == nx + nz && length(p0) == np + nu "$label: the start values do not have the sizes of the model"
    # CasADi replaces a constant by its value, which is NaN until `set(dae, name, value)` gives it.
    @requires all(isfinite, casadi.nonzeros(rhs(casadi.DM(u0), casadi.DM(p0), casadi.DM(float(span[1]))))) "$label: the right side is not finite at the start values; give each constant its value with set(dae, name, value)"
    scalar = length(u0) == length(differential) + length(algebraic) && length(p0) == length(constant) + length(inputs)
    names = scalar ? (; sys = Names(SII.SymbolCache(Symbol.([differential; algebraic]), Symbol.([constant; inputs]), :t), Dict{Symbol,Any}(), Dict{Symbol,UnitRange{Int}}())) : (;)
    mass = nz == 0 ? (;) : (; mass_matrix = LinearAlgebra.Diagonal([ones(nx); zeros(nz)]))
    f = SciMLBase.ODEFunction(rhs; jac, paramjac, sparse, specialize, chunk_size, split_above, optlevel, expand, cache, mass..., names...)
    SciMLBase.ODEProblem(f, u0, float.(span), p0; options...)
end

"""
    SciMLBase.ODEProblem(sys::CasADiCodegen.Models.System, u0, tspan, p = Pair[]; jac = true,
                         paramjac = true, sparse = false, specialize = SciMLBase.FullSpecialize,
                         chunk_size = nothing, split_above = nothing, optlevel = nothing, expand = true,
                         cache = false, options...)

Make the SciML problem of the compiled model `sys`, with generated code for its right side
and its Jacobians.

- `u0` gives the initial values of the states, [`unknowns(sys)`](@ref
  CasADiCodegen.Models.unknowns): a vector in their order, or pairs from a state to its
  value, where the state is its symbol, such as `D(x)`, or its name as a `Symbol` or a
  `String`. Each differential state needs a value. An algebraic state without one starts
  from 0, which a solver must correct, for example with
  `initializealg = BrownFullBasicInit()` of OrdinaryDiffEqNonlinearSolve.jl.
- `p` gives the values of the parameters in the same ways, each one required.
- With algebraic states the problem has a mass matrix, so it needs a solver for such
  problems, for example `Rodas5P()` of OrdinaryDiffEqRosenbrock.jl.
- The problem has the names of the states, the parameters and the time, and the observed
  variables of `sys` by name, so that `solution[:y]` gives the values of `y`.

The keywords from `jac` to `cache` go to
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)); the other `options`
go to the problem.

# Examples
```julia
using CasADiCodegen, CasADiCodegen.Models
t = SX.sym("t")
x = SX.sym("x")
k = SX.sym("k")
D = Differential(t)
sys = System([D(D(x)) ~ -k * x], t; parameters = [k])
u0 = [x => 1.0, D(x) => 0.0]
tspan = (0.0, 1.0)
p = [k => 4.0]
problem = SciMLBase.ODEProblem(sys, u0, tspan, p)
```
"""
function SciMLBase.ODEProblem(sys::CasADiCodegen.Models.System, u0, tspan::Tuple{Real,Real}, p = Pair[];
                              jac::Bool = true, paramjac::Bool = true, sparse::Bool = false,
                              specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                              chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    M = CasADiCodegen.Models
    label = "System \"$(sys.name)\""
    states, parameters = M.unknowns(sys), M.parameters(sys)
    nx = length(sys.x)
    observed = M.observed(sys)
    x0 = values_of(label, "state", states, u0, [fill(NaN, nx); zeros(length(sys.z))], observed)
    missing_states = [casadi.name(states[i]) for i in 1:nx if isnan(x0[i])]
    @requires isempty(missing_states) "$label: give the initial value of each differential state; $(join(missing_states, ", ")) has none"
    p0 = values_of(label, "parameter", parameters, p, fill(NaN, length(parameters)), observed)
    missing_parameters = [casadi.name(parameters[i]) for i in eachindex(parameters) if isnan(p0[i])]
    @requires isempty(missing_parameters) "$label: give the value of each parameter; $(join(missing_parameters, ", ")) has none"
    column(v) = isempty(v) ? CasADiCodegen.SX(0, 1) : vcat(v...)
    results = append!([column([sys.ode; sys.alg])], last.(observed))
    rhs = CasADiCodegen.Function(sys.name, [column(states), column(parameters), sys.t], results,
                                 ["u", "p", "t"], ["du"; [casadi.name(first(o)) for o in observed]])
    mass = isempty(sys.z) ? (;) : (; mass_matrix = LinearAlgebra.Diagonal([ones(nx); zeros(length(sys.z))]))
    f = SciMLBase.ODEFunction(rhs; jac, paramjac, sparse, specialize, chunk_size, split_above, optlevel, expand, cache, mass...)
    SciMLBase.ODEProblem(f, x0, float.(tspan), p0; options...)
end

"""
    SciMLBase.ODEProblem(v::CasADiCodegen.Variational, x0, tspan, p = Float64[]; jac = false,
                         paramjac = false, sparse = false, specialize = SciMLBase.FullSpecialize,
                         chunk_size = nothing, split_above = nothing, optlevel = nothing, expand = true,
                         cache = false, options...)

Make the SciML problem of the variational equations `v`, from [`variational`](@ref CasADiCodegen.variational), with
generated code for their right side.

`x0` and `p` are the initial state and the parameters of the original equation; the initial
derivatives are the identity for the states and zero for the parameters.
[`variational_parts`](@ref CasADiCodegen.variational_parts) takes the parts from a state of the solution.

The Jacobians of the equations are left out by default, since only an implicit solver calls
them. For a stiff equation pass `jac = true`, and `sparse = true` with SparseArrays.jl
loaded: most entries of the Jacobian are structural zeros.

The keywords from `jac` to `cache` go to
[`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function)); the other `options`
go to the problem.

# Examples
```julia
using CasADiCodegen
using OrdinaryDiffEqVerner: Vern9
import SciMLBase
x, p = SX.sym("x"), SX.sym("p")
v = variational(CasadiFunction("f", [x, p], [p * x^2]); order = 2, parameters = true)
problem = SciMLBase.ODEProblem(v, [0.5], (0.0, 0.8), [1.2])
(; x, stm, stt) = variational_parts(v, solve(problem, Vern9()).u[end])
```
"""
function SciMLBase.ODEProblem(v::CasADiCodegen.Variational, x0::AbstractVector{<:Real}, tspan::Tuple{Real,Real},
                              p::AbstractVector{<:Real} = Float64[]; jac::Bool = false, paramjac::Bool = false, sparse::Bool = false,
                              specialize::Type{<:SciMLBase.AbstractSpecialization} = SciMLBase.FullSpecialize,
                              chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    count = casadi.n_in(v.f) == 1 ? 0 : casadi.numel_in(v.f, 1)
    @requires length(p) == count "$(casadi.name(v.f)): the equations have $count parameters; got $(length(p)) values"
    f = SciMLBase.ODEFunction(v.f; jac, paramjac, sparse, specialize, chunk_size, split_above, optlevel, expand, cache)
    SciMLBase.ODEProblem(f, CasADiCodegen.variational_state(v, x0), float.(tspan), p; options...)
end

"""
    values_of(label, kind, symbols, given, defaults, observed) -> Vector{Float64}

Return the values of the scalar `symbols` from `given`: a vector in their order, or pairs
from a symbol, a `Symbol` or a `String` to a value. A symbol without a value keeps its
value in `defaults`. `kind` and `observed` serve the messages of errors.
"""
function values_of(label, kind, symbols::Vector{CasADiCodegen.SX}, given, defaults::Vector{Float64}, observed)
    if given isa AbstractVector{<:Real}
        @requires length(given) == length(symbols) "$label: $(length(given)) values for $(length(symbols)) $(kind)s"
        return Vector{Float64}(given)
    end
    values = copy(defaults)
    names = [casadi.name(s) for s in symbols]
    seen = falses(length(symbols))
    for (key, value) in given
        place = key isa CasADiCodegen.SX ? findfirst(s -> casadi.is_equal(s, key), symbols) :
                key isa Union{Symbol,AbstractString} ? findfirst(==(String(key)), names) :
                throw(ArgumentError("$label: a $kind is a symbol, a Symbol or a String, not $(repr(key))"))
        if place === nothing
            name = key isa CasADiCodegen.SX ? casadi.name(key) : String(key)
            eliminated = any(o -> casadi.name(first(o)) == name, observed)
            @requires false "$label: $name is not a $kind of the model$(eliminated ? "; it is an observed variable, which the model computes" : "")"
        end
        @requires !seen[place] "$label: the $kind $(names[place]) has two values"
        seen[place] = true
        values[place] = value
    end
    values
end

"""
    control_interval(times, t, direction) -> Int

Return the interval of the controls that a solve enters at the time `t`: interval `k` ends
at `times[k]`, and the last one also covers the times after it. `direction` is negative for
a solve backward in time.
"""
control_interval(times, t, direction) =
    clamp(direction < 0 ? searchsortedfirst(times, t) : searchsortedlast(times, t) + 1, 1, length(times))

"""
    control_changes(controls, first_controls, times, np, rhs, callback) -> SciML callback

Return the callback of a problem whose controls are constant between the output times
`times`. Column `k` of `controls` holds until `times[k]`. The controls of the current
interval are the parameters after the first `np`. The callback writes them at the start of
a solve and at each output time. It makes the solver stop at each output time, so that no
step crosses a jump of the right side, whatever the time span and the `tstops` of the
solve. After each change the algebraic states satisfy the equations of `rhs` with the new
controls (see `CasADiCodegen.Codegen.consistent!`). At the end of a solve it writes the
controls of the problem again, or `first_controls` when the integrator uses the parameters of
the problem itself, because the next solve checks its initial state before any callback runs.
`callback` is a callback of the user or `nothing`; it runs after the change of the
controls.
"""
function control_changes(controls::Matrix{T}, first_controls::Vector{T}, times::Vector{Float64}, np::Int, rhs::G.RightSide, callback) where {T<:Real}
    slots = np+1:np+size(controls, 1)
    function change!(integrator)
        k = control_interval(times, integrator.t, integrator.tdir)
        integrator.p[slots] .= view(controls, :, k)
        G.consistent!(integrator.u, rhs, integrator.p, integrator.t)
        nothing
    end
    function start!(_, _, t, integrator)
        change!(integrator)
        first, last = minmax(t, integrator.sol.prob.tspan[2])
        foreach(stop -> first < stop < last && SciMLBase.add_tstop!(integrator, stop), unique(times))
    end
    function restore!(_, _, _, integrator)
        given = integrator.sol.prob.p
        integrator.p[slots] .= integrator.p === given ? first_controls : view(given, slots)
        nothing
    end
    change = SciMLBase.DiscreteCallback((_, t, _) -> t in times, change!; initialize = start!, finalize = restore!, save_positions = (false, false))
    callback === nothing ? change : SciMLBase.CallbackSet(change, callback)
end

"""
    SciMLBase.NonlinearProblem(R::CasADiCodegen.Function, z0, others...; options...)

Make the SciML problem of the CasADi rootfinder `R` (`newton`, `fast_newton` or
`kinsol`), with generated code for the residual and its Jacobian.

`z0` is the first guess of the unknown. `others` are the other arguments of `R`, in their
order, as vectors of their nonzeros; the parameters of the problem are those vectors,
joined. The vectors must have the sizes of `R`. The `options` go to the problem.

# Examples
```julia
z0 = [1.0]
p = [1.0, 0.3]
problem = SciMLBase.NonlinearProblem(R, z0, p)    # R(z0, p) is a `kinsol` rootfinder
solution = SciMLBase.solve(problem, SimpleNewtonRaphson())
```
"""
function SciMLBase.NonlinearProblem(R::CasADiCodegen.Function, z0::AbstractVector{<:Real}, others::AbstractVector{<:Real}...; options...)
    model = G.rootfinder_model(R)
    label = "rootfinder \"$(model.name)\""
    check_count(label, "the unknown", z0, model.n)
    sizes = G.other_sizes(model)
    @requires collect(map(length, others)) == sizes "$label: the other arguments must have the sizes ($(join(sizes, ", "))); got ($(join(map(length, others), ", ")))"
    f = SciMLBase.NonlinearFunction(G.residual_function(model))
    SciMLBase.NonlinearProblem(f, float(collect(z0)), float(reduce(vcat, others; init = Float64[])); options...)
end

"""
    SciMLBase.OptimizationProblem(S::CasADiCodegen.Function, x0, p = Float64[]; lbx, ubx, lbg, ubg,
                                  hess = true, sparse = false, lag_h = sparse && hess, chunk_size = nothing,
                                  split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the solver `S` that CasADi's `nlpsol` or `conic` made, with
generated code for the objective, the constraints and their derivatives. The keywords from
`hess` to `cache` mean what they mean for
[`OptimizationFunction`](@ref SciMLBase.OptimizationFunction(::CasADiCodegen.Function, ::Union{Nothing,CasADiCodegen.Function})).

For a `conic` solver, the parameters `p` are the nonzeros of `h`, then `g`, then the
nonzeros of `a`, and the constraints `g` of the bounds are the rows of `a`.

The bounds have CasADi's names and default values: no bound on the unknowns, and none on
the constraints. The option `discrete` of `S` gives the integer unknowns, as the keyword
`int` of the problem; an `int` among the `options` replaces it. A SciML solver for real
unknowns, such as Ipopt, can ignore `int`. The other `options` go to the problem. The unknowns must be a
column vector, and the vectors must have the sizes of `S`.

# Examples
```julia
x0 = [0.0, 0.0]
problem = SciMLBase.OptimizationProblem(S, x0; lbg = [1.0], ubg = [1.0], sparse = true)
solution = SciMLBase.solve(problem, OptimizationIpopt.IpoptOptimizer())
```
"""
function SciMLBase.OptimizationProblem(S::CasADiCodegen.Function, x0::AbstractVector{<:Real}, p::AbstractVector{<:Real} = Float64[];
                                       lbx = nothing, ubx = nothing, lbg = nothing, ubg = nothing, hess::Bool = true,
                                       sparse::Bool = false, lag_h::Bool = sparse && hess, chunk_size = nothing,
                                       split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    model = G.optimization_model(S)
    label = "solver \"$(model.name)\""
    check_count(label, "the unknowns", x0, model.nx)
    check_count(label, "the parameters", p, model.np)
    for (what, bound, n) in (("the lower bounds of the unknowns", lbx, model.nx), ("the upper bounds of the unknowns", ubx, model.nx),
                             ("the lower bounds of the constraints", lbg, model.ng), ("the upper bounds of the constraints", ubg, model.ng))
        bound === nothing || check_count(label, what, bound, n)
    end
    constrained = model.ng > 0
    f = SciMLBase.OptimizationFunction(model.objective, constrained ? model.constraints : nothing;
                                       hess, sparse, lag_h, chunk_size, split_above, optlevel, expand, cache)
    limit(bound, value) = !constrained ? nothing : bound === nothing ? fill(value, model.ng) : float(collect(bound))
    # A SciML problem takes both bounds of the unknowns or none.
    bounded = lbx !== nothing || ubx !== nothing
    discrete = G.discrete_unknowns(S)
    @ensures isempty(discrete) || length(discrete) == model.nx "$label: the option discrete must have one element per unknown"
    side(bound, value) = !bounded ? nothing : bound === nothing ? fill(value, model.nx) : float(collect(bound))
    SciMLBase.OptimizationProblem(f, float(collect(x0)), float(collect(p)); lb = side(lbx, -Inf), ub = side(ubx, Inf),
                                  lcons = limit(lbg, -Inf), ucons = limit(ubg, Inf), int = any(discrete) ? discrete : nothing, options...)
end

"""
    integer_unknowns(opti) -> Vector{Bool}

Return, for each element of `casadi.x(opti)`, whether `casadi.set_domain` made its variable an
integer. Throws an `ArgumentError` for a domain that is neither `"real"` nor `"integer"`.
"""
function integer_unknowns(opti::casadi.Opti)
    x, advanced = casadi.x(opti), casadi.advanced(opti)
    variables = casadi.symvar(x)
    domains = [casadi.get_meta(advanced, variable).domain for variable in variables]
    @requires issubset(domains, (casadi.OPTI_DOMAIN_REAL, casadi.OPTI_DOMAIN_INTEGER)) "Opti: a variable has a domain with no form in a SciML problem"
    any(==(casadi.OPTI_DOMAIN_INTEGER), domains) || return fill(false, casadi.nx(opti))
    # The function gives each element the domain of its variable, for any order of the variables.
    flags = [fill(Float64(domain == casadi.OPTI_DOMAIN_INTEGER), size(variable)) for (variable, domain) in zip(variables, domains)]
    Vector{Bool}(vec(Matrix(CasADiCodegen.DM(CasADiCodegen.Function("opti_integer", variables, [x])(flags...)))))
end

"""
    SciMLBase.OptimizationProblem(opti::casadi.Opti; hess = true, sparse = false, lag_h = sparse && hess,
                                  chunk_size = nothing, split_above = nothing, optlevel = nothing, expand = true, cache = false, options...)

Make the SciML problem of the optimization problem that the CasADi `Opti` object holds,
with generated code for the objective, the constraints and their derivatives.

- The unknowns are the variables of `opti`, in the order of their declaration, as
  `casadi.x(opti)` joins them. Their initial values come from `set_initial`, or are zero.
- The parameters are the parameters of `opti` (`casadi.p(opti)`), with the values from
  `set_value`. Each parameter must have a value.
- The constraints are those of `subject_to`, with the bounds that `opti` gives them.
  `opti` keeps a bound on a variable as a constraint, so the problem has no `lb` and
  `ub`. A bound that depends on a parameter has the value of this call; a later change
  of the parameters in the problem does not change it.
- The unknowns with the domain `"integer"` of `casadi.set_domain` are the integer unknowns, as
  the keyword `int` of the problem. An `int` among the `options` replaces them. A SciML
  solver for real unknowns, such as Ipopt, can ignore `int`.

The keywords from `hess` to `cache` mean what they mean for
[`OptimizationFunction`](@ref SciMLBase.OptimizationFunction(::CasADiCodegen.Function, ::Union{Nothing,CasADiCodegen.Function})).
The other `options` go to the problem.
`casadi.value(opti, expression, [casadi.x(opti) == DM(solution.u)])` evaluates an
expression of `opti` at the solution.

# Examples
```julia
opti = Opti()
x = variable(opti, 2)
a = parameter(opti)
minimize(opti, (x[1] - a)^2 + x[2]^2)
subject_to(opti, x[1] + x[2] >= 1)
casadi.set_value(opti, a, 0.25)
problem = SciMLBase.OptimizationProblem(opti; sparse = true)
solution = SciMLBase.solve(problem, OptimizationIpopt.IpoptOptimizer())
```
"""
function SciMLBase.OptimizationProblem(opti::casadi.Opti; hess::Bool = true, sparse::Bool = false, lag_h::Bool = sparse && hess,
                                       chunk_size = nothing, split_above = nothing, optlevel = nothing, expand::Bool = true, cache = false, options...)
    x, p = casadi.x(opti), casadi.p(opti)
    given = casadi.value_parameters(opti)
    numbers(expression, values) = Vector{Float64}(casadi.nonzeros(CasADiCodegen.DM(casadi.value(opti, expression, values))))
    # CasADi refuses the value of a parameter that has none.
    p0 = casadi.np(opti) == 0 ? Float64[] : try
        numbers(p, given)
    catch err
        err isa casadi.SwigError || rethrow()
        Float64[NaN]
    end
    @requires all(isfinite, p0) "Opti: give each parameter its value with set_value"
    x0 = numbers(x, casadi.initial(opti))
    arguments = casadi.np(opti) == 0 ? [x] : [x, p]
    objective = CasADiCodegen.Function("opti_objective", arguments, [casadi.f(opti)])
    constrained = casadi.ng(opti) > 0
    constraints = constrained ? CasADiCodegen.Function("opti_constraints", arguments, [casadi.g(opti)]) : nothing
    f = SciMLBase.OptimizationFunction(objective, constraints; hess, sparse, lag_h, chunk_size, split_above, optlevel, expand, cache)
    lcons, ucons = constrained ? (numbers(casadi.lbg(opti), given), numbers(casadi.ubg(opti), given)) : (nothing, nothing)
    @ensures length(x0) == casadi.nx(opti) && (lcons === nothing || length(lcons) == length(ucons) == casadi.ng(opti)) "Opti: the values do not have the sizes of the problem"
    integer = integer_unknowns(opti)
    @ensures length(integer) == length(x0) "Opti: the domains do not have the size of the unknowns"
    SciMLBase.OptimizationProblem(f, x0, p0; lcons, ucons, int = any(integer) ? integer : nothing, options...)
end

"""
    CasADiCodegen.traced_function(name, problem; symbolic = SX, states = nothing, parameters = nothing) -> CasADiCodegen.Function

Trace the function of the SciML `problem`, an `ODEProblem` or a `NonlinearProblem`, into a
CasADi function, with the shapes of its initial state and of its parameters (see
[`traced_function`](@ref CasADiCodegen.traced_function(::AbstractString, ::Any, ::AbstractArray{<:Real}))).
The function of an `ODEProblem` takes the time; that of a `NonlinearProblem` does not.
The in-place or out-of-place form is that of the problem. Parameters of the type
`SciMLBase.NullParameters` count as none.

The names of the states and of the parameters are `states` and `parameters` when given,
else those of the symbolic system of the problem, such as a `SciMLBase.SymbolCache` with
one name per element, else the keys of a named tuple of parameters, else `u_0`, `u_1`, ...
and `p_0`, `p_1`, ...

# Examples
```julia
tspan = (0.0, 11.5)
original = SciMLBase.ODEProblem(brusselator!, u0, tspan, p)
rhs = CasADiCodegen.traced_function("brusselator", original)
f = SciMLBase.ODEFunction(rhs; sparse = true)
problem = SciMLBase.ODEProblem(f, vec(u0), tspan, p)
```
"""
function CasADiCodegen.traced_function(name::AbstractString, problem::Union{SciMLBase.ODEProblem,SciMLBase.NonlinearProblem};
                                       symbolic::Type = CasADiCodegen.SX, states = nothing, parameters = nothing)
    p = problem.p isa SciMLBase.NullParameters ? nothing : problem.p
    n = p === nothing ? 0 : length(p)
    sys = problem.f.sys
    states = something(states, Some(system_names(sys, SII.variable_symbols, SII.variable_index, length(problem.u0))))
    parameters = something(parameters, Some(system_names(sys, SII.parameter_symbols, SII.parameter_index, n)))
    CasADiCodegen.traced_function(name, SciMLBase.unwrapped_f(problem.f.f), problem.u0, p;
                                  inplace = SciMLBase.isinplace(problem), time = problem isa SciMLBase.ODEProblem,
                                  symbolic, states, parameters)
end

"""
    system_names(sys, kind, index, n) -> Vector{Symbol} or nothing

Return the names `kind(sys)` of the symbolic system `sys` in the order of their places
`index(sys, name)`, when they are `n` symbols at the places `1:n`; else `nothing`.
"""
function system_names(sys, kind, index, n::Int)
    (sys === nothing || n == 0) && return nothing
    names = try
        kind(sys)
    catch err
        err isa MethodError || rethrow()
        return nothing
    end
    names isa AbstractVector && length(names) == n && all(x -> x isa Symbol, names) || return nothing
    # A SymbolCache keeps its names in a Dict, so that their order is not that of the places.
    places = [index(sys, name) for name in names]
    places isa Vector{Int} && sort(places) == 1:n || return nothing
    ordered = Vector{Symbol}(undef, n)
    ordered[places] = names
    ordered
end

"""
    CasADiCodegen.traced_problem(name, problem; symbolic = SX, states = nothing, parameters = nothing, options...)

Return the SciML problem of the same kind as `problem`, an `ODEProblem` or a
`NonlinearProblem`, whose function is generated code for the function of `problem`,
traced into the CasADi function `name` by
[`traced_function`](@ref CasADiCodegen.traced_function(::AbstractString, ::Union{SciMLBase.ODEProblem,SciMLBase.NonlinearProblem})),
together with its analytic Jacobian.

The new problem keeps the initial state, with its shape, the time span, the mass matrix
and the keywords of `problem`, such as `saveat` or `callback`. Its parameters are the
values of those of `problem` as a vector, in their order (`vec(p)` for an array), or
none for `SciMLBase.NullParameters`; a kept callback that reads a field of a tuple of
parameters must read the vector by place or by name instead. The states and the parameters
have names, as described for `traced_function`, so that `solution[:x]` and
`remake(problem; p = [:k => 2.0])` work. A static vector state gives out-of-place
functions that return static arrays.

The `options` go to [`ODEFunction`](@ref SciMLBase.ODEFunction(::CasADiCodegen.Function))
or to [`NonlinearFunction`](@ref SciMLBase.NonlinearFunction(::CasADiCodegen.Function)),
such as `sparse = true` for a sparse Jacobian (with SparseArrays.jl loaded) or
`jac = false`. The other fields of the function of `problem`, such as a `jac` or an
`analytic` solution, are not kept.

# Examples
```julia
using CasADiCodegen
import SciMLBase

decay!(du, u, p, t) = (du .= -p.k .* u)
u0 = [1.0, 2.0]
tspan = (0.0, 1.0)
p = (k = 0.5,)
original = SciMLBase.ODEProblem(decay!, u0, tspan, p; saveat = 0.1)
problem = CasADiCodegen.traced_problem("decay", original)
problem.p, problem.f.jac(problem.u0, problem.p, 0.0)
```
"""
function CasADiCodegen.traced_problem(name::AbstractString, problem::SciMLBase.ODEProblem;
                                      symbolic::Type = CasADiCodegen.SX, states = nothing, parameters = nothing, options...)
    f = CasADiCodegen.traced_function(name, problem; symbolic, states, parameters)
    mass = problem.f.mass_matrix
    kept = mass isa LinearAlgebra.UniformScaling ? (;) : (; mass_matrix = mass)
    g = SciMLBase.ODEFunction(f; inplace = !(problem.u0 isa StaticArrays.StaticArray), kept..., options...)
    SciMLBase.ODEProblem(g, problem.u0, problem.tspan, traced_parameters(problem.p); problem.kwargs...)
end

function CasADiCodegen.traced_problem(name::AbstractString, problem::SciMLBase.NonlinearProblem;
                                      symbolic::Type = CasADiCodegen.SX, states = nothing, parameters = nothing, options...)
    f = CasADiCodegen.traced_function(name, problem; symbolic, states, parameters)
    g = SciMLBase.NonlinearFunction(f; inplace = !(problem.u0 isa StaticArrays.StaticArray), options...)
    SciMLBase.NonlinearProblem(g, problem.u0, traced_parameters(problem.p); problem.kwargs...)
end

"The parameters of a traced problem: a vector of the values of `p`, or no parameters."
traced_parameters(p::SciMLBase.NullParameters) = p
traced_parameters(p::Real) = [p]
traced_parameters(p::AbstractArray{<:Real}) = vec(p)
traced_parameters(p::Union{Tuple,NamedTuple}) = collect(promote(values(p)...))

# A solver of CasADi for optimization problems in the graph of a function,
# replaced in generated code by a solver of the SciML ecosystem.

"""
How near a bound a value must be for the bound to count as active, relative to the bound when that is more than 1. The
later distances count only when the first one does not explain the gradient (see `multipliers_at`).
"""
const ACTIVE_TOLERANCES = (1e-6, 1e-5, 1e-4, 1e-3)
"The largest residual of the equation of the multipliers at a solution, relative to the gradient or the size of the objective (see `multipliers_at`)."
const STATIONARITY_TOLERANCE = 1e-6
"The least size of the multiplier of an active bound, relative to the gradient or the size of the objective (see `multipliers_at`)."
const MULTIPLIER_TOLERANCE = 1e-8
"The residual of the equation of the multipliers, relative to the size of the objective, above which a solver warns."
const UNRELIABLE_RESIDUAL = 1e-2

"""
    OptimizationSolver

The Julia function `(x0, p, lbx, ubx, lbg, ubg) -> (x, lam_x, lam_g)` that solves the
optimization problem of `functions` (see `CasADiCodegen.Codegen.optimization_functions`) with the
SciML algorithm `alg`, for `sizes[1]` unknowns, `sizes[2]` parameters and `sizes[3]`
constraints. The multipliers have the signs of CasADi (see `multipliers`). A problem with
no constraint gives an empty `lam_g`.
"""
struct OptimizationSolver{F,A,O}
    name::String
    functions::F
    alg::A
    options::O
    sizes::NTuple{3,Int}
end

G.optimizer(name::AbstractString, alg, functions, sizes, options) = OptimizationSolver(String(name), functions, alg, options, sizes)

"The functions of the solver `s` as a SciML function with the arguments (x, p)."
function problem_function(s::OptimizationSolver)
    wrap(W, g) = W{2,typeof(g)}(g)
    F = s.functions
    # A solver of the first order gets no Hessians (see `needs_hessians`).
    hessians = F.hess !== nothing
    given = s.sizes[3] == 0 ? (;) : (; cons = wrap(Call, F.cons), cons_j = wrap(Call, F.cons_j),
                                      (hessians ? (; cons_h = wrap(Hessians, F.cons_h)) : (;))...)
    SciMLBase.OptimizationFunction{true}(wrap(Scalar, F.cost), SciMLBase.NoAD(); grad = wrap(Call, F.grad),
                                         hess = hessians ? wrap(Call, F.hess) : nothing, given...)
end

G.needs_hessians(alg) = SciMLBase.requireshessian(alg) || SciMLBase.requiresconshess(alg) || SciMLBase.requireslagh(alg)

"""
    active_side(value, lower, upper, tolerance) -> -1, 0, 1 or nothing

Return the bound at which `value` is, to the relative `tolerance`: -1 for the lower one, 1 for the upper one, 0 when the
two bounds are one number, and `nothing` when the value is at none.
"""
function active_side(value, lower, upper, tolerance)
    near(bound) = isfinite(bound) && abs(value - bound) <= tolerance * max(1.0, abs(bound))
    lower == upper && return 0
    near(lower) && near(upper) && return value - lower <= upper - value ? -1 : 1
    near(lower) ? -1 : near(upper) ? 1 : nothing
end

"The bound at which each of the `values` is (see `active_side`)."
active_sides(values, lower, upper, tolerance) = Union{Nothing,Int}[active_side(v, l, u, tolerance) for (v, l, u) in zip(values, lower, upper)]

"""
    multipliers(gradient, J, x, lbx, ubx, g, lbg, ubg, tolerance = ACTIVE_TOLERANCES[1], scale = 1.0) -> (lam_x, lam_g)

Return the multipliers of the bounds of the unknowns and of the constraints at the solution
`x` of an optimization problem. The objective has the `gradient`, and the constraints have
the values `g` and the Jacobian `J`. The multipliers have the signs of CasADi:
`gradient + J' lam_g + lam_x = 0`, and a multiplier is positive at an upper bound and
negative at a lower bound. `tolerance` is that of `active_side`. A term is zero to rounding
when it is at most `MULTIPLIER_TOLERANCE` times the larger of `scale` and the gradient.

The multiplier of a bound that is not active is exactly zero, because CasADi reads the
active bounds from the signs of the multipliers when it differentiates the solution. The
others are the solution of the equation above by least squares, among the values with the
right signs (see `signed_least_squares`). A multiplier whose term in that equation is zero to
rounding is zero, but the multiplier of two equal bounds is then `floatmin()`, so that CasADi
keeps the equality in the derivatives.
When the gradients of the active bounds depend on each other, the multipliers are not
unique, and the result is one solution, with zeros for the bounds that it does not need, equal bounds
included.
"""
function multipliers(gradient, J, x, lbx, ubx, g, lbg, ubg, tolerance = ACTIVE_TOLERANCES[1], scale = 1.0)
    nx, ng = length(x), length(g)
    sides = [active_sides(x, lbx, ubx, tolerance); active_sides(g, lbg, ubg, tolerance)]
    active = findall(!isnothing, sides)
    least = MULTIPLIER_TOLERANCE * max(scale, LinearAlgebra.norm(gradient, Inf))
    columns = [Matrix(1.0LinearAlgebra.I, nx, nx) J'][:, active]
    lam = zeros(nx + ng)
    lam[active] = signed_least_squares(columns, -gradient, Int[sides[k] for k in active], least)
    basis = Vector{Float64}[]
    independent!(k) = extend_basis!(basis, k <= nx ? Float64.(1:nx .== k) : J[k-nx, :])
    foreach(independent!, (k for k in active if !iszero(lam[k])))
    for k in active
        sides[k] == 0 && iszero(lam[k]) && independent!(k) && (lam[k] = floatmin())
    end
    @ensures all(k -> iszero(lam[k]) || sides[k] == 0 || sign(lam[k]) == sides[k], active) "a multiplier must have the sign of its bound"
    lam[1:nx], lam[nx+1:end]
end

"""
    extend_basis!(basis, v) -> Bool

Add to the orthonormal vectors `basis` the direction of `v` that is orthogonal to them, and
return `true`, or return `false` when `v` depends on them to a relative `1e-8`.
"""
function extend_basis!(basis::Vector{Vector{Float64}}, v::Vector{Float64})
    size = LinearAlgebra.norm(v)
    # The second pass removes the rounding of the first one.
    rest = foldl((r, q) -> r - LinearAlgebra.dot(q, r) * q, [basis; basis]; init = v)
    left = LinearAlgebra.norm(rest)
    left > 1e-8 * size || return false
    push!(basis, rest / left)
    true
end

"""
    signed_least_squares(A, b, signs, least) -> x

Return the `x` that minimizes the norm of `A * x - b`, where `x[k]` is zero or has the sign
`signs[k]`, and any value when `signs[k]` is 0. An `x[k]` with a sign is zero when the norm
of its term `A[:, k] * x[k]` is at most `least`.

The method is that of Lawson and Hanson (Solving Least Squares Problems, 1974, chapter 23).
The columns with a sign that it uses are linearly independent. Throws an error when the
method does not end in `10 * (length(x) + 1)` steps.
"""
function signed_least_squares(A::Matrix{Float64}, b::Vector{Float64}, signs::Vector{Int}, least::Float64)
    n = length(signs)
    # With columns of the norm 1, the size of an unknown is the norm of its term, whatever the units of the column.
    scales = Float64[(s = LinearAlgebra.norm(column); iszero(s) ? 1.0 : s) for column in eachcol(A)]
    signed_unit_least_squares(A ./ scales', b, signs, least) ./ scales
end

"The method of `signed_least_squares` for a matrix `A` whose columns have the norm 1 or are zero."
function signed_unit_least_squares(A::Matrix{Float64}, b::Vector{Float64}, signs::Vector{Int}, least::Float64)
    n = length(signs)
    solved(set) = isempty(set) ? Float64[] : LinearAlgebra.qr(A[:, set], LinearAlgebra.ColumnNorm()) \ b
    x, used, refused = zeros(n), signs .== 0, falses(n)
    x[used] = solved(findall(used))
    # The change of `x[k]` alone that minimizes the norm, in the direction of its sign.
    gain(k, rest) = used[k] || refused[k] ? 0.0 : signs[k] * LinearAlgebra.dot(view(A, :, k), rest)
    for _ in 1:10(n + 1)
        # Loop invariant: `x` is zero outside `used`, each value has its sign, and `x[used]` is the least-squares solution.
        rest = b - A * x
        gains = Float64[gain(k, rest) for k in 1:n]
        if all(<=(least), gains)
            small = [k for k in 1:n if signs[k] != 0 && 0 < abs(x[k]) <= least]
            isempty(small) && return x
            used[small] .= false
            fill!(x, 0.0)
            set = findall(used)
            x[set] = solved(set)
            foreach(k -> signs[k] * x[k] < 0 && (x[k] = 0.0), set)
            return x
        end
        entering = argmax(gains)
        used[entering] = true
        while true
            # Loop invariant: each value of `x` has its sign. Each pass removes a column, so the loop ends.
            set = findall(used)
            next = zeros(n)
            next[set] = solved(set)
            wrong = [k for k in set if signs[k] != 0 && signs[k] * next[k] <= 0]
            isempty(wrong) && (x = next; fill!(refused, false); break)
            # A gain that is only rounding: the column stays out until `x` changes.
            iszero(x[entering]) && entering in wrong && (used[entering] = false; refused[entering] = true; break)
            step, first_zero = findmin(k -> x[k] == next[k] ? 0.0 : x[k] / (x[k] - next[k]), wrong)
            x += step * (next - x)
            for k in set
                signs[k] != 0 && (k == wrong[first_zero] || signs[k] * x[k] <= 0) && (used[k] = false; x[k] = 0.0)
            end
        end
    end
    error("the multipliers of the solution: the least-squares method did not end")
end

"""
    multipliers_at(derivatives, x, lbx, ubx, lbg, ubg; size = 1.0, name = nothing) -> (lam_x, lam_g)

Return the `multipliers` at the solution `x`, where `derivatives(x)` gives the gradient of
the objective, the values of the constraints and their Jacobian.

A solver of the interior-point kind stops at a distance from an active bound that is
inversely proportional to the multiplier, so a bound with a small multiplier can be farther
away than the first of `ACTIVE_TOLERANCES`. The equation of the multipliers then has a
residual, and the function tries the bounds within each larger distance. It takes the
derivatives at the nearest point where those bounds are reached: a bound that is only
near the solution has a multiplier of the wrong sign there, and does not count. When no
distance reduces the residual to a tenth, the solver stopped before it reached a
solution, and the result is that of the first distance. The solver `name` then warns if the
residual is more than `UNRELIABLE_RESIDUAL` times the larger of `size` and the gradient.

`size` is the size of the gradient of the objective near the solution (see `objective_size`).
The tolerances are relative to it when it is less than 1. The ratio of the residual and the
size is an estimate of the distance to the solution, relative to the size of the unknowns.
"""
function multipliers_at(derivatives, x, lbx, ubx, lbg, ubg; size = 1.0, name = nothing)
    nx, scale = length(x), min(1.0, size)
    gradient, g, J = derivatives(x)
    residual(lam, gradient, J) = LinearAlgebra.norm(gradient + J' * lam[2] + lam[1], Inf) / max(scale, LinearAlgebra.norm(gradient, Inf))
    found = multipliers(gradient, J, x, lbx, ubx, g, lbg, ubg, ACTIVE_TOLERANCES[1], scale)
    limit = residual(found, gradient, J)
    limit <= STATIONARITY_TOLERANCE && return found
    for tolerance in ACTIVE_TOLERANCES[2:end]
        # Loop invariant: the smaller distances left a residual of more than a tenth of `limit`.
        sides = [active_sides(x, lbx, ubx, tolerance); active_sides(g, lbg, ubg, tolerance)]
        active = findall(!isnothing, sides)
        isempty(active) && continue
        values, lower, upper = [x; g], [lbx; lbg], [ubx; ubg]
        gaps = [(sides[k] == 1 ? upper[k] : lower[k]) - values[k] for k in active]
        moved = x + LinearAlgebra.pinv([Matrix(1.0LinearAlgebra.I, nx, nx); J][active, :]) * gaps
        nearby = try_derivatives(derivatives, moved)
        nearby !== nothing && all(part -> all(isfinite, part), nearby) || continue
        there, g_there, J_there = nearby
        candidate = multipliers(there, J_there, moved, lbx, ubx, g_there, lbg, ubg, ACTIVE_TOLERANCES[1], scale)
        residual(candidate, there, J_there) <= max(STATIONARITY_TOLERANCE, limit / 10) && return candidate
    end
    slope = LinearAlgebra.norm(gradient, Inf)
    left = limit * max(scale, slope) / max(size, slope)
    name === nothing || left <= UNRELIABLE_RESIDUAL ||
        @warn "solver \"$name\" stopped at a point that is not a solution: the multipliers leave $(round(left; sigdigits = 2)) of the gradient of the objective. The multipliers and the derivatives of the result are not reliable. Give the solver a tighter tolerance, or scale an objective whose values are small."
    found
end

"The `derivatives(x)`, or `nothing` when they throw: a solver inside a function can fail away from the solution."
function try_derivatives(derivatives, x)
    try
        derivatives(x)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

"""
    objective_size(derivatives, x, lbx, ubx) -> Float64

The size of the gradient of an objective near the point `x`: the norm at `x`, or the change of
the gradient over a distance of the size of the unknowns when that is larger. The change comes
from two points inside the bounds, at a hundredth of that distance. Where the gradient is not
finite or `derivatives` fails, as outside the domain of a logarithm, the point on the other
side of `x` serves, or one at a hundredth of each unknown. The size does not depend on the
first guess of a solver. It is 1 when it is zero or not finite.
"""
function objective_size(derivatives, x, lbx, ubx)
    gradient = first(derivatives(x))
    unknowns = max(1.0, LinearAlgebra.norm(x, Inf))
    size = LinearAlgebra.norm(gradient, Inf)
    for weight in (cos, sin)
        steps = [0.01 * weight(k) for k in eachindex(x)]
        for step in (unknowns * steps, -unknowns * steps, abs.(x) .* steps)
            there = [lbx[k] <= x[k] + step[k] <= ubx[k] ? x[k] + step[k] : clamp(x[k] - step[k], lbx[k], ubx[k]) for k in eachindex(x)]
            distance = LinearAlgebra.norm(there - x, Inf)
            distance > 0 || continue
            nearby = try_derivatives(derivatives, there)
            nearby !== nothing && all(isfinite, first(nearby)) || continue
            size = max(size, LinearAlgebra.norm(first(nearby) - gradient, Inf) / distance * unknowns)
            break
        end
    end
    isfinite(size) && size > 0 ? size : 1.0
end

function (s::OptimizationSolver)(x0, p, lbx, ubx, lbg, ubg)
    nx, np, ng = s.sizes
    for a in (x0, p, lbx, ubx, lbg, ubg)
        @requires eltype(a) <: Union{AbstractFloat,Integer} "solver \"$(s.name)\" takes floating-point numbers only; got $(eltype(a))"
    end
    # The rule of CasADi, which a NaN bound breaks too.
    for (what, lower, upper) in (("unknowns", lbx, ubx), ("constraints", lbg, ubg))
        @requires all(l <= u && l < Inf && u > -Inf for (l, u) in zip(lower, upper)) "solver \"$(s.name)\": the bounds of the $what must have lower <= upper, no lower bound Inf and no upper bound -Inf"
    end
    f = problem_function(s)
    parameters = Vector{Float64}(p)
    limits = ng == 0 ? (;) : (; lcons = Vector{Float64}(lbg), ucons = Vector{Float64}(ubg))
    problem = SciMLBase.OptimizationProblem(f, Vector{Float64}(x0), parameters; lb = Vector{Float64}(lbx), ub = Vector{Float64}(ubx), limits...)
    solution = SciMLBase.solve(problem, s.alg; s.options...)
    code = solution.retcode
    SciMLBase.successful_retcode(code) || error("solver \"$(s.name)\": the solver stopped with the return code $code")
    x = Vector{Float64}(solution.u)
    function derivatives(x)
        gradient, g, J = zeros(nx), zeros(ng), zeros(ng, nx)
        f.grad(gradient, x, parameters)
        ng == 0 || (f.cons(g, x, parameters); f.cons_j(J, x, parameters))
        gradient, g, J
    end
    lam_x, lam_g = multipliers_at(derivatives, x, lbx, ubx, lbg, ubg; size = objective_size(derivatives, x, lbx, ubx), name = s.name)
    x, lam_x, lam_g
end

G.writable(::OptimizationSolver) = true
G.object_source(writer::G.SourceWriter, s::OptimizationSolver) = :($(extension(writer)).OptimizationSolver(
    $(parts(writer, s.name, s.functions, s.alg, s.options, s.sizes)...)))

end # module
