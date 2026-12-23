# Integrate the state-transition matrix and tensor

The derivatives of a solution by its initial state and by the parameters satisfy
differential equations of their own, the variational equations. [`variational`](@ref) makes
them from the CasADi function of the original equation, and any ODE solver integrates them
together with the state.

## Integrate the derivatives with the state

The example is a spacecraft in the circular restricted three-body problem of the Earth and
the Moon, with the mass ratio `μ` as a parameter:

```@example variational
using CasADiCodegen, LinearAlgebra
using OrdinaryDiffEqVerner: Vern9
import SciMLBase

s, μ = SX.sym("s", 6), SX.sym("μ")
r1 = sqrt((s[1] + μ)^2 + s[2]^2 + s[3]^2)
r2 = sqrt((s[1] - 1 + μ)^2 + s[2]^2 + s[3]^2)
g = gradient((s[1]^2 + s[2]^2) / 2 + (1 - μ) / r1 + μ / r2, s)
f = CasadiFunction("cr3bp", [s, μ], [vcat(s[4], s[5], s[6], g[1] + 2s[5], g[2] - 2s[4], g[3])])

v = variational(f; order = 2, parameters = true)
```

Make an `ODEProblem` from `v` and the initial state and parameters of the original equation,
and take the parts of a state of the solution with [`variational_parts`](@ref):

```@example variational
s0, p, tspan = [1.0221, 0.0, -0.1821, 0.0, -0.1033, 0.0], [0.01215], (0.0, 1.0)
sol = solve(SciMLBase.ODEProblem(v, s0, tspan, p), Vern9(); abstol = 1e-13, reltol = 1e-13)
(; x, stm, stt) = variational_parts(v, sol.u[end])
size(stm), size(stt)
```

The derivatives are taken by the directions: the six initial states, then `μ`. The
state-transition matrix `stm` holds the derivative of the state `x[i]` by direction `j` in
`stm[i, j]`, and the state-transition tensor `stt` its second derivative by the directions
`j` and `k` in `stt[i, j, k]`. The ranges `v.states` and `v.parameters` select the
directions. The square part `stm[:, v.states]` has the determinant 1 here, since the flow of
this problem preserves volume:

```@example variational
det(stm[:, v.states]) ≈ 1
```

The derivatives of the final state by `μ` are

```@example variational
stm[:, v.parameters]
```

For the derivatives at several times, pass each state of the solution:

```@example variational
parts = variational_parts.(v, sol([0.25, 0.5, 1.0]).u)
[r.stm[1, 1] for r in parts]
```

## Predict the end of a changed trajectory

A change `δ` of the initial state and of `μ` moves the final state by `stm * δ` to first
order; `stt` adds the second-order term:

```@example variational
first_order(δ) = x + stm * δ
second_order(δ) = first_order(δ) + [dot(δ, stt[i, :, :], δ) / 2 for i in 1:6]

δ = 1e-3 * normalize([1.0, -0.5, 0.8, 0.3, 1.0, -0.2, 0.1])
changed = SciMLBase.ODEProblem(SciMLBase.ODEFunction(f), s0 + δ[v.states], tspan, p + δ[v.parameters])
exact = solve(changed, Vern9(); abstol = 1e-13, reltol = 1e-13).u[end]
norm(exact - first_order(δ)), norm(exact - second_order(δ))
```

## Choose the order and the directions

The number of equations grows with the order and with the number `m` of directions. For a
state of `n` elements it is `n (1 + m)` at order 1 and `n (1 + m + m (m + 1) / 2)` at order
2, since `stt` is symmetric and only one of each pair of equal entries is integrated:

| Directions, `n = 6` | `order = 1` | `order = 2` |
|---|---:|---:|
| the initial state | 42 | 168 |
| the initial state and one parameter | 48 | 216 |

- Leave out `parameters = true` if only the derivatives by the initial state are needed.
- An adaptive solver controls the error of all the equations, so the steps can be smaller
  than those of the original equation. Pass a vector `abstol` to weigh `x`, `stm` and `stt`
  separately.
- For a stiff equation use an implicit solver and make the problem with
  `jac = true, sparse = true`, with SparseArrays.jl loaded; most entries of the Jacobian of
  the variational equations are zero.
- If the initial state depends on the parameters, add the chain rule:
  `stm[:, v.parameters] + stm[:, v.states] * dx0_dp`.
- The equations need a right side that is twice differentiable along the solution. At an
  event or a switch the derivatives jump, and the equations do not have these jumps;
  [`CasADiCodegen.nonsmooth_operations`](@ref) finds the switches of a function.
