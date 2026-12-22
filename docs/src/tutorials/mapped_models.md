# Models with a repeated element

A model that applies one element many times, such as the links of a chain or the cells of
a mesh, can be expanded to scalar code, which repeats the element at each application, or
kept as matrix code, in which the element is one function called in a loop. In this
tutorial, we generate a hanging chain as matrix code, then assemble its sparse Jacobian
from the Jacobian of one link, which compiles in a fraction of the time that
expanded or matrix code of the whole model needs.

## Write one link as a scalar function

The chain has `N` equal masses, and the first one hangs from a fixed point at the origin.
A viscoelastic link of rest length 1 joins each mass to the previous one. The state of a
point is its position followed by its velocity, and the parameters `q` are the stiffness,
the damping and the mass. The function `link` returns the acceleration that the tension
of the link gives to its end `a`; its end `b` receives the opposite one:

```@example chain
using CasADiCodegen

a, b, q = SX.sym("a", 6), SX.sym("b", 6), SX.sym("q", 3)
d = b[1:3] - a[1:3]
len = casadi.norm_2(d)
tension = q[1] * (len - 1) + q[2] * casadi.dot(b[4:6] - a[4:6], d) / len
pull = tension / q[3] * d / len
link = CasadiFunction("link", [a, b, q], [pull])
nothing # hide
```

## Map the link over the chain

`casadi.map` applies `link` to `N` columns of arguments. The columns of `points` are the
masses, and the same matrix shifted by one column, with the fixed point in front, holds
the other end of each link:

```@example chain
function chain_model(N)
    x, p = MX.sym("x", 6N), MX.sym("p", 3)
    points = casadi.reshape(x, 6, N)
    ends = (hcat(MX.zeros(6, 1), points[:, 1:N-1]), points, casadi.repmat(p, 1, N))
    pulls = casadi.map(link, N)(ends...)
    gravity = casadi.repmat(MX([0.0, 0.0, -9.81]), 1, N)
    acceleration = hcat(pulls[:, 2:N], MX.zeros(3, 1)) - pulls + gravity
    rhs = casadi.vec(vcat(points[4:6, :], acceleration))
    CasadiFunction("chain", [x, p], [rhs], ["x", "p"], ["rhs"]), x, p, ends
end

N = 20
chain, x, p, ends = chain_model(N)
casadi.n_instructions(chain), casadi.n_instructions(chain_model(2N)[1])
```

The number of instructions of the matrix function does not depend on `N`.

## Keep the matrix operations

By default, `ODEFunction` expands the model to scalar operations; `expand = false` keeps
the map as a loop, in the right side and in the Jacobian that CasADi derives from it:

```@example chain
import SciMLBase
using SparseArrays

f = SciMLBase.ODEFunction(chain; sparse = true, paramjac = false, expand = false)
nnz(f.jac_prototype)
```

The chain starts at rest along the horizontal axis, and its stiff links call for an
implicit method:

```@example chain
using OrdinaryDiffEqBDF: FBDF

u0 = vec([i == 1 ? float(k) : 0.0 for i in 1:6, k in 1:N])
parameters = [1.0e4, 50.0, 0.1]
problem = SciMLBase.ODEProblem(f, u0, (0.0, 1.0), parameters)
solution = solve(problem, FBDF(); abstol = 1e-8, reltol = 1e-8)
solution.u[end][end-5:end-3]    # position of the last mass
```

## Assemble the Jacobian from the Jacobian of one link

CasADi differentiates the mapped model in several directions, and each direction
passes over all links. The structure of the chain gives a shorter computation: link `k`
contributes one 3 by 12 matrix, the derivative of its `pull` by the states of its two ends,
and every element of the chain Jacobian is a sum of such elements or the constant 1 that
relates a position to its velocity. We therefore map the Jacobian of the link:

```@example chain
link_jacobian = CasadiFunction("link_jacobian", [a, b, q],
                               [casadi.densify(jacobian(pull, vcat(a, b)))])
blocks = CasadiFunction("blocks", [x, p], [casadi.map(link_jacobian, N)(ends...)])
_, blocks! = build_function(blocks; expression = Val{false}, expand = false)
_, chain! = build_function(chain; expression = Val{false}, expand = false)
nothing # hide
```

Link `k` pulls mass `k - 1` forward and mass `k` back. For each element of its matrix, we
record the row and column in the chain Jacobian, the position `source` in the output of
`blocks!`, and the sign; the fixed point has no row and no column:

```@example chain
function assembly(N)
    rows, columns, sources, signs = Int[], Int[], Int[], Float64[]
    for k in 1:N, j in 1:12, i in 1:3, (mass, sign) in ((k - 1, 1.0), (k, -1.0))
        row, column = 6(mass - 1) + 3 + i, 6(k - 2) + j
        (mass >= 1 && column >= 1) || continue
        push!(rows, row)
        push!(columns, column)
        push!(sources, 36(k - 1) + 3(j - 1) + i)
        push!(signs, sign)
    end
    positions = [6(k - 1) + i for k in 1:N for i in 1:3]
    prototype = sparse([rows; positions; 1:6N], [columns; positions .+ 3; 1:6N], 1.0)
    I, J, _ = findnz(prototype)
    place = Dict(zip(zip(I, J), eachindex(I)))    # (row, column) => index in nonzeros
    gather = sparse([place[rc] for rc in zip(rows, columns)], sources, signs,
                    nnz(prototype), 36N)
    prototype, gather, [place[(r, r + 3)] for r in positions]
end

prototype, gather, velocity_places = assembly(N)
nnz(prototype)
```

The prototype also stores the diagonal, because an implicit solver adds a multiple of the
identity to the Jacobian. `gather` maps the link matrices to the nonzeros of the Jacobian,
so the assembly is one sparse product:

```@example chain
using LinearAlgebra: mul!

function assembled_jacobian(blocks!, gather, velocity_places, N)
    values = zeros(3, 12N)
    function (J, u, p, t)
        blocks!((values,), (u, p))
        mul!(nonzeros(J), gather, vec(values))
        nonzeros(J)[velocity_places] .= 1
        nothing
    end
end

jac! = assembled_jacobian(blocks!, gather, velocity_places, N)
g = SciMLBase.ODEFunction((du, u, p, t) -> chain!((du,), (u, p)); jac = jac!, jac_prototype = prototype)
nothing # hide
```

Both functions give the same Jacobian to rounding error, here at the final state, and the
same motion to the tolerance of the solver:

```@example chain
u = solution.u[end]
J, K = copy(f.jac_prototype), copy(g.jac_prototype)
f.jac(J, u, parameters, 0.0)
g.jac(K, u, parameters, 0.0)
assembled = solve(SciMLBase.remake(problem; f = g), FBDF(); abstol = 1e-8, reltol = 1e-8)
maximum(abs, J - K) / maximum(abs, J), maximum(abs, assembled.u[end] - u)
```

`jac!` writes to the shared array `values`, so tasks that run at the same time need one
`jac!` each.

## Compare the three forms

The first call includes the compilation of the right side and of the Jacobian; the other
columns are the shortest of 2,000 calls. Each form ran in its own process on Julia 1.13,
after a chain of three masses had compiled the package itself:

| `N` | Form | First call | Jacobian | Right side |
|---|---|---|---|---|
| 20 | Expanded, `expand = true` | 2.0 s | 1.0 µs | 0.2 µs |
| 20 | Matrix code, `expand = false` | 4.9 s | 15 µs | 0.9 µs |
| 20 | Assembled | 0.3 s | 2.4 µs | 0.8 µs |
| 80 | Expanded, `expand = true` | 13.1 s | 3.7 µs | 0.5 µs |
| 80 | Matrix code, `expand = false` | 4.5 s | 60 µs | 3.1 µs |
| 80 | Assembled | 0.3 s | 9 µs | 3.0 µs |
| 320 | Expanded, `expand = true` | 19.4 s | 20 µs | 2.0 µs |
| 320 | Matrix code, `expand = false` | 4.6 s | 235 µs | 12.5 µs |
| 320 | Assembled | 0.5 s | 40 µs | 12.4 µs |

Expanded code has the fastest calls at each of these sizes, so it suits a short chain or a
model that is solved many times, for which the cache on disk also removes the repeated
compilation (see [Large functions and the cache on disk](@ref)). Matrix code compiles in a
time that does not depend on `N` and needs one keyword, but its Jacobian is the slowest.
The assembled Jacobian compiles fastest and takes two to three times as long per call as the
expanded one, at the price of the index computation above.
