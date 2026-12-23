# Use the generated derivatives from an AD package

[`CasADiCodegen.differentiable`](@ref) makes a CasADi function a Julia function with
ChainRulesCore.jl rules, so that an AD package such as Zygote.jl takes its derivatives
from generated code instead of tracing it.

## Wrap a CasADi function with AD rules

Call the result as the out-of-place function of [`build_function`](@ref), whose
keywords it takes:

```@example rules
using CasADiCodegen

x, p = SX.sym("x", 2), SX.sym("p")
f = CasadiFunction("f", [x, p], [p * x[1] * sin(x[2])])

d = CasADiCodegen.differentiable(f)
x0 = [2.0, pi / 2]
p0 = [3.0]
d(x0, p0)
```

## Get gradients through ChainRulesCore rules

The rules exist once ChainRulesCore.jl is loaded. The pullback of the reverse rule
returns the gradients by `x` and by `p`:

```@example rules
import ChainRulesCore

y, pullback = ChainRulesCore.rrule(d, x0, p0)
pullback([1.0])
```

An AD package calls the rules in the same way:

```julia
import Zygote

dx, dp = Zygote.gradient((x, p) -> sum(abs2, d(x, p)), x0, p0)
```

The code of each rule is generated at its first use, so that call is slower.

Each gradient has the shape and the structure of its argument: a matrix with one column for
a matrix with one column, and a `Diagonal` for a `Diagonal`.

Make the function without the options `is_diff_in` and `is_diff_out` that disable a
derivative. The rules need the derivatives of all results by all arguments, and throw an
`ArgumentError` if one is disabled, because CasADi would give zero for it.
