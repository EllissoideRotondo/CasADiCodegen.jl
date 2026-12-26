# Smooth forms of the operations that switch: a step, the sign, the absolute value, the
# maximum and the minimum of a switching value, over a layer of a given width.

const SMOOTH_KINDS = (:tanh, :algebraic)

function check_smooth(width, kind::Symbol)
    @requires kind in SMOOTH_KINDS "the kind of a smooth switch must be :tanh or :algebraic; got $(repr(kind))"
    if width isa Real
        @requires width > 0 "the width of a smooth switch must be positive; got $width"
    else
        @requires width isa Symbolic && casadi.is_scalar(width) "the width of a smooth switch must be a positive number or a scalar SX or MX; got $(typeof(width))"
    end
end

"The arguments as numbers, or all as the symbol type among them (MX before SX)."
function symbolic_arguments(arguments...)
    has_sx, has_mx = any(a -> a isa SX, arguments), any(a -> a isa MX, arguments)
    @requires !(has_sx && has_mx) "a smooth switch takes SX or MX, not both"
    T = has_mx ? MX : has_sx ? SX : nothing
    @requires all(a -> a isa Real || a isa Symbolic, arguments) "a smooth switch takes numbers, SX or MX; got $(join(map(typeof, arguments), ", "))"
    T === nothing ? arguments : map(a -> a isa T ? a : convert(T, Float64(a)), arguments)
end

product(a::Real, b::Real) = a * b
product(a::Symbolic, b::Symbolic) = casadi.times(a, b)

sign_value(s::Real, width::Real, kind::Symbol) = kind === :tanh ? tanh(s / width) : s / hypot(s, width)
sign_value(s::Symbolic, width::Symbolic, kind::Symbol) = kind === :tanh ? casadi.tanh(casadi.rdivide(s, width)) : casadi.rdivide(s, casadi.hypot(s, width))

abs_value(s, width, kind) = product(s, sign_value(s, width, kind))

"The product `c * v` of a weight `c` and a value `v`, which is 0 where `c` is 0, also for a `v` that is not finite."
weighted(c::Real, v::Real) = iszero(c) ? zero(c * v) : c * v
weighted(c::T, v::T) where {T<:Symbolic} = casadi.binary(T, casadi.OP_IF_ELSE_ZERO, c, product(c, v))

# Weights in place of (a + b ± |a - b|) / 2, whose sum loses the digits of the smaller operand.
function max_value(a, b, width, kind)
    sign = sign_value(a - b, width, kind)
    weighted((1 + sign) / 2, a) + weighted((1 - sign) / 2, b)
end
function min_value(a, b, width, kind)
    sign = sign_value(a - b, width, kind)
    weighted((1 - sign) / 2, a) + weighted((1 + sign) / 2, b)
end

"""
    smooth_step(s, width; kind = :tanh)
    smooth_sign(s, width; kind = :tanh)
    smooth_abs(s, width; kind = :tanh)
    smooth_max(a, b, width; kind = :tanh)
    smooth_min(a, b, width; kind = :tanh)

Smooth forms of a step, `sign`, `abs`, `max` and `min` of the switching value `s`, or of
`a - b`, over a layer of width `width` around zero. Outside the layer each form tends to
the operation that it replaces; inside it the form is smooth, so that the derivatives of a
flow through it include the switch.

The arguments are numbers (any `Real`, dual numbers included), or SX or MX expressions,
on which the forms act element by element. `width` is a positive number or a scalar
symbol, so that it can be a model parameter that a continuation lowers. A number among
symbolic arguments becomes a constant of their type.

| Function            | `kind = :tanh`                | `kind = :algebraic`  |
|:------------------- |:----------------------------- |:-------------------- |
| `smooth_sign(s, ε)` | `tanh(s/ε)`                   | `s / hypot(s, ε)`    |
| `smooth_step(s, ε)` | `(1 + smooth_sign(s, ε)) / 2` | same                 |
| `smooth_abs(s, ε)`  | `s * smooth_sign(s, ε)`       | same                 |
| `smooth_max(a, b, ε)` | `c a + (1 - c) b` with `c = smooth_step(a - b, ε)` | same |
| `smooth_min(a, b, ε)` | `(1 - c) a + c b` with the same `c` | same        |

So `smooth_step(0, ε) == 1/2`, `smooth_abs(0, ε) == 0` and `smooth_max(a, a, ε) == a`.
The error of `smooth_abs` against `abs` is at most `0.28ε` with `:tanh` and `0.31ε` with
`:algebraic`. The tails of `tanh` decay exponentially and those of the algebraic kind as
`ε²/s²`, so for a flow that crosses the surface the `:tanh` kind converges faster as `ε`
falls.

An operand of `smooth_max` or `smooth_min` with the weight 0 does not enter the result, so
with `:tanh` a missing bound can be `Inf` or `1e20`. The `:algebraic` kind needs finite
arguments.

Throws an `ArgumentError` if `width` is not positive, if `kind` is neither `:tanh` nor
`:algebraic`, or if the arguments mix SX and MX.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> CasADiCodegen.smooth_sign(0.5, 0.1) ≈ tanh(5)
true

julia> x = SX.sym("x");

julia> width = SX.sym("width");

julia> CasADiCodegen.smooth_step(x, width)
SX(((1+tanh((x/width)))/2))
```
"""
function smooth_step(s, width; kind::Symbol = :tanh)
    check_smooth(width, kind)
    s, width = symbolic_arguments(s, width)
    (1 + sign_value(s, width, kind)) / 2
end

"""
    smooth_sign(s, width; kind = :tanh)

Smooth form of `sign(s)` over a layer of width `width`: `tanh(s/width)`, or
`s / hypot(s, width)` with `kind = :algebraic`. See [`smooth_step`](@ref).
"""
function smooth_sign(s, width; kind::Symbol = :tanh)
    check_smooth(width, kind)
    sign_value(symbolic_arguments(s, width)..., kind)
end

"""
    smooth_abs(s, width; kind = :tanh)

Smooth form of `abs(s)` over a layer of width `width`: `s * smooth_sign(s, width; kind)`.
See [`smooth_step`](@ref).
"""
function smooth_abs(s, width; kind::Symbol = :tanh)
    check_smooth(width, kind)
    abs_value(symbolic_arguments(s, width)..., kind)
end

"""
    smooth_max(a, b, width; kind = :tanh)

Smooth form of `max(a, b)` over a layer of width `width` in `a - b`:
`c a + (1 - c) b` with `c = smooth_step(a - b, width; kind)`. See [`smooth_step`](@ref).
"""
function smooth_max(a, b, width; kind::Symbol = :tanh)
    check_smooth(width, kind)
    max_value(symbolic_arguments(a, b, width)..., kind)
end

"""
    smooth_min(a, b, width; kind = :tanh)

Smooth form of `min(a, b)` over a layer of width `width` in `a - b`:
`(1 - c) a + c b` with `c = smooth_step(a - b, width; kind)`. See [`smooth_step`](@ref).
"""
function smooth_min(a, b, width; kind::Symbol = :tanh)
    check_smooth(width, kind)
    min_value(symbolic_arguments(a, b, width)..., kind)
end

# The graph transform `smoothed`: each operation that switches on the chosen inputs becomes
# its smooth form. A value of the graph carries three flags: it depends on the chosen inputs
# (SELECTED), it depends on the result of a rewritten operation (SOFT), or it is a soft
# condition in [0, 1], written by a rewritten comparison or by a logical operation on such
# conditions (TRUTH). A TRUTH value is SOFT, and a SOFT value is SELECTED. The flag HARD marks
# a value that is 0 or 1: such a constant, or the result of a kept test.

const SELECTED, SOFT, TRUTH, HARD = 0x01, 0x02, 0x04, 0x08

"Operations that copy or rearrange values, so that a matrix of conditions stays one."
const TRUTH_PRESERVING = (:OP_ASSIGN, :OP_GETNONZEROS, :OP_RESHAPE, :OP_TRANSPOSE, :OP_HORZCAT, :OP_VERTCAT, :OP_DIAGCAT,
                          :OP_HORZSPLIT, :OP_VERTSPLIT, :OP_DIAGSPLIT, :OP_SUBREF, :OP_SPARSITY_CAST,
                          :OP_PROJECT, :OP_DENSIFY, :OP_SPARSIFY, :OP_HORZREPMAT)

"Operations that `smoothed` keeps, and that would move their switch on a soft operand."
const KEPT_SWITCHES = (:OP_EQ, :OP_NE, :OP_FLOOR, :OP_CEIL, :OP_FMOD, :OP_REMAINDER, :OP_LOW, :OP_FIND,
                       :OP_IF_ELSE_ZERO, :OP_NOT, :OP_AND, :OP_OR)

"The places, among the operands of the operation `op`, of those that are element indices (see `INDEX_OPERATIONS`)."
index_operands(op::Symbol, count::Integer) = op === :OP_GETNONZEROS_PARAM ? (2:count) :
                                             op in (:OP_SETNONZEROS_PARAM, :OP_ADDNONZEROS_PARAM) ? (3:count) : (1:0)

"The state of one run of `smoothed`: the kind, the switches kept on the chosen inputs, the transformed callees, and the count of rewrites."
mutable struct Smoothing
    const kind::Symbol
    const kept::Set{Symbol}
    const callees::Dict{Any,Any}
    rewrites::Int
end
Smoothing(kind::Symbol) = Smoothing(kind, Set{Symbol}(), Dict{Any,Any}(), 0)

selected(flag::UInt8) = flag & SELECTED != 0
soft(flag::UInt8) = flag & SOFT != 0
truth(flag::UInt8) = flag & TRUTH != 0
condition(flag::UInt8) = flag & (TRUTH | HARD) != 0

"The flag of a constant with the nonzeros `values`."
constant_flag(values) = all(v -> v == 0 || v == 1, values) ? HARD : 0x00

"The elements of the MX `a` as scalars, structural zeros included, in column order."
elements(a::MX) = (v = casadi.vec(casadi.densify(a)); MX[v[k] for k in 1:casadi.numel(v)])

"""
    smooth_operation(op, operands, flags, width, s, T) -> (value, flag) or nothing

The smooth replacement of the operation `op` of the type `T` (SX or MX) on `operands`,
whose flags are `flags`, and the flag of the result; `nothing` when `op` is kept.
"""
function smooth_operation(op::Symbol, operands::Vector, flags::Vector{UInt8}, width, s::Smoothing, ::Type{T}) where {T}
    kind, on = s.kind, any(selected, flags)
    a = operands[1]
    value, flag = if on && op in (:OP_LT, :OP_LE)
        (1 + sign_value(operands[2] - a, width, kind)) / 2, SELECTED | SOFT | TRUTH
    elseif on && op === :OP_SIGN
        sign_value(a, width, kind), SELECTED | SOFT
    elseif on && op === :OP_FABS
        abs_value(a, width, kind), SELECTED | SOFT
    elseif on && op === :OP_FMAX
        max_value(a, operands[2], width, kind), SELECTED | SOFT
    elseif on && op === :OP_FMIN
        min_value(a, operands[2], width, kind), SELECTED | SOFT
    elseif on && op === :OP_COPYSIGN
        # Each operand has a switch of its own.
        magnitude = selected(flags[1]) ? abs_value(a, width, kind) : abs(a)
        sign = selected(flags[2]) ? sign_value(operands[2], width, kind) : casadi.copysign(T(1.0), operands[2])
        selected(flags[2]) || !selected(flags[1]) || push!(s.kept, op)
        product(magnitude, sign), SELECTED | SOFT
    elseif on && op === :OP_NORM1
        casadi.sum1(casadi.vec(abs_value(a, width, kind))), SELECTED | SOFT
    elseif on && op in (:OP_NORMINF, :OP_MMAX, :OP_MMIN) && casadi.numel(a) > 0
        terms = elements(op === :OP_NORMINF ? abs_value(a, width, kind) : a)
        foldl((m, e) -> op === :OP_MMIN ? min_value(m, e, width, kind) : max_value(m, e, width, kind), terms), SELECTED | SOFT
    elseif op in (:OP_NOT, :OP_AND, :OP_OR) && any(truth, flags)
        @requires !any(f -> soft(f) && !truth(f), flags) "smoothed: $op of a condition and of a smoothed value that is not a condition; the value is never exactly 0, so the switch would move"
        # A plain operand is 0 or not 0, as a logical operation reads it.
        # `c | d` is written as `!(!c & !d)`, which is exactly 1 where a condition is.
        c = [truth(f) ? v : casadi.binary(T, casadi.OP_NE, v, T(0.0)) for (v, f) in zip(operands, flags)]
        (op === :OP_NOT ? 1 - c[1] : op === :OP_AND ? product(c[1], c[2]) : 1 - product(1 - c[1], 1 - c[2])), SELECTED | SOFT | TRUTH
    elseif op === :OP_IF_ELSE_ZERO && truth(flags[1])
        # Where the soft condition is exactly 0, the branch stays out, even when it is NaN.
        weighted(a, operands[2]), (flags[2] & SELECTED) | SELECTED | SOFT
    else
        return nothing
    end
    s.rewrites += 1
    value, flag
end

"""
    kept_operation!(op, flags, s) -> flag

Check the operation `op` that `smoothed` keeps, on operands with the flags `flags`, and
return the flag of its result. A switch on a soft operand throws `ArgumentError`, since a
soft value is never exactly 0 or an integer and the switch would move. So does a soft
element index, which the operation truncates to an integer. A switch on the chosen inputs
is recorded in `s.kept`.
"""
function kept_operation!(op::Symbol, flags::Vector{UInt8}, s::Smoothing)
    isempty(flags) && return 0x00
    if op in KEPT_SWITCHES
        interest = op === :OP_IF_ELSE_ZERO ? flags[1:1] : flags
        @requires !any(soft, interest) "smoothed: $op of a smoothed value$(all(truth, interest) ? "" : " that is not a condition"); the value is never exactly 0 or an integer, so the switch would move. Write the test on the switching function itself."
        any(selected, interest) && push!(s.kept, op)
    end
    # A smoothed operand does not move these switches.
    op in (:OP_ATAN2, :OP_BSPLINE) && any(selected, flags) && push!(s.kept, op)
    index_flags = view(flags, index_operands(op, length(flags)))
    any(selected, index_flags) && push!(s.kept, op)
    @requires !any(soft, index_flags) "smoothed: an element index of $op is a smoothed value, which is not an integer, so another element would be used. Choose between the elements with `if_else`."
    flag = reduce(|, flags) & (SELECTED | SOFT)
    op in TRUTHS ? flag | HARD : op in TRUTH_PRESERVING ? joined_flag(flags) : flag
end

"""
    scalar_symbols(name, sparsity) -> (symbol, nonzeros)

A symbolic SX input of the pattern `sparsity` whose nonzeros are the scalar symbols
`nonzeros`, so that a replay of an SX function reads its nonzeros by place.
"""
function scalar_symbols(name::AbstractString, sparsity::casadi.Sparsity)
    n = casadi.nnz(sparsity)
    nonzeros = SX[SX.sym("$(name)_$j") for j in 0:n-1]
    (n == 0 ? SX.sym(name, sparsity) : SX(sparsity, vertcat(nonzeros))), nonzeros
end

"""
    smooth_scalar(g, nonzeros, flags, width, s) -> (results, flags)

Replay the instructions of the SX function `g` on the scalar expressions `nonzeros`, one
vector per input, with each switch replaced by its smooth form of width `width`. Return the
results with the sparsity patterns of `g`, and the flag of each. A value that `g` shares
stays shared, since each work slot becomes one expression.
"""
function smooth_scalar(g::casadi.Function, nonzeros::Vector{Vector{SX}}, flags_in::Vector{UInt8}, width::SX, s::Smoothing)
    @requires length(nonzeros) == casadi.n_in(g) == length(flags_in) "smoothed: function \"$(casadi.name(g))\" has $(casadi.n_in(g)) inputs"
    names = op_names()
    work, flags = Vector{SX}(undef, casadi.sz_w(g)), zeros(UInt8, casadi.sz_w(g))
    out = [Vector{SX}(undef, casadi.nnz_out(g, o)) for o in 0:casadi.n_out(g)-1]
    out_flags = [UInt8[] for _ in 0:casadi.n_out(g)-1]
    for k in 0:casadi.n_instructions(g)-1
        # Loop invariant: each slot written so far holds the smoothed value of the slot of `g`, and its flag.
        id = casadi.instruction_id(g, k)
        op = names[id]
        i, o = casadi.instruction_input(g, k), casadi.instruction_output(g, k)
        if op === :OP_INPUT
            work[o[1]+1], flags[o[1]+1] = nonzeros[i[1]+1][i[2]+1], flags_in[i[1]+1]
        elseif op === :OP_OUTPUT
            out[o[1]+1][o[2]+1] = work[i[1]+1]
            push!(out_flags[o[1]+1], flags[i[1]+1])
        elseif op === :OP_CONST
            constant = casadi.instruction_constant(g, k)
            work[o[1]+1], flags[o[1]+1] = SX(constant), constant_flag(constant)
        else
            @requires haskey(OPERATIONS, op) "smoothed: function \"$(casadi.name(g))\" has the operation $op, which the transform does not read"
            slots = OPERATIONS[op].arity == 2 ? [i[1] + 1, i[2] + 1] : [i[1] + 1]
            operands, operand_flags = work[slots], flags[slots]
            replaced = smooth_operation(op, operands, operand_flags, width, s, SX)
            work[o[1]+1], flags[o[1]+1] = replaced !== nothing ? replaced :
                (length(slots) == 1 ? casadi.unary(SX, id, operands[1]) : casadi.binary(SX, id, operands[1], operands[2]), kept_operation!(op, operand_flags, s))
        end
    end
    @ensures all(v -> all(k -> isassigned(v, k), eachindex(v)), out) "smoothed: function \"$(casadi.name(g))\": a nonzero of a result was not written"
    results = [casadi.nnz_out(g, o) == 0 ? SX(casadi.size1_out(g, o), casadi.size2_out(g, o)) : SX(casadi.sparsity_out(g, o), vertcat(out[o+1])) for o in 0:casadi.n_out(g)-1]
    results, UInt8[joined_flag(f) for f in out_flags]
end

"The flag of a value whose parts have the flags `flags`: when each part is a condition, a TRUTH with a soft part, else a HARD."
joined_flag(flags) = isempty(flags) ? 0x00 : (reduce(|, flags) & (SELECTED | SOFT)) |
                                             (!all(condition, flags) ? 0x00 : any(truth, flags) ? TRUTH : HARD)

"The results of the MX function `g` as expressions of its inputs `casadi.mx_in(g)`."
function defining_outputs(g::casadi.Function)
    # CasADi writes each block of a concatenated result with an instruction of its own, which has the offset of the block.
    blocks = [Tuple{Int,MX}[] for _ in 1:casadi.n_out(g)]
    for k in 0:casadi.n_instructions(g)-1
        casadi.instruction_id(g, k) == casadi.OP_OUTPUT || continue
        node = casadi.instruction_MX(g, k)
        push!(blocks[casadi.instruction_output(g, k)[1]+1], (Int(casadi.info(node)["offset"]), casadi.dep(node, 0)))
    end
    MX[joined_blocks([last(b) for b in sort(blocks[o+1]; by = first)], casadi.sparsity_out(g, o)) for o in 0:casadi.n_out(g)-1]
end

"The expression with the sparsity `pattern` whose nonzeros are those of `blocks`, one block after the other."
function joined_blocks(blocks::Vector{MX}, pattern)
    isempty(blocks) && return MX(casadi.size1(pattern), casadi.size2(pattern))
    length(blocks) == 1 && sparsity_tuple(casadi.sparsity(blocks[1])) == sparsity_tuple(pattern) && return blocks[1]
    @requires sum(casadi.nnz, blocks) == casadi.nnz(pattern) "smoothed: the blocks of a result do not have its nonzeros"
    MX(pattern, vcat([casadi.sparsity_cast(b, casadi.Sparsity.dense(casadi.nnz(b), 1)) for b in blocks]...))
end

"`value` with the sparsity pattern of `node`, which a substitution needs."
fitted_to(value::MX, node::MX) =
    sparsity_tuple(casadi.sparsity(value)) == sparsity_tuple(casadi.sparsity(node)) ? value : casadi.project(value, casadi.sparsity(node))

"""
    smooth_graph(outputs, symbols, flags, width, s) -> (results, flags)

Rewrite the switches in the MX expressions `outputs` of the symbols `symbols`, whose flags
are `flags`, into smooth forms of width `width`. Each switch node gets its replacement, a
call of an SX or MX function gets a call of its transform, and `casadi.graph_substitute` puts
the replacements in, so that the rest of the graph stays as it is.
"""
function smooth_graph(outputs::Vector{MX}, symbols::Vector{MX}, flags_in::Vector{UInt8}, width::MX, s::Smoothing)
    g = Front.Function("smoothing", symbols, outputs)
    names = op_names()
    flags, depth = Dict{Int,UInt8}(), Dict{Int,Int}()
    # A replacement is written on new symbols in place of the operands of its node: MX folds
    # a product with an `if_else_zero` operand into a new node, which would hide that operand
    # from a substitution.
    nodes, replacements, placeholders, operand_nodes, levels = MX[], MX[], MX[], MX[], Int[]
    block_flags = [UInt8[] for _ in outputs]
    for k in 0:casadi.n_instructions(g)-1
        # Loop invariant: each slot written so far holds its flag, and the depth of nesting of the replacements it depends on.
        op = names[casadi.instruction_id(g, k)]
        i, o = casadi.instruction_input(g, k), casadi.instruction_output(g, k)
        node = casadi.instruction_MX(g, k)
        if op === :OP_OUTPUT
            push!(block_flags[o[1]+1], get(flags, i[1], 0x00))
            continue
        elseif op === :OP_INPUT
            flags[o[1]], depth[o[1]] = flags_in[Int(casadi.info(node)["ind"])+1], 0
            continue
        elseif op === :OP_CONST
            flags[o[1]], depth[o[1]] = constant_flag(casadi.nonzeros(casadi.to_DM(node))), 0
            continue
        end
        operand_flags = UInt8[get(flags, j, 0x00) for j in i]
        level = maximum((get(depth, j, 0) for j in i); init = 0)
        operands = MX[casadi.dep(node, j) for j in 0:casadi.n_dep(node)-1]
        stand_ins = MX[MX.sym("operand", casadi.sparsity(a)) for a in operands]
        if op === :OP_CALL
            replaced, results = smooth_call(node, operand_flags, width, s; arguments = stand_ins)
            replaced === nothing || (append!(placeholders, stand_ins); append!(operand_nodes, operands))
            for (j, slot) in enumerate(o)
                slot >= 0 || continue
                flags[slot], depth[slot] = results[j], level
                if replaced !== nothing
                    push!(nodes, casadi.get_output(node, j - 1))
                    push!(replacements, fitted_to(replaced[j], nodes[end]))
                    push!(levels, level + 1)
                    depth[slot] = level + 1
                end
            end
        else
            replaced = !isempty(operands) && length(operands) == length(i) ? smooth_operation(op, stand_ins, operand_flags, width, s, MX) : nothing
            if replaced === nothing
                flag, d = kept_operation!(op, operand_flags, s), level
            else
                push!(nodes, node)
                push!(replacements, fitted_to(replaced[1], node))
                append!(placeholders, stand_ins)
                append!(operand_nodes, operands)
                flag, d = replaced[2], level + 1
                push!(levels, d)
            end
            foreach(slot -> slot >= 0 && (flags[slot] = flag; depth[slot] = d), o)
        end
    end
    out_flags = UInt8[joined_flag(f) for f in block_flags]
    isempty(nodes) && return outputs, out_flags
    # Level by level, the operands get the replacements of the levels below, and then go in
    # place of their symbols. The operand graphs are those of `g`, so each node is found.
    done, values = MX[], MX[]
    for level in 1:maximum(levels)
        # Loop invariant: `values` holds the final replacement of each node in `done`, the nodes of the levels below `level`.
        here = findall(==(level), levels)
        isempty(here) && continue
        current = isempty(done) || isempty(operand_nodes) ? operand_nodes : as_list(casadi.graph_substitute(operand_nodes, done, values))
        written = isempty(placeholders) ? replacements[here] : as_list(casadi.graph_substitute(replacements[here], placeholders, current))
        append!(done, nodes[here])
        append!(values, written)
    end
    @ensures length(values) == length(nodes) "smoothed: a replacement of the graph was not written"
    as_list(casadi.graph_substitute(outputs, done, values)), out_flags
end

"""
    smooth_call(node, flags, width, s) -> (results or nothing, flags)

The smooth replacement of the results of the call `node` whose arguments have the flags
`flags`, or `nothing` when the call stays, and the flag of each result. An SX or MX
function, a `map` of one and the branches of a switch are transformed; the index of a
switch and the point of a `linear` interpolant are kept; the body of any other function,
such as a Julia callback, an external function or a solver, is not read.
"""
function smooth_call(node::MX, flags::Vector{UInt8}, width::MX, s::Smoothing; arguments::Vector{MX} = MX[casadi.dep(node, j) for j in 0:casadi.n_dep(node)-1])
    callee = casadi.which_function(node)
    n = casadi.n_out(callee)
    union_flag = isempty(flags) ? 0x00 : reduce(|, flags) & (SELECTED | SOFT)
    (any(selected, flags) && length(flags) == casadi.n_in(callee)) || return nothing, fill(union_flag, n)
    class = casadi.class_name(callee)
    if casadi.is_a(callee, "SXFunction") || casadi.is_a(callee, "MXFunction")
        h, changed, results = smoothed_callee(callee, flags, s)
        changed ? (as_list(casadi.call(h, [arguments..., width], false, false)), results) : (nothing, results)
    elseif class in ("Map", "ThreadMap", "OmpMap")
        info = casadi.info(callee)
        h, changed, results = smoothed_callee(info["f"]::casadi.Function, flags, s)
        count = Int(info["n"])
        changed ? (as_list(casadi.call(casadi.map(h, count), MX[arguments..., casadi.repmat(width, 1, count)], false, false)), results) : (nothing, results)
    elseif class == "Switch"
        @requires !soft(flags[1]) "smoothed: the index of a switch (\"$(casadi.name(callee))\") is a smoothed value, so the switch would move"
        selected(flags[1]) && push!(s.kept, :Switch)
        info = casadi.info(callee)
        transform(b) = b isa casadi.Function && !casadi.is_null(b) ? smoothed_callee(b, flags[2:end], s) : nothing
        cases, default = [transform(b) for b in info["f"]], transform(info["f_def"])
        branches = filter(!isnothing, [cases; [default]])
        results = [reduce(|, (b[3][j] for b in branches); init = flags[1] & (SELECTED | SOFT)) & (SELECTED | SOFT) for j in 1:n]
        any(b -> b[2], branches) || return nothing, results
        @requires default !== nothing && all(!isnothing, cases) "smoothed: switch \"$(casadi.name(callee))\" has a branch that is not a function"
        switch = casadi.conditional(casadi.Function, derived_name(casadi.name(callee), "_smoothed"), casadi.Function[b[1] for b in cases], default[1])
        as_list(casadi.call(switch, [arguments..., width], false, false)), results
    else
        if class in ("LinearInterpolant", "LinearInterpolantJac")
            @requires !soft(flags[1]) "smoothed: the point of the interpolant \"$(casadi.name(callee))\" is a smoothed value"
            selected(flags[1]) && push!(s.kept, :LinearInterpolant)
        end
        class in ("BSplineInterpolant", "BlazingSplineFunction") && selected(flags[1]) && push!(s.kept, Symbol(class))
        nothing, fill(union_flag, n)
    end
end

"""
    smoothed_callee(g, flags, s) -> (h, changed, flags)

The transform `h` of the function `g` whose inputs have the flags `flags`: the
inputs of `g` and the width at the end. `changed` tells whether a switch was rewritten.
Each pair of a function and its flags is transformed once.
"""
function smoothed_callee(g::casadi.Function, flags::Vector{UInt8}, s::Smoothing)
    key = (casadi.__hash__(g), flags)
    # The table keeps `g`, since CasADi gives the identity of a freed function to a later one.
    haskey(s.callees, key) && return s.callees[key][1]
    entry = transformed_function(g, flags, s, derived_name(casadi.name(g), "_smoothed"), "width")
    s.callees[key] = (entry, g)
    entry
end

"The options of `g` that say which inputs and results have derivatives, and the default values of its inputs, for `g` with one more input."
function input_options(g::casadi.Function)
    n_in, n_out = casadi.n_in(g), casadi.n_out(g)
    Dict{String,Any}("default_in" => [Float64[casadi.default_in(g, i) for i in 0:n_in-1]; 0.0],
                     "is_diff_in" => [Bool[casadi.is_diff_in(g, i) for i in 0:n_in-1]; true],
                     "is_diff_out" => Bool[casadi.is_diff_out(g, j) for j in 0:n_out-1])
end

"""
    transformed_function(g, flags, s, name, input) -> (h, changed, flags)

The function `name` with the inputs of the function `g` and the scalar input
`input` at the end, the width, whose results are those of `g` with the switches on the
inputs with the flag SELECTED rewritten. `changed` tells whether a switch was rewritten,
and `flags` holds the flag of each result.
"""
function transformed_function(g::casadi.Function, flags::Vector{UInt8}, s::Smoothing, name::AbstractString, input::AbstractString)
    names_in = [casadi.name_in(g, i) for i in 0:casadi.n_in(g)-1]
    names_out = [casadi.name_out(g, j) for j in 0:casadi.n_out(g)-1]
    before = s.rewrites
    if casadi.is_a(g, "SXFunction")
        width = SX.sym(input)
        symbols = [scalar_symbols(names_in[i+1], casadi.sparsity_in(g, i)) for i in 0:casadi.n_in(g)-1]
        results, out_flags = smooth_scalar(g, [last(x) for x in symbols], flags, width, s)
        h = Front.Function(name, [SX[first(x) for x in symbols]..., width], results, [names_in; input], names_out, input_options(g))
    else
        width = MX.sym(input)
        # The graph of another function, such as a map or a solver, is one call of it, which `smooth_call` replaces or keeps.
        graph = casadi.is_a(g, "MXFunction") ? g : (x = MX[x for x in casadi.mx_in(g)];
            Front.Function(derived_name(casadi.name(g), "_call"), x, as_list(casadi.call(g, x, false, false)), names_in, names_out))
        symbols = MX[x for x in casadi.mx_in(graph)]
        results, out_flags = smooth_graph(defining_outputs(graph), symbols, flags, width, s)
        h = Front.Function(name, [symbols..., width], results, [names_in; input], names_out, input_options(g))
    end
    h, s.rewrites > before, out_flags
end

function check_width(ex, width, kind::Symbol)
    @requires kind in SMOOTH_KINDS "smoothed: the kind must be :tanh or :algebraic; got $(repr(kind))"
    @requires casadi.is_symbolic(width) && casadi.is_scalar(width) "smoothed: the width must be a scalar symbol"
    @requires !casadi.depends_on(ex, width) "smoothed: the expression already depends on the width"
end

"""
    ensure_smoothed(h, places, s)

Check that the switches that `nonsmooth_operations` finds in `h` on the inputs `places` are
switches that the transform kept.
"""
function ensure_smoothed(h::casadi.Function, places, s::Smoothing)
    left = setdiff(first.(nonsmooth_operations(h; inputs = places)), s.kept)
    @ensures isempty(left) "smoothed: function \"$(casadi.name(h))\" still switches at $(join(left, ", "))"
    nothing
end

"""
    smoothed(f::CasADiCodegen.Function; kind = :tanh, input = "width", inputs = nothing) -> CasADiCodegen.Function
    smoothed(ex::SX, width::SX; kind = :tanh, inputs = nothing) -> SX
    smoothed(ex::MX, width::MX; kind = :tanh, inputs = nothing) -> MX

Rewrite each switch of an SX or MX function or expression into its smooth form of width
`width`, with the forms of [`smooth_step`](@ref) of the kind `kind`.

The function form returns a function with the name of `f` followed by `_smoothed`, the inputs
and outputs of `f` with their default values and differentiability, and one more scalar input named `input`, the width, at the end. The
expression form returns an expression in the symbols of `ex` and `width`; it suits a model
dictionary: `"ode" => smoothed(ode, width; inputs = x)`, with `width` among the
parameters.

`inputs` chooses the switches to rewrite: those whose operand depends on `inputs`. For a
function it is `nothing` (all inputs), or input places from 1 or input names; for an
expression, `nothing` (all symbols) or an expression of symbols, such as the state. A
switch on other inputs is kept.

| Operation                             | Replacement                                       |
|:------------------------------------- |:------------------------------------------------- |
| `a < b`, `a <= b`                     | `smooth_step(b - a, width)`, a soft condition c   |
| `!c`, `c & d`, `c \\| d`              | `1 - c`, `c d`, `1 - (1 - c) (1 - d)`             |
| `if_else(c, a, b)` without short circuit | `c a + (1 - c) b`                              |
| `sign`, `abs`, `fmin`, `fmax`, `copysign` | `smooth_sign`, `smooth_abs`, `smooth_min`, `smooth_max`, `smooth_abs(a) smooth_sign(b)` |
| MX `norm_1`, `norm_inf`, `mmin`, `mmax` | the sum or a fold of the smooth forms           |
| `==`, `!=`, `floor`, `ceil`, `fmod`, `remainder`, the index of `conditional`, `atan2`, a `linear` interpolant, a B-spline | kept |

A value that the graph shares stays shared, and a call of an SX or MX function, also inside
`map` or a switch, becomes a call of its transform. A Julia callback, an external function
and a solver are kept as they are. In an MX graph a switch is rewritten for the whole
matrix when any element of its operand depends on `inputs`.

Both branches of `if_else` are weighted by the soft condition within about 19 widths of
the surface with `:tanh`, so both must be finite there. Farther away the `:tanh` condition
rounds to exactly 0 or 1, and a branch of weight 0 does not enter the result, even when it
is NaN. The `:algebraic` condition reaches 0 only beyond about 1e8 widths, so with it both
branches must be finite everywhere. One width serves all switches, so the
switching functions need comparable scales. A condition in an `attachAssert` becomes soft
too, and the assertion then fails unless the condition is exactly 1.

Throws an `ArgumentError`:
- for a `kind` other than `:tanh` and `:algebraic`;
- for a `width` that is not a scalar symbol, or that `ex` depends on;
- for SX and MX together;
- for an `input` name that `f` already has, or an entry of `inputs` that `f` does not have;
- for a kept operation on a smoothed value, such as `if_else((x > 0) + (y > 0), a, b)`,
  whose switch would move, or an `if_else` with short circuit on a condition that is
  rewritten;
- for `find` of a smoothed value, or a smoothed value as an element index, such as
  `get_nz(v, false, x > 0)`.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x = SX.sym("x");

julia> width = SX.sym("width");

julia> CasADiCodegen.smoothed(sign(x - 1), width)
SX(tanh(((x-1)/width)))
```
"""
function smoothed(f::casadi.Function; kind::Symbol = :tanh, input::AbstractString = "width", inputs = nothing)
    @requires kind in SMOOTH_KINDS "smoothed: the kind must be :tanh or :algebraic; got $(repr(kind))"
    @requires casadi.is_a(f, "SXFunction") || casadi.is_a(f, "MXFunction") "smoothed: function \"$(casadi.name(f))\" is not an SX or MX function"
    @requires !(input in [casadi.name_in(f, i) for i in 0:casadi.n_in(f)-1]) "smoothed: function \"$(casadi.name(f))\" already has an input named \"$input\"; choose another with the keyword `input`"
    places = input_places(f, inputs)
    s = Smoothing(kind)
    h, _, _ = transformed_function(f, UInt8[i in places ? SELECTED : 0x00 for i in 1:casadi.n_in(f)], s, derived_name(casadi.name(f), "_smoothed"), input)
    ensure_smoothed(h, places, s)
    h
end

"The places of the symbols `symbols` on which `inputs` depends, from 1: all with `nothing`."
function chosen_symbols(symbols, inputs, ::Type{T}) where {T}
    inputs === nothing && return collect(eachindex(symbols))
    @requires inputs isa T "smoothed: `inputs` must be an expression of the type of the expression, $T"
    findall(v -> casadi.depends_on(inputs, v), symbols)
end

function smoothed(ex::SX, width::SX; kind::Symbol = :tanh, inputs = nothing)
    check_width(ex, width, kind)
    symbols = SX[v for v in casadi.symvar(ex)]
    places = chosen_symbols(symbols, inputs, SX)
    s = Smoothing(kind)
    flags = UInt8[k in places ? SELECTED : 0x00 for k in eachindex(symbols)]
    results, _ = smooth_scalar(Front.Function("smoothing", symbols, [ex]), [[v] for v in symbols], flags, width, s)
    ensure_smoothed(Front.Function("smoothed", [symbols..., width], results), places, s)
    only(results)
end

function smoothed(ex::MX, width::MX; kind::Symbol = :tanh, inputs = nothing)
    check_width(ex, width, kind)
    symbols = MX[v for v in casadi.symvar(ex)]
    places = chosen_symbols(symbols, inputs, MX)
    s = Smoothing(kind)
    flags = UInt8[k in places ? SELECTED : 0x00 for k in eachindex(symbols)]
    results, _ = smooth_graph([ex], symbols, flags, width, s)
    ensure_smoothed(Front.Function("smoothed", [symbols..., width], results), places, s)
    only(results)
end

smoothed(ex::Symbolic, width; kind::Symbol = :tanh, inputs = nothing) =
    throw(ArgumentError("smoothed: an $(typeof(ex)) expression takes a width of the same type; got $(typeof(width))"))
