# Switches in a right side. CasADi differentiates an operation such as `if_else` or `sign`
# branch by branch, so the derivatives of an integration through a switch that moves with
# the state miss the jump of the STM at the switching time. The scan here finds such
# operations in the graph of a function, and the integrators of this package and of CasADi
# warn about them when they are built.

"""
The operations that switch at a surface of their operand, with the kind of the switch:
`:jump` of the value, which spoils the first derivatives of a flow through it, or `:kink`
of the slope, which spoils the derivatives of order 2 and higher. `OP_COPYSIGN` is apart
(see `record_switch!`), as are an equality test, which switches at a surface only when an
operand is an extremum, the reads and writes at a computed index, and a B-spline (see
`spline_kind`). The logical operations and `OP_IF_ELSE_ZERO` combine comparisons that are
counted already.
"""
const NONSMOOTH = Dict{Symbol,Symbol}(
    :OP_LT => :jump, :OP_LE => :jump, :OP_SIGN => :jump,
    :OP_FLOOR => :jump, :OP_CEIL => :jump, :OP_FMOD => :jump, :OP_REMAINDER => :jump,
    :OP_FABS => :kink, :OP_FMIN => :kink, :OP_FMAX => :kink, :OP_LOW => :jump, :OP_ATAN2 => :jump,
    :OP_NORM1 => :kink, :OP_NORMINF => :kink, :OP_MMIN => :kink, :OP_MMAX => :kink)

"One switching surface: the operation, its kind, and the inputs of the scanned function on which its operand depends."
const Switching = NamedTuple{(:op, :kind, :inputs),Tuple{Symbol,Symbol,BitSet}}

const NO_INPUTS = BitSet()

"The union of the sets `sets`, without a copy when they are one set."
function joined(sets)
    isempty(sets) && return NO_INPUTS
    first_set = first(sets)
    all(s -> s === first_set || s == first_set, sets) ? first_set : union(NO_INPUTS, sets...)
end

"""
What the scan knows of a value: the inputs of the scanned function on which it depends, and
its marks. `WHOLE` marks a value that is a whole number at each point: a truth, a floor, or a
sum of such values. Its jumps are counted where it is made, so an index that is `WHOLE` does
not count again. `EXTREMUM` marks the result of a maximum or a minimum. `DISABLED` marks a
value that depends on the inputs through a function whose options `is_diff_in` or
`is_diff_out` disable that derivative; an operation whose derivative is zero, such as a
comparison, drops the mark. `FLAT` marks a value whose derivative by the inputs is zero: a
truth, a floor, an operation on such values only, or an argument of a call that does not read
the elements of a matrix that depend on the inputs. A value has at most one of the marks
`DISABLED` and `FLAT`.
"""
const Known = @NamedTuple{inputs::BitSet, marks::UInt8}

const WHOLE, EXTREMUM, DISABLED, FLAT = 0x01, 0x02, 0x04, 0x08

const WHOLE_RESULTS = (:OP_LT, :OP_LE, :OP_EQ, :OP_NE, :OP_AND, :OP_OR, :OP_NOT, :OP_SIGN, :OP_FLOOR, :OP_CEIL, :OP_LOW, :OP_FIND)
const WHOLE_ARITHMETIC = (:OP_ADD, :OP_SUB, :OP_MUL, :OP_NEG, :OP_TWICE, :OP_SQ, :OP_FABS, :OP_FMIN, :OP_FMAX, :OP_MMIN, :OP_MMAX, :OP_IF_ELSE_ZERO)
const EXTREMA = (:OP_FMIN, :OP_FMAX, :OP_MMIN, :OP_MMAX, :OP_NORMINF)

whole(v::Known) = v.marks & WHOLE != 0
extremum(v::Known) = v.marks & EXTREMUM != 0
disabled(v::Known) = v.marks & DISABLED != 0
flat(v::Known) = isempty(v.inputs) || v.marks & FLAT != 0
"The mark `DISABLED` when one of the values `parts` has it."
disabled_mark(parts) = any(disabled, parts) ? DISABLED : 0x00
constant_value(values) = Known((NO_INPUTS, all(isinteger, values) ? WHOLE : 0x00))

"The value whose parts are `parts`, such as the nonzeros of a result."
joined_value(parts) = known(joined([p.inputs for p in parts]), (all(whole, parts) ? WHOLE : 0x00) | (any(extremum, parts) ? EXTREMUM : 0x00), parts)

"The value with the `inputs` and the `marks`, and with the mark `FLAT` or `DISABLED` that follows from `sources`, the values by which its derivative is not zero."
known(inputs, marks, sources) = Known((inputs, marks | (isempty(inputs) ? 0x00 : all(flat, sources) ? FLAT : disabled_mark(sources))))

"The places, among the `count` operands of the operation `op`, of those by which its derivative is zero: an element index, the condition of a selection, the sign operand of `copysign`."
flat_operands(op::Symbol, count::Integer) = op === :OP_IF_ELSE_ZERO ? (1:1) : op === :OP_COPYSIGN ? (2:2) : index_operands(op, count)

"The value of the operation `op` on `operands`."
function operation_value(op::Symbol, operands::Vector{Known})
    op in TRUTH_PRESERVING && return joined_value(operands)
    is_whole = op in WHOLE_RESULTS || (op in WHOLE_ARITHMETIC && all(whole, operands))
    sources = op in WHOLE_RESULTS ? Known[] : operands[setdiff(eachindex(operands), flat_operands(op, length(operands)))]
    known(joined([v.inputs for v in operands]), (is_whole ? WHOLE : 0x00) | (op in EXTREMA ? EXTREMUM : 0x00), sources)
end

"""
    spline_kind(data) -> :jump, :kink or nothing

The switch of the B-spline with the tables `data` (see `bspline_data`) at the knots inside its
grid. At a knot that occurs `m` times, a spline of degree `d` has `d - m` continuous
derivatives: the value jumps for `m > d`, and the slope for `m = d`. The ends of the grid do
not count.
"""
function spline_kind(data)
    is_zero_spline(data) && return nothing
    smoothness = map(1:data.n) do d
        knots, degree = data.knots[data.offsets[d]+1:data.offsets[d+1]], data.degrees[d]
        inside = filter(t -> knots[degree+1] < t < knots[end-degree], knots)
        isempty(inside) ? typemax(Int) : degree - maximum(t -> count(==(t), inside), inside)
    end
    least = minimum(smoothness)
    least < 0 ? :jump : least == 0 ? :kink : nothing
end

"""
    interpolant_kind(f) -> :jump, :kink or nothing

The switch of the interpolant `f` of the class `BSplineInterpolant` (see `spline_kind`). The C
code of one with the option `inline` has no table of knots. Its slope along one axis is then
compared at two points of each interval of the grid: a slope that is constant on each interval
and differs between two of them belongs to a spline of degree 1. The other coordinates are
those of the grid point where the slope of the table along the axis changes the most.
"""
function interpolant_kind(f::casadi.Function)
    source = c_source(f)
    c_call(source, "nd_boor_eval") === nothing || return spline_kind(bspline_data(source))
    bytes = serial_bytes(f)
    points, offsets = Float64.(serial_value(bytes, "Interpolant::grid")), Int.(serial_value(bytes, "Interpolant::offset"))
    grid = [points[offsets[d]+1:offsets[d+1]] for d in 1:length(offsets)-1]
    x = [MX.sym("x$i", casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
    slope = casadi.Function("slope", x, [Front.densify(casadi.jacobian(f(x...), x[1]))])
    # Values that are an argument are those of a function that is not linear on any axis.
    others = [casadi.DM(casadi.sparsity_in(f, i), casadi.DM([sin(0.7 * k^2) for k in 1:casadi.nnz_in(f, i)])) for i in 1:casadi.n_in(f)-1]
    # Without values in the table (they are an argument), any line serves.
    table = casadi.n_in(f) > 1 ? Float64[] : Float64.(serial_value(bytes, "Interpolant::values"))
    function line(d)
        n = length.(grid)
        (isempty(table) || n[d] < 3) && return [0.63 * first(g) + 0.37 * last(g) for g in grid]
        values = reshape(table, :, n...)
        slopes = diff(values; dims = d + 1) ./ reshape(diff(grid[d]), ntuple(k -> k == d + 1 ? n[d] - 1 : 1, length(n) + 1))
        place = argmax(abs.(diff(slopes; dims = d + 1)))
        [k == d ? grid[k][1] : grid[k][place[k+1]] for k in eachindex(grid)]
    end
    lines = [line(d) for d in eachindex(grid)]
    function along(d, t)
        point = copy(lines[d])
        point[d] = t
        J = slope(casadi.DM(repeat(point, casadi.nnz_in(f, 0) ÷ length(grid))), others...)
        Vector{Float64}(casadi.nonzeros(J[:, d]))
    end
    same(a, b, size) = LinearAlgebra.norm(a - b, Inf) <= 1e-9 * size
    has_kink = any(eachindex(grid)) do d
        g, slopes = grid[d], Vector{Float64}[]
        for k in 1:length(g)-1
            left, right = along(d, 0.75 * g[k] + 0.25 * g[k+1]), along(d, 0.25 * g[k] + 0.75 * g[k+1])
            same(left, right, max(LinearAlgebra.norm(left, Inf), LinearAlgebra.norm(right, Inf))) || return false
            push!(slopes, left)
        end
        size = maximum(s -> LinearAlgebra.norm(s, Inf), slopes)
        !all(s -> same(s, slopes[1], size), slopes)
    end
    has_kink ? :kink : nothing
end

"Add to `found` the switching surfaces of the operation `op` on `operands`."
function record_switch!(found::Vector{Switching}, op::Symbol, operands::Vector{Known})
    record(kind, inputs) = isempty(inputs) || push!(found, (op = op, kind = kind, inputs = inputs))
    if op === :OP_COPYSIGN
        # copysign(a, b) jumps where b changes its sign, and has a kink where a does.
        record(:jump, operands[2].inputs)
        record(:kink, operands[1].inputs)
    elseif haskey(NONSMOOTH, op)
        record(NONSMOOTH[op], joined([v.inputs for v in operands]))
    elseif op in (:OP_EQ, :OP_NE) && any(extremum, operands)
        # `x == max(x, y)` holds on one side of a surface. CasADi writes the derivative of `mmax` with it.
        record(:jump, joined([v.inputs for v in operands]))
    else
        for index in view(operands, index_operands(op, length(operands)))
            whole(index) || record(:jump, index.inputs)
        end
    end
    found
end

"""
    nonsmooth_findings(f::CasADiCodegen.Function; expand = true) -> Vector{Switching}

Return the switching surfaces in the graph of the SX or MX function `f`: for each, the
operation, its kind (see `NONSMOOTH`) and the set of the input places of `f`, from 1, on
which its operand depends. A function that `f` calls is scanned with the sets of its
arguments. An MX function is first expanded to scalar code when `expand` is true and
CasADi can expand it; else the scan reads its matrix nodes, and a set then holds the inputs
of the whole matrix. The index of a `Switch` is read in the matrix nodes in both cases, since
the expansion turns it into equality tests. The body of a Julia callback, an external function or a solver object
is not scanned: each of its results depends on all its arguments.
"""
function nonsmooth_findings(f::casadi.Function; expand::Bool = true)
    @requires casadi.is_a(f, "SXFunction") || casadi.is_a(f, "MXFunction") "function \"$(casadi.name(f))\" is not an SX or MX function"
    arguments = [Known((BitSet(i), 0x00)) for i in 1:casadi.n_in(f)]
    found = Switching[]
    expanded = expand && casadi.is_a(f, "MXFunction") ? scalar_function(f) : nothing
    scan_function!(found, expanded === nothing ? f : expanded, arguments, Dict{Any,Any}())
    if expanded !== nothing && any(g -> casadi.class_name(g) == "Switch", casadi.find_functions(f))
        nodes = Switching[]
        scan_function!(nodes, f, arguments, Dict{Any,Any}())
        append!(found, filter(s -> s.op === :Switch, nodes))
    end
    @ensures all(s -> issubset(s.inputs, 1:casadi.n_in(f)), found) "function \"$(casadi.name(f))\": a switching surface depends on an input that the function does not have"
    found
end

"""
    scalar_function(f) -> CasADiCodegen.Function or nothing

The expansion of the MX function `f` to an SX function, or `nothing` when CasADi cannot
expand it, or when the expansion still calls a function (an interpolant, for example),
whose body the scalar scan cannot read.
"""
function scalar_function(f::casadi.Function)
    g = try
        casadi.expand(f)
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    any(k -> casadi.instruction_id(g, k) == casadi.OP_CALL, 0:casadi.n_instructions(g)-1) ? nothing : g
end

"The operations whose result is a truth: a comparison or a logical operation."
const TRUTHS = (:OP_LT, :OP_LE, :OP_EQ, :OP_NE, :OP_AND, :OP_OR, :OP_NOT)

"""
    scan_function!(found, g, arguments, cache) -> Vector{Known}

Add to `found` the switching surfaces of a call of the function `g` with the values
`arguments`, one per argument, and return the value of each result. `cache` holds the result
of each pair of a function and its arguments, so that repeated calls are read once.

A value that depends on an input through a derivative that the options of `g` disable gets
the mark `DISABLED`.
"""
function scan_function!(found::Vector{Switching}, g::casadi.Function, arguments::Vector{Known}, cache::Dict{Any,Any})
    key = (casadi.__hash__(g), arguments)
    if haskey(cache, key)
        inner, results = cache[key]
        append!(found, inner)
        return results
    end
    marked(v, enabled) = enabled || flat(v) ? v : Known((v.inputs, v.marks | DISABLED))
    arguments = Known[marked(v, casadi.is_diff_in(g, i - 1)) for (i, v) in enumerate(arguments)]
    inner = Switching[]
    class = casadi.class_name(g)
    results = if casadi.is_a(g, "SXFunction")
        scan_scalar!(inner, g, arguments, cache)
    elseif casadi.is_a(g, "MXFunction")
        scan_matrix!(inner, g, arguments, cache)
    elseif class == "Switch"
        # The index selects a branch: a jump, unless the operation that gives it is counted. Each branch is scanned with the other arguments.
        index = arguments[1]
        whole(index) || isempty(index.inputs) || push!(inner, (op = :Switch, kind = :jump, inputs = index.inputs))
        info = casadi.info(g)
        branches = [b for b in [info["f"]; info["f_def"]] if b isa casadi.Function && !casadi.is_null(b)]
        outcomes = [scan_function!(inner, b, arguments[2:end], cache) for b in branches]
        map(1:casadi.n_out(g)) do j
            value = joined_value([o[j] for o in outcomes])
            known(joined([index.inputs, value.inputs]), value.marks & (WHOLE | EXTREMUM), [value])
        end
    elseif class in ("Map", "ThreadMap", "OmpMap")
        scan_function!(inner, casadi.info(g)["f"]::casadi.Function, arguments, cache)
    else
        # The derivative of a piecewise linear interpolant is constant on each piece.
        class in ("LinearInterpolant", "LinearInterpolantJac") && !isempty(arguments[1].inputs) &&
            push!(inner, (op = :LinearInterpolant, kind = class == "LinearInterpolant" ? :kink : :jump, inputs = arguments[1].inputs))
        if class in ("BSplineInterpolant", "BlazingSplineFunction") && !isempty(arguments[1].inputs)
            kind = class == "BSplineInterpolant" ? interpolant_kind(g) : blazing_spline_kind(g)
            kind === nothing || push!(inner, (op = Symbol(class), kind = kind, inputs = arguments[1].inputs))
        end
        arguments = Known[marked(v, !hidden) for (v, hidden) in zip(arguments, hidden_derivatives(g))]
        fill(known(joined([v.inputs for v in arguments]), 0x00, arguments), casadi.n_out(g))
    end
    results = Known[marked(v, casadi.is_diff_out(g, j - 1)) for (j, v) in enumerate(results)]
    cache[key] = (inner, results)
    append!(found, inner)
    results
end

"""
    hidden_derivatives(g) -> Vector{Bool}

For each argument of `g`, whether the options of a function inside `g` disable derivatives of
its results by that argument. `g` is a function without instructions, such as a rootfinder, an
integrator or an optimization solver. The function that defines the problem has the names of the arguments of
`g`, except for the unknown or the state, on which all arguments act, and the time of an
integrator, which is not an argument.
"""
function hidden_derivatives(g::casadi.Function)
    hidden = fill(false, casadi.n_in(g))
    any(has_disabled, casadi.find_functions(g)) || return hidden
    names = [casadi.name_in(g, i) for i in 0:casadi.n_in(g)-1]
    parts = try
        casadi.Function[casadi.oracle(g)]
    catch err
        err isa InterruptException && rethrow()
        return fill!(hidden, true)      # not a solver object: nothing says which argument the function inside takes
    end
    "transition" in casadi.get_function(g) && push!(parts, casadi.get_function(g, "transition"))
    for part in parts, i in 0:casadi.n_in(part)-1
        name = casadi.name_in(part, i)
        name in ("t", "index") && "adj_xf" in names && continue
        any(disabled_results(part, i)) || continue
        place = findfirst(==(name), names)
        place === nothing ? fill!(hidden, true) : (hidden[place] = true)
    end
    hidden
end

"Scan the instructions of the SX function `g` (see `scan_function!`)."
function scan_scalar!(found::Vector{Switching}, g::casadi.Function, arguments::Vector{Known}, cache::Dict{Any,Any})
    names = op_names()
    work = fill(constant_value(()), casadi.sz_w(g))
    results = [Known[] for _ in 1:casadi.n_out(g)]
    nodes = nothing
    for k in 0:casadi.n_instructions(g)-1
        # Loop invariant: each slot of `work` written so far holds what is known of its value.
        op = names[casadi.instruction_id(g, k)]
        i, o = casadi.instruction_input(g, k), casadi.instruction_output(g, k)
        if op === :OP_INPUT
            work[o[1]+1] = arguments[i[1]+1]
        elseif op === :OP_CONST
            work[o[1]+1] = constant_value(casadi.instruction_constant(g, k))
        elseif op === :OP_OUTPUT
            push!(results[o[1]+1], work[i[1]+1])
        elseif op === :OP_CALL
            nodes === nothing && (nodes = casadi.instructions_sx(g))
            callee = casadi.which_function(nodes[k+1])
            # The instruction lists the nonzeros of the arguments one after the other, and those of the results.
            called = scan_function!(found, callee, [joined_value(work[i[r].+1]) for r in nonzero_ranges(casadi.nnz_in, callee, casadi.n_in(callee))], cache)
            for (value, r) in zip(called, nonzero_ranges(casadi.nnz_out, callee, casadi.n_out(callee)))
                foreach(s -> s >= 0 && (work[s+1] = value), o[r])
            end
        else
            operands = Known[work[s+1] for s in i if s >= 0]
            record_switch!(found, op, operands)
            value = operation_value(op, operands)
            foreach(s -> s >= 0 && (work[s+1] = value), o)
        end
    end
    map(joined_value, results)
end

"The ranges of the nonzeros of each of the `n` arguments or results of `g` in one list, with `count` the function `nnz_in` or `nnz_out`."
function nonzero_ranges(count, g::casadi.Function, n::Integer)
    stops = cumsum(Int[count(g, j) for j in 0:n-1])
    [(j == 1 ? 1 : stops[j-1] + 1):stops[j] for j in 1:n]
end

"Whether an element of the expression `e` in the graph of `g` depends on an argument of `g` that has inputs in `arguments`."
reads_input(e::MX, g::casadi.Function, arguments::Vector{Known}) =
    any(((x, v),) -> !isempty(v.inputs) && casadi.depends_on(e, x), zip(casadi.mx_in(g), arguments))

"Scan the instructions of the MX function `g`, one value per matrix (see `scan_function!`)."
function scan_matrix!(found::Vector{Switching}, g::casadi.Function, arguments::Vector{Known}, cache::Dict{Any,Any})
    names = op_names()
    work = Dict{Int,Known}()
    unknown = Known((NO_INPUTS, 0x00))
    results = [Known[] for _ in 1:casadi.n_out(g)]
    for k in 0:casadi.n_instructions(g)-1
        # Loop invariant: each slot of `work` written so far holds what is known of its matrix.
        op = names[casadi.instruction_id(g, k)]
        i, o = casadi.instruction_input(g, k), casadi.instruction_output(g, k)
        if op === :OP_OUTPUT
            push!(results[o[1]+1], work[i[1]])
        elseif op === :OP_INPUT
            work[o[1]] = arguments[Int(casadi.info(casadi.instruction_MX(g, k))["ind"])+1]
        elseif op === :OP_CONST
            work[o[1]] = constant_value(casadi.nonzeros(casadi.to_DM(casadi.instruction_MX(g, k))))
        else
            operands = Known[get(work, s, unknown) for s in i]
            if op === :OP_CALL
                node = casadi.instruction_MX(g, k)
                callee = casadi.which_function(node)
                if length(operands) == casadi.n_in(callee)
                    # Only a function that disables a derivative needs the elements that an argument reads.
                    disables = get!(() -> any(has_disabled, (callee, casadi.find_functions(callee)...)), cache, (:disables, casadi.__hash__(callee)))
                    for (j, v) in enumerate(operands)
                        !disables || flat(v) || disabled(v) || reads_input(casadi.dep(node, j - 1), g, arguments) ||
                            (operands[j] = Known((v.inputs, v.marks | FLAT)))
                    end
                end
                called = length(operands) == casadi.n_in(callee) ? scan_function!(found, callee, operands, cache) :
                         fill(known(joined([v.inputs for v in operands]), 0x00, operands), length(o))
                foreach(((j, s),) -> s >= 0 && (work[s] = called[j]), enumerate(o))
            else
                if op === :OP_BSPLINE && !isempty(operands[1].inputs)
                    kind = spline_kind(bspline_data(node_source(casadi.instruction_MX(g, k), i)))
                    kind === nothing || push!(found, (op = op, kind = kind, inputs = operands[1].inputs))
                end
                record_switch!(found, op, operands)
                value = operation_value(op, operands)
                foreach(s -> s >= 0 && (work[s] = value), o)
            end
        end
    end
    map(joined_value, results)
end

"The places from 1 of the inputs `inputs` of `f`: all with `nothing`, else given by place or by name, one or a collection."
function input_places(f::casadi.Function, inputs)
    n = casadi.n_in(f)
    inputs === nothing && return collect(1:n)
    names = [casadi.name_in(f, i) for i in 0:n-1]
    map(inputs isa Union{AbstractString,Symbol,Integer} ? [inputs] : collect(inputs)) do input
        if input isa Union{AbstractString,Symbol}
            place = findfirst(==(String(input)), names)
            @requires place !== nothing "function \"$(casadi.name(f))\" has no input \"$input\"; its inputs are $(join(repr.(names), ", "))"
            place
        else
            @requires input isa Integer && 1 <= input <= n "function \"$(casadi.name(f))\" has $n inputs; the input $(repr(input)) is not one of them"
            Int(input)
        end
    end
end

"""
    nonsmooth_operations(f; inputs = nothing, expand = true) -> Vector{Pair{Symbol,Int}}

Count the switching surfaces in the CasADi function `f` whose operand depends on `inputs`,
by operation. Return the pairs `operation => count`, the most frequent first. An operation
is CasADi's operation code, such as `:OP_SIGN`, or the class of a called function.

A switching surface is an operation whose derivative CasADi takes branch by branch, at a
jump of the value or a kink of the slope.

!!! details "Which operations count as switching surfaces"
    - a jump of the value: `<` and `>` (both `:OP_LT`), `<=` and `>=` (`:OP_LE`), `sign`,
      `floor`, `ceil`, `fmod`, `remainder`, the sign operand of `copysign` (`:OP_COPYSIGN`),
      CasADi's `low`, the index of `conditional` (`:Switch`), the index of an element
      (`:OP_GETNONZEROS_PARAM`), an equality test on a maximum or a minimum, `atan2` on the
      negative half of the axis of its second operand (`:OP_ATAN2`), the derivative of a
      `linear` interpolant (`:LinearInterpolant`), and a B-spline of degree 0, such as the
      derivative of one of degree 1 (`:OP_BSPLINE`);
    - a kink of the slope: `abs` (`:OP_FABS`), `fmin`, `fmax`, the magnitude operand of
      `copysign`, the MX `norm_1`, `norm_inf`, `mmin` and `mmax`, a `linear`
      interpolant (`:LinearInterpolant`), and a B-spline of degree 1 (`:OP_BSPLINE`, or
      `:BSplineInterpolant` for an interpolant, `:BlazingSplineFunction` for a `blazing_spline`).

    A knot inside the grid that occurs `m` times makes a kink of a B-spline of degree `m` and
    a jump of one of a smaller degree. The ends of the grid are not counted.

    Other equality tests and logical operations are not counted. An `if_else`, a
    `conditional` or an element index that is a comparison or a `floor` counts once, there.

The integrators warn about
a surface whose operand depends on the state, or on the time and a parameter together (see
[Get correct derivatives from a model with switches](@ref discontinuities)).

`inputs` is `nothing` for all inputs, an input place from 1 or an input name, or a
collection of them. With `expand = true` an MX function is first expanded to scalar code
when CasADi can expand it; otherwise a matrix counts as depending on every input of any of
its elements. The bodies of Julia callbacks and external functions are not scanned.

Throws `ArgumentError` for an input that `f` does not have.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x = SX.sym("x", 2);

julia> p = SX.sym("p");

julia> r = sign(x[1]) + min(p, 2) * x[2];

julia> f = CasadiFunction("f", [x, p], [r], ["x", "p"], ["r"]);

julia> CasADiCodegen.nonsmooth_operations(f; inputs = ["x"])
1-element Vector{Pair{Symbol, Int64}}:
 :OP_SIGN => 1
```
"""
function nonsmooth_operations(f::casadi.Function; inputs = nothing, expand::Bool = true)
    places = input_places(f, inputs)
    counts = Dict{Symbol,Int}()
    for s in nonsmooth_findings(f; expand)
        any(in(places), s.inputs) && (counts[s.op] = get(counts, s.op, 0) + 1)
    end
    sort!(collect(counts); by = entry -> (-entry.second, entry.first))
end

"""
    with_outputs(f, places) -> CasADiCodegen.Function

An MX function with the inputs of `f` whose results are the results `places` of `f`, from
0, with their names.
"""
function with_outputs(f::casadi.Function, places)
    inputs = MX[MX.sym(casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
    results = as_list(casadi.call(f, inputs, false, false))
    Front.Function(casadi.name(f), inputs, results[collect(places).+1], [casadi.name_in(f, i) for i in 0:casadi.n_in(f)-1], [casadi.name_out(f, o) for o in places])
end

const NONSMOOTH_SETTINGS = (:warn, :error, :ignore)

check_setting(label, nonsmooth) =
    @requires nonsmooth in NONSMOOTH_SETTINGS "$label: nonsmooth must be :warn, :error or :ignore; got $(repr(nonsmooth))"

plural(n, word) = n == 1 ? "1 $word" : "$n $(word)s"

"The text of the switching surfaces `kept` of one result, by operation: \"OP_LT: 1 jump, OP_FABS: 2 kinks\"."
function surface_counts(kept)
    ops = unique(s.op for s in kept)
    join(map(ops) do op
        jumps, kinks = count(s -> s.op === op && s.kind === :jump, kept), count(s -> s.op === op && s.kind === :kink, kept)
        "$op: " * join([plural(n, w) for (n, w) in ((jumps, "jump"), (kinks, "kink")) if n > 0], " and ")
    end, ", ")
end

"The remedies that the warning of an integrator of this package names."
const JULIA_REMEDY = "Give the switch with the keyword `modes`, smooth it with `CasADiCodegen.smoothed`, or pass `nonsmooth = :ignore`."

"""
    check_nonsmooth(label, f, states, times, parameters; nonsmooth, exclude = Int[], remedy = JULIA_REMEDY)

Warn, or throw `ArgumentError`, when a result of `f`, the right side of the integrator
`label`, switches on the state. `states`, `times` and `parameters` are input places of `f`
from 1. A switching surface counts when its operand depends on a state, or on both the
time and a parameter; a surface at a fixed time does not move. The places in `exclude` do
not count. `nonsmooth` is `:warn`, `:error` or `:ignore`, which does not scan.
"""
function check_nonsmooth(label::AbstractString, f::casadi.Function, states, times, parameters; nonsmooth::Symbol,
                         exclude = Int[], remedy::AbstractString = JULIA_REMEDY)
    check_setting(label, nonsmooth)
    nonsmooth === :ignore && return nothing
    moves(inputs) = (s = setdiff(inputs, exclude); any(in(states), s) || (any(in(times), s) && any(in(parameters), s)))
    parts, total, any_jump, any_kink, on_state = String[], 0, false, false, false
    for o in 0:casadi.n_out(f)-1
        casadi.nnz_out(f, o) == 0 && continue
        kept = filter(s -> moves(s.inputs), nonsmooth_findings(casadi.n_out(f) == 1 ? f : with_outputs(f, [o])))
        isempty(kept) && continue
        total += length(kept)
        any_jump |= any(s -> s.kind === :jump, kept)
        any_kink |= any(s -> s.kind === :kink, kept)
        on_state |= any(s -> any(in(states), setdiff(s.inputs, exclude)), kept)
        push!(parts, "\"$(casadi.name_out(f, o))\" at $(plural(length(kept), "surface")) ($(surface_counts(kept)))")
    end
    total == 0 && return nothing
    consequence = any_jump ?
        "Values are right, but derivatives by the initial state and the parameters miss the jump of the state transition matrix at the switching time" *
        (any_kink ? " (at a kink, only derivatives of order 2 and higher)." : ".") :
        "Values and first derivatives are right, but derivatives of order 2 and higher by the initial state and the parameters miss the terms of the switching time."
    message = "$label switches on $(on_state ? "the state" : "the time and the parameters"): $(join(parts, "; ")). $consequence $remedy " *
              "A switch whose branches agree at the surface, such as the guard of a removable singularity or `sin(atan2(y, x))`, is reported too."
    nonsmooth === :error && throw(ArgumentError(message))
    @warn message
    nothing
end

"""
    check_model(name, dae, nonsmooth; modes = nothing)

Run `check_nonsmooth` on the model dictionary `dae` of an integrator of this package: the
right side `"ode"` and the integrands `"quad"` as functions of the state, the parameters
and the time. `modes` is `nothing`, or the column of modes of a switched model (see
`mode_integrator`), on which a switch does not count.
"""
function check_model(name::AbstractString, dae, nonsmooth::Symbol; modes = nothing)
    label = "integrator \"$name\""
    check_setting(label, nonsmooth)
    nonsmooth === :ignore && return nothing
    keys_in = filter(key -> haskey(dae, key), ["x", "p", "t"])
    outputs = filter(key -> haskey(dae, key), ["ode", "quad"])
    symbols = typeof(dae["x"])[dae[key] for key in keys_in]
    modes === nothing || push!(symbols, modes)
    f = Front.Function("rhs", symbols, [Front.densify(dae[key]) for key in outputs], modes === nothing ? keys_in : [keys_in; "modes"], outputs)
    place(key) = findall(==(key), keys_in)
    check_nonsmooth(label, f, place("x"), place("t"), place("p"); nonsmooth, exclude = modes === nothing ? Int[] : [length(symbols)])
end

"The remedies that the warning of a replaced integrator of CasADi names."
const REPLACED_REMEDY = "Write the switch as an event function (\"zero\" and \"transition\"), smooth it with `CasADiCodegen.smoothed`, or pass `nonsmooth = :ignore` to `CasADiCodegen.Solvers`."

"""
    check_casadi_model(label, dae::CasADiCodegen.Function; nonsmooth, remedy)

Run `check_nonsmooth` on the DAE function `dae` of an integrator of CasADi, whose inputs
are named `"t"`, `"x"`, `"z"`, `"p"` and `"u"`, and whose results `"ode"`, `"alg"` and
`"quad"` are scanned.
"""
function check_casadi_model(label::AbstractString, dae::casadi.Function; nonsmooth::Symbol, remedy::AbstractString)
    check_setting(label, nonsmooth)
    nonsmooth === :ignore && return nothing
    names_in = [casadi.name_in(dae, i) for i in 0:casadi.n_in(dae)-1]
    place(keys...) = findall(in(keys), names_in)
    outputs = [o for o in 0:casadi.n_out(dae)-1 if casadi.name_out(dae, o) in ("ode", "alg", "quad")]
    check_nonsmooth(label, with_outputs(dae, outputs), place("x", "z"), place("t"), place("p", "u"); nonsmooth, remedy)
end
