const DEFAULT_CHUNK_SIZE = 1000

"A scalar function of at most this number of instructions is one function by default."
const UNSPLIT_LIMIT = 50_000

unique_key(name) = gensym(string(name))

"""
    runtime_generated(ex) -> RuntimeGeneratedFunction

Return the function with the expression `ex`. RuntimeGeneratedFunctions.jl finds a body
again by its content, in which two closures over equal values are equal. A body that holds
an object with fields, such as a closure, thus gets a symbol of its own, so that a later
function does not call the object of an earlier one.
"""
function runtime_generated(ex::Expr)
    holds_object(ex) && pushfirst!(ex.args[2].args, QuoteNode(gensym(:body)))
    RuntimeGeneratedFunction(@__MODULE__, CONTEXT[], ex)
end

"Does an expression hold an object other than code, a constant table and a function without fields?"
holds_object(ex::Expr) = any(holds_object, ex.args)
holds_object(::Union{Symbol,Number,String,QuoteNode,GlobalRef,LineNumberNode,Module,Type,Nothing,
                     Vector{<:Number},Helpers.PatternCheck}) = false
holds_object(x) = !Base.issingletontype(typeof(x))

"A scalar function of at most this number of instructions, in one piece, has its calls by `build_inplace` compiled inline."
const INLINE_LIMIT = 256

"""
    Split(chunk_size, split_above)

The keywords `chunk_size` and `split_above` of `build_function`. Each is a number of
instructions, or `nothing` for its default.
"""
struct Split
    chunk_size::Union{Nothing,Int}
    split_above::Union{Nothing,Int}
    function Split(chunk_size, split_above)
        @requires chunk_size === nothing || chunk_size >= 1 "chunk_size must be at least 1"
        @requires split_above === nothing || split_above >= 0 "split_above must not be negative"
        new(chunk_size, split_above)
    end
end

"How to split a function: a `Split`, or the keyword `chunk_size` alone."
const ChunkSize = Union{Nothing,Integer,Split}

"""
    chunk_size_for(n, chunk_size; limit = UNSPLIT_LIMIT) -> Integer

Return the chunk size for a function of `n` instructions: one chunk when `n` is at most
`split_above`, and `chunk_size` otherwise.

`chunk_size` defaults to `DEFAULT_CHUNK_SIZE`. `split_above` defaults to `chunk_size` when
that is given, and to `limit` otherwise.
"""
function chunk_size_for(n::Integer, split::Split; limit::Integer = UNSPLIT_LIMIT)
    above = something(split.split_above, split.chunk_size, limit)
    n <= above ? max(n, 1) : something(split.chunk_size, DEFAULT_CHUNK_SIZE)
end
chunk_size_for(n::Integer, chunk_size::Union{Nothing,Integer}; kwargs...) =
    chunk_size_for(n, Split(chunk_size, nothing); kwargs...)

"The number of sub-functions of scalar code: 0 when the algorithm is one function."
function chunk_count(alg::Algorithm, chunk_size::ChunkSize)
    n = length(alg.instructions)
    count = length(chunk_ranges(n, chunk_size_for(n, chunk_size)))
    count <= 1 ? 0 : count
end

function chunk_ranges(n::Integer, chunk_size::Integer)
    @requires chunk_size >= 1 "chunk_size must be at least 1"
    [lo:min(lo + chunk_size - 1, n) for lo in 1:chunk_size:n]
end

"Work slots that an instruction reads, and the slot that it writes (0 for none)."
function slots(ins::Instruction)
    if ins.op === :OP_INPUT || ins.op === :OP_CONST
        ((), ins.out)
    elseif ins.op === :OP_OUTPUT
        ((ins.a,), 0)
    elseif OPERATIONS[ins.op].arity == 1
        ((ins.a,), ins.out)
    else
        ((ins.a, ins.b), ins.out)
    end
end

"""
    liveness(alg, ranges) -> (live_in, live_out)

Return, for each chunk, the work slots that it loads from the shared work vector and those
that it stores to it. `live_in[c]` lists the slots that chunk `c` reads before it writes
them. `live_out[c]` lists the slots that chunk `c` writes and that a later chunk has in its
`live_in`. The list is conservative: it can hold a slot that another chunk writes again first.
"""
function liveness(alg::Algorithm, ranges)
    live_in = Vector{Vector{Int}}(undef, length(ranges))
    written = Vector{Vector{Int}}(undef, length(ranges))
    for (c, range) in enumerate(ranges)
        reads, writes = Int[], BitSet()
        for k in range
            ins_reads, ins_write = slots(alg.instructions[k])
            for s in ins_reads
                s in writes || s in reads || push!(reads, s)
            end
            ins_write == 0 || push!(writes, ins_write)
        end
        live_in[c] = sort!(reads)
        written[c] = collect(writes)
    end
    live_out = Vector{Vector{Int}}(undef, length(ranges))
    needed_later = BitSet()
    for c in length(ranges):-1:1
        # Loop invariant: `needed_later` holds every slot in `live_in` of chunks c+1:end.
        live_out[c] = [s for s in written[c] if s in needed_later]
        union!(needed_later, live_in[c])
    end
    live_in, live_out
end

"""
    chunk_statements(alg, range, live_in, live_out, ref; load, store, slot, prefix) -> Vector{Any}

Return the Julia statements for the instructions in `range`. They use the variables `res`,
`arg` and, when `live_in` or `live_out` is not empty, `w`. Each value gets a fresh variable,
and a constant is a literal where it is used.

- `ref(owner, name)`: the expression that names a library function.
- `load(i, k)`: the expression that reads nonzero `k` of input `i`.
- `store(j, k, value)`: the statement that writes nonzero `k` of output `j`, or `nothing`
  when the caller keeps the value itself.
- `slot(s)`: the place of work slot `s` in `w`.
- `prefix`: the start of each variable name.
"""
function chunk_statements(alg::Algorithm, range, live_in, live_out, ref;
                          load = (i, k) -> :(arg[$i][$k]),
                          store = (j, k, value) -> :(res[$j][$k] = $value),
                          slot = identity, prefix = Symbol(""))
    current = Vector{Any}(nothing, alg.nwork)   # slot => variable name or literal
    statements = Any[]
    for s in live_in
        current[s] = Symbol(prefix, :l, s)
        push!(statements, :($(current[s]) = w[$(slot(s))]))
    end
    for k in range
        ins = alg.instructions[k]
        op = ins.op
        if op === :OP_CONST
            current[ins.out] = ins.constant
        elseif op === :OP_OUTPUT
            statement = store(ins.out, ins.b, current[ins.a])
            statement === nothing || push!(statements, statement)
        else
            value = if op === :OP_INPUT
                load(ins.a, ins.b)
            elseif OPERATIONS[op].arity == 1
                OPERATIONS[op].build(ref, current[ins.a])
            else
                OPERATIONS[op].build(ref, current[ins.a], current[ins.b])
            end
            current[ins.out] = Symbol(prefix, :v, k)
            push!(statements, :($(current[ins.out]) = $value))
        end
    end
    for s in live_out
        push!(statements, :(w[$(slot(s))] = $(current[s])))
    end
    statements
end

inbounds_block(statements) =
    Expr(:macrocall, Symbol("@inbounds"), nothing, Expr(:block, statements...))

"Statements that check the shape of `res` and `arg` in generated code."
function io_checks(alg, ref)
    label = alg.name
    fail(parts...) = :($(ref(:Helpers, :shape_error))($(parts...)))
    checks = Any[
        :(length(arg) == $(length(alg.nnz_in)) ||
          $(fail("$label: expected $(length(alg.nnz_in)) arguments, got ", :(length(arg))))),
        :(length(res) == $(length(alg.nnz_out)) ||
          $(fail("$label: expected $(length(alg.nnz_out)) results, got ", :(length(res))))),
    ]
    for (i, n) in enumerate(alg.nnz_in)
        push!(checks, :(length(arg[$i]) >= $n ||
            $(fail("$label: argument $i ($(alg.names_in[i])) needs $n nonzeros, got ", :(length(arg[$i]))))))
    end
    for (i, n) in enumerate(alg.nnz_out)
        push!(checks, :(length(res[$i]) >= $n ||
            $(fail("$label: result $i ($(alg.names_out[i])) needs $n nonzeros, got ", :(length(res[$i]))))))
    end
    checks
end

"""
    work_vector(ref, key, n) -> Expr

Return the statement that binds `w` to the work vector of `n` elements. The vector belongs
to the current task and to `key`, a symbol for this function only, so a call does not
allocate it. A function that calls itself through a callback would use one vector twice,
which is not supported.
"""
work_vector(ref, key::Symbol, n::Integer) =
    :(w = $(ref(:Helpers, :workspace))(Val{$(QuoteNode(key))}, promote_type(Float64, map(eltype, arg)...), $n))

"""
    work_layout(alg) -> (offset_in, offset_out, total)

Return the layout of the work vector of split code. The nonzeros of each input and of each
output follow the `nwork` work slots, so a sub-function needs the work vector only. Nonzero
`k` of input `i` is element `offset_in[i] + k`. `total` is the length of the vector.
"""
function work_layout(alg::Algorithm)
    sizes = [alg.nnz_in; alg.nnz_out]
    offsets = alg.nwork .+ cumsum(sizes) .- sizes
    offsets[1:length(alg.nnz_in)], offsets[length(alg.nnz_in)+1:end], alg.nwork + sum(sizes)
end

"""
    split_statements(alg, chunk_size, ref; base = 0) -> Vector{Vector{Any}}

One statement list per sub-function of split code, over the work vector `w`
only, in the layout of `work_layout` after `w[base]`; no list when the
algorithm fits in one chunk.
"""
function split_statements(alg::Algorithm, chunk_size::ChunkSize, ref; base::Integer = 0)
    n = length(alg.instructions)
    ranges = chunk_ranges(n, chunk_size_for(n, chunk_size))
    length(ranges) <= 1 && return Vector{Any}[]
    offset_in, offset_out, _ = work_layout(alg)
    live_in, live_out = liveness(alg, ranges)
    Vector{Any}[chunk_statements(alg, ranges[c], live_in[c], live_out[c], ref;
                      load = (i, k) -> :(w[$(base + offset_in[i] + k)]),
                      store = (j, k, value) -> :(w[$(base + offset_out[j] + k)] = $value),
                      slot = s -> base + s)
     for c in eachindex(ranges)]
end

whole_statements(alg::Algorithm, ref; kwargs...) =
    chunk_statements(alg, eachindex(alg.instructions), Int[], Int[], ref; kwargs...)

"The number of nonzeros from which matrix code writes a result to `res` without the frame (see `framed_body`)."
const DIRECT_RESULT = 64

"""
    framed_body(alg, frame, ref, key; place_in, place_out, results = true) -> Vector{Any}

Return the statements that run code which works in the work vector. `frame` is
`((offset_in, offset_out, total), statements)`: the layout of `work_layout` and the
statements over `w`. The result binds `w`, copies the nonzeros of each array of `arg` into
it, runs the statements and, with `results`, copies the nonzeros of each result to `res`.
A layout `(offset_in, offset_out, total, true)` of matrix code (see `emission`) has
statements that read argument `i` as the vector `input_name(i)` of its nonzeros and write
a result `j` of `DIRECT_RESULT` nonzeros or more to `output_name(j)`. The first is bound to
`arg[i]` itself where nonzero `k` is element `k`, without a copy, and the second to
`res[j]` itself under the same condition when the result shares no memory with an
argument; otherwise to its frame, which the stores copy.

`place_in(i)` is the expression for the position in `arg[i]` of nonzero `k`, and
`place_out(j)` is that in `res[j]`. Both are `k` by default.
"""
function framed_body(alg, frame, ref, key; place_in = i -> :k, place_out = j -> :k, results::Bool = true)
    layout, statements = frame
    offset_in, offset_out, total = layout
    direct = length(layout) > 3 && layout[4]::Bool
    loop(n, statement) = :(for k in 1:$n; $statement; end)
    loads, names = Any[], Any[]
    for (i, n) in enumerate(alg.nnz_in)
        if direct && (n == 0 || place_in(i) === :k)
            push!(names, :($(input_name(i)) = arg[$i]))
        elseif n > 0
            push!(loads, loop(n, :(w[$(offset_in[i]) + k] = arg[$i][$(place_in(i))])))
            direct && push!(names, :($(input_name(i)) = view(w, $(offset_in[i] + 1):$(offset_in[i] + n))))
        end
    end
    store(j, n) = loop(n, :(res[$j][$(place_out(j))] = w[$(offset_out[j]) + k]))
    frame_view(j, n) = :(view(w, $(offset_out[j] + 1):$(offset_out[j] + n)))
    # With `direct`, the statements write result `j` to `output_name(j)`: the array of `res`
    # itself when it takes the nonzeros in order and has `DIRECT_RESULT` of them or more,
    # else the frame, which the stores copy. A result never shares memory with an argument
    # (`aliasing_check`).
    straight = [direct && results && n >= DIRECT_RESULT && place_out(j) === :k for (j, n) in enumerate(alg.nnz_out)]
    for (j, n) in enumerate(alg.nnz_out)
        (direct && n >= DIRECT_RESULT) || continue
        push!(names, :($(output_name(j)) = $(straight[j] ? :(view(res[$j], 1:$n)) : frame_view(j, n))))
    end
    stores = !results ? Any[] : Any[store(j, n) for (j, n) in enumerate(alg.nnz_out) if n > 0 && !straight[j]]
    Any[work_vector(ref, key, total), inbounds_block(Any[loads..., names..., statements..., stores...])]
end

"""
    scalar_frame(alg, calls) -> frame or nothing

Return the frame of scalar code for `framed_body`: `nothing` when `calls` is empty, because
one function needs no work vector, and otherwise the calls of the sub-functions that `calls`
names. A sub-function takes the work vector only, because a call between runtime generated
functions can allocate memory for a tuple of arrays.
"""
scalar_frame(alg::Algorithm, calls) = isempty(calls) ? nothing : (work_layout(alg), Any[:($c(w)) for c in calls])

named_frame(alg::Algorithm, name::Symbol, chunk_size::ChunkSize, ref; julia = identity) =
    scalar_frame(alg, [chunk_name(name, c) for c in 1:chunk_count(alg, chunk_size)])

"The sub-functions of split code as runtime generated functions `(w) -> nothing`; none when the algorithm is one chunk."
function runtime_frame(alg::Algorithm, chunk_size::ChunkSize, ref)
    generate(ex) = RuntimeGeneratedFunctions.drop_expr(runtime_generated(ex))
    scalar_frame(alg, Any[generate(chunk_function(:((w,)), statements)) for statements in split_statements(alg, chunk_size, ref)])
end

"""
    entry_function(alg, signature, frame, ref, key) -> Expr

The function `signature(res, arg)` on vectors of nonzeros: shape checks, then
all statements of scalar code without a frame, or the statements of
`framed_body`; `key` is that of `work_vector`.
"""
function entry_function(alg, signature, frame, ref, key)
    body = frame === nothing ? Any[inbounds_block(whole_statements(alg, ref))] : framed_body(alg, frame, ref, key)
    Expr(:function, signature, Expr(:block, io_checks(alg, ref)..., axes_check(alg, ref; results = true)..., aliasing_check(alg, ref)..., float_arguments(alg, ref)..., body..., :(return res)))
end

"The names of Base that the code `ex` uses are added to `names`."
base_names!(names::Set{Symbol}, ex) = names
base_names!(names::Set{Symbol}, s::Symbol) = isdefined(Base, s) ? push!(names, s) : names
base_names!(names::Set{Symbol}, ex::Expr) = foldl(base_names!, ex.head === :function ? ex.args[2:end] : ex.args; init = names)

"""
    defined_names!(names, ex) -> names

Add to `names` the functions, constants and types that the top-level code `ex` defines.
"""
defined_names!(names::Set{Symbol}, ex) = names
function defined_names!(names::Set{Symbol}, ex::Expr)
    ex.head in (:block, :toplevel, :macrocall, :const) && return foldl(defined_names!, ex.args; init = names)
    ex.head in (:function, :(=), :struct) || return names
    target = ex.args[ex.head === :struct ? 2 : 1]
    while target isa Expr && target.head in (:where, :call, :curly, :(<:), :(::))
        target = target.args[1]
    end
    target isa Symbol && push!(names, target)
    names
end

"""
    check_names(alg, defined, definitions, others = ())

Refuse a name of `defined`, the names that the code defines for the user, which the code
of `definitions` takes from Base or which `others` holds, and the name of an exported type of
Base for a function, which would be a new constructor of that type.
"""
function check_names(alg, defined::NamedTuple, definitions, others = ())
    used = union!(foldl(base_names!, definitions; init = Set{Symbol}()), others)
    for (kind, name) in pairs(defined)
        keyword = kind === :module_name ? "module_name" : "name"
        @requires !(name in used) "$(alg.name): the generated code needs the name `$name` itself; pass another `$keyword`"
        @requires kind === :module_name || !(Base.isexported(Base, name) && getfield(Base, name) isa Type) "$(alg.name): `$name` is a type of Julia; pass another `$keyword`"
    end
end

chunk_function(signature, statements) =
    Expr(:function, signature, Expr(:block, inbounds_block(statements), :(return nothing)))

chunk_name(name::Symbol, c::Int) = Symbol(name, :_chunk, c)

"""
    function_definitions(alg, name, chunk_size, ref) -> Vector{Expr}

Named function definitions that implement the algorithm: the entry point
`name(res, arg)` last, preceded by the functions `(w)` that it calls: one per
chunk of scalar code that needs more than one chunk, and those of matrix code.
With `entry = false` the entry point is left out.
`key(name)` gives the key of `work_vector`.
"""
function function_definitions(alg::Algorithm, name::Symbol, chunk_size::ChunkSize, ref; key = identity, julia = identity, entry::Bool = true)
    @requires Base.isidentifier(name) "\"$name\" is not a valid function name"
    definitions = Expr[chunk_function(:($(chunk_name(name, c))(w)), statements)
                       for (c, statements) in enumerate(split_statements(alg, chunk_size, ref))]
    entry && push!(definitions, entry_function(alg, :($name(res, arg)), named_frame(alg, name, chunk_size, ref), ref, key(name)))
    definitions
end

"""
    runtime_function(alg, chunk_size, ref) -> RuntimeGeneratedFunction

One runtime generated function `(res, arg) -> res`, which holds the functions
that it calls in its body.
"""
runtime_function(alg, chunk_size::ChunkSize, ref) =
    RuntimeGeneratedFunctions.drop_expr(runtime_generated(
        entry_function(alg, :((res, arg)), runtime_frame(alg, chunk_size, ref), ref, unique_key(alg.name))))

function_name(alg) = alg.name
function_name(f::casadi.Function) = casadi.name(f)
default_name(f) = Symbol(function_name(f), "!")

"""
    algorithm(f; expand = true, solvers = nothing) -> Algorithm, StagedAlgorithm or MXAlgorithm

Return the copy of `f` that the emitter reads:

- an `Algorithm` for a scalar (SX) function and for a matrix (MX) function that is expanded;
- a `StagedAlgorithm` for a matrix function that is expanded around its calls of Julia
  functions;
- an `MXAlgorithm` otherwise.

A function of another class, such as an interpolant, is read as a matrix function that
calls it.
"""
algorithm(alg; expand::Bool = true, solvers::Union{Nothing,Solvers} = nothing) = alg
function algorithm(f::casadi.Function; expand::Bool = true, solvers::Union{Nothing,Solvers} = nothing)
    casadi.is_a(f, "SXFunction") && return Algorithm(f)
    # The barrier keeps the readers of matrix functions out of the inferred code of this method,
    # so that another package that invalidates them does not invalidate the path of scalar functions.
    Base.inferencebarrier(matrix_algorithm)(f, expand, solvers)
end

function matrix_algorithm(f::casadi.Function, expand::Bool, solvers::Union{Nothing,Solvers})
    f = matrix_function(f)
    # The readers of the called functions find the solvers of the user in `SOLVERS`.
    Base.ScopedValues.with(SOLVERS => solvers) do
        expand || return MXAlgorithm(f; expand)
        expanded = expanded_algorithm(f; bounded = true)
        expanded === nothing || return expanded
        staged = staged_algorithm(f)
        staged === nothing ? read_mx(f, expand, Dict{Int,Any}()) : staged
    end
end

"The function `f` when it is a matrix (MX) function, and else a matrix function with its inputs and results that calls it."
function matrix_function(f::casadi.Function)
    casadi.is_a(f, "MXFunction") && return f
    inputs = MX[MX.sym(casadi.name_in(f, i), casadi.sparsity_in(f, i)) for i in 0:casadi.n_in(f)-1]
    casadi.Function(casadi.name(f), inputs, as_list(casadi.call(f, inputs, false, true)),
               [casadi.name_in(f, i) for i in 0:casadi.n_in(f)-1], [casadi.name_out(f, j) for j in 0:casadi.n_out(f)-1])
end

"""
The number of scalar instructions from which code generation keeps the calls of a matrix
function that grows by more than `EXPAND_GROWTH` when expanded (see `expanded_algorithm`).
"""
const EXPAND_LIMIT = 20_000
"The growth of a matrix function by expansion beyond which `EXPAND_LIMIT` applies."
const EXPAND_GROWTH = 10

"""
    expanded_algorithm(f; bounded = false) -> Algorithm or nothing

The scalar algorithm of the expanded matrix function `f`, or `nothing` when there is none.
With `bounded`, also `nothing` when the expansion has more than `EXPAND_LIMIT`
instructions and more than `EXPAND_GROWTH` times those of `f` and the functions it calls,
each counted once (`distinct_size`): the expansion then repeats a called function, such as
the step of an integrator in its loop, and the matrix reader keeps the calls instead.
"""
function expanded_algorithm(f::casadi.Function; bounded::Bool = false)
    # The calls alone, as CasADi would repeat them, can show the growth before any expansion.
    if bounded
        distinct, repeated = call_sizes(f)
        repeated > EXPAND_LIMIT && repeated > EXPAND_GROWTH * distinct && return nothing
    end
    expanded = try
        casadi.expand(f)
    catch err
        err isa Union{ArgumentError,casadi.SwigError} || rethrow()
        return nothing
    end
    n = casadi.n_instructions(expanded)
    bounded && n > EXPAND_LIMIT && n > EXPAND_GROWTH * distinct_size(f) && return nothing
    try
        Algorithm(expanded)
    catch err
        err isa ArgumentError || rethrow()
        nothing
    end
end

"""
    distinct_size(f) -> Int

The instructions of `f` and of the scalar and matrix functions that it calls, directly or
not, each function counted once; a map counts as its copies of the body, and a function
of another class as one.
"""
distinct_size(f::casadi.Function) = first(call_sizes(f))

"""
    call_sizes(f) -> (distinct, repeated)

The instructions of `f` and of the scalar and matrix functions that it calls, directly or
not: each function counted once (`distinct`), and as often as it is called (`repeated`).
Both count a map as its copies of the body, which its expansion writes out side by side,
and a function of another class as one instruction. Both count a matrix operation as
one instruction, so `repeated` is at most the size of the expansion of `f`.
"""
function call_sizes(f::casadi.Function)
    repeated = Dict{Int,Int}()               # by the identity of a function
    function walk(g)
        key = casadi.__hash__(g)
        haskey(repeated, key) && return repeated[key]
        body = map_body(g)
        body === nothing || return repeated[key] = last(body) * walk(first(body))
        own = casadi.is_a(g, "SXFunction") || casadi.is_a(g, "MXFunction") ? casadi.n_instructions(g) : 1
        total = own
        if casadi.is_a(g, "MXFunction")
            for k in 0:own-1
                casadi.instruction_id(g, k) == casadi.OP_CALL && (total += walk(casadi.which_function(casadi.instruction_MX(g, k))))
            end
        end
        repeated[key] = total
    end
    total = walk(f)
    distinct = 0
    seen = Set{Int}()
    function count(g)
        key = casadi.__hash__(g)
        key in seen && return
        push!(seen, key)
        body = map_body(g)
        body === nothing || return distinct += last(body) * walk(first(body))
        mx = casadi.is_a(g, "MXFunction")
        distinct += mx || casadi.is_a(g, "SXFunction") ? casadi.n_instructions(g) : 1
        mx && for k in 0:casadi.n_instructions(g)-1
            casadi.instruction_id(g, k) == casadi.OP_CALL && count(casadi.which_function(casadi.instruction_MX(g, k)))
        end
    end
    count(f)
    distinct, total
end

"The body of a map and its number of copies, or `nothing` for other functions."
function map_body(g::casadi.Function)
    casadi.class_name(g) in ("Map", "ThreadMap", "OmpMap") || return nothing
    info = casadi.info(g)
    info["f"]::casadi.Function, Int(info["n"])
end

check_optlevel(optlevel) =
    @requires optlevel === nothing || 0 <= optlevel <= 3 "optlevel must be nothing or an integer from 0 to 3, got $optlevel"

expression_flag(::Type{Val{B}}) where {B} = B::Bool
expression_flag(::Val{B}) where {B} = B::Bool
expression_flag(other) =
    throw(ArgumentError("expression must be Val{true} or Val{false}, got $(repr(other))"))

"""
    build_function(f; expression = Val{true}, force_SA = false, nonzeros = false,
                   vector_columns = true, name = Symbol(name_of_f, "!"),
                   chunk_size = nothing, split_above = nothing, nanmath = true,
                   expand = true, cache = false, solvers = nothing, optlevel = nothing)

Generate Julia code for the CasADi function `f`. Return an out-of-place function
`g(arg1, arg2, ...)` and an in-place function `g!(res, arg)`: as one `Expr` with the two
definitions by default, or as the pair `(g, g!)` of compiled functions with
`expression = Val{false}`.

Both functions take arrays in matrix shape. `g` returns an output of one column as a
vector, and as a matrix with `vector_columns = false`.

- `g` takes one array per input. It returns one array for one output, and a tuple of
  arrays otherwise. The arrays are `SVector` and `SMatrix` when the first argument is a
  static array, and `Vector` and `Matrix` otherwise. A `Vector` or `SVector` holds an
  output of one column, also a scalar. Outputs with more than 1024 elements in all give
  `Vector` and `Matrix` for any argument, with a warning at the first call with a static
  array.
- `g!` fills the arrays of the tuple `res` from the tuple `arg` and returns `res`. An array
  of `res` can be a mutable static array and must not share memory with an array of
  `arg`, since the code reads the arguments while it writes the results. An array of
  `res` or `arg` needs only the number of elements of its output or input, so a vector
  and a matrix of one column both serve for a column. The indices of each array must
  start at 1.
- A structural zero of an output is set to zero. A structural zero of an input is not read.
- With SparseArrays.jl loaded, an array of `res` or `arg` can be a `SparseMatrixCSC` with
  the sparsity pattern of that output or input, which `SparseMatrixCSC(sparsity)` makes.
  `g!` then reads and writes the stored values only. Do not change the index vectors of a
  matrix in place.

# Keywords
- `expression = Val{true}`: `Val{true}` returns an `Expr`, and `Val{false}` returns
  compiled functions.
- `force_SA = false`: with `true`, `g` returns static arrays for any argument.
- `nonzeros = false`: with `true`, return the single function `(res, arg) -> res` on which
  the others are built. `arg[i]` holds the structural nonzeros of input `i`, and `res[j]`
  receives those of output `j`, as CasADi evaluates a function.
- `vector_columns = true`: with `false`, `g` returns each output in the shape that CasADi
  gives it: a column of `n` elements, and a scalar, become a `Matrix` of size `(n, 1)`, or
  an `SMatrix{n,1}` for a static argument. It does not change `g!`.
- `name`: the name of `g!` in the returned `Expr`, a valid identifier. It must end with
  `!` unless `nonzeros` is set. The name of `g` is `name` without `!`.
- `chunk_size = nothing`, `split_above = nothing`: a function with more than `split_above`
  instructions is split into sub-functions of at most `chunk_size` instructions, which
  compile faster. `chunk_size` is $DEFAULT_CHUNK_SIZE by default. `split_above` is
  `chunk_size` when that is given; otherwise it is $UNSPLIT_LIMIT for scalar code and
  $DEFAULT_CHUNK_SIZE operations for matrix code. See
  [Speed up compilation of large models](@ref).
- `nanmath = true`: an operation outside its domain returns NaN through NaNMath.jl, as in
  CasADi. With `false` it throws a `DomainError`, as in Base, and the code accepts any
  real number type.
- `expand = true`: a matrix (MX) function is expanded to scalar operations where CasADi
  can do that and the expansion does not repeat a called function many times, as the step
  of an integrator. With `false` the code keeps the matrix operations. See
  [Scalar code, matrix code and special CasADi functions](@ref).
- `cache = false`: with `true` or a directory, the compiled functions come from a package
  on disk that Julia compiles once, so a later session compiles nothing. A caller that
  was compiled before the call must call the functions with `Base.invokelatest`. A Julia
  function in the graph must belong to a package. See
  [Speed up compilation of large models](@ref).
- `optlevel = nothing`: with an integer from 0 to 3, Julia compiles the functions at this
  optimization level, as `Base.Experimental.@optlevel` sets it, in place of the session's
  level (`-O`, 2 by default). With `cache` it sets the level of the cached package.
- `solvers = nothing`: a [`CasADiCodegen.Solvers`](@ref Solvers) with the SciML solvers
  that the code calls in place of the CasADi solver objects in the graph, since generated
  code never calls CasADi.

Throws an `ArgumentError`:
- when `f` has free symbols or an operation outside the scope of the package (see
  [Scope and differences from CasADi](@ref));
- when `f` calls a CasADi solver object that `solvers` does not replace;
- when `name` does not end with `!` and `nonzeros` is not set;
- with `force_SA = true` for outputs with more than 1024 elements in all;
- with `cache` or `optlevel` and `expression = Val{true}`, or an `optlevel` outside 0 to 3.

`g` and `g!` throw an `ArgumentError` for a wrong number or size of arrays and for an array
whose indices do not start at 1. `g!` also throws an `ArgumentError` for a sparse matrix
with another pattern than that of `f`, when that pattern has structural zeros, and for an
array of `res` that shares memory with an array of `arg` or, for at most 16 results, with
another array of `res`.

# Examples
```jldoctest
julia> using CasADiCodegen

julia> x = SX.sym("x", 2);

julia> y = x[1] * x[2];

julia> f = CasadiFunction("f", [x], [y, jacobian(y, x)]);

julia> g, g! = build_function(f; expression = Val{false});

julia> u = [2.0, 3.0];

julia> g(u)
([6.0], [3.0 2.0])

julia> out = (zeros(1), zeros(1, 2));

julia> g!(out, (u,));

julia> out[2]
1×2 Matrix{Float64}:
 3.0  2.0
```
"""
function build_function(f; expression = Val{true},
                        force_SA::Bool = false, nonzeros::Bool = false, vector_columns::Bool = true,
                        name::Symbol = default_name(f),
                        chunk_size::Union{Nothing,Integer} = nothing,
                        split_above::Union{Nothing,Integer} = nothing, nanmath::Bool = true,
                        expand::Bool = true, cache::Union{Bool,AbstractString} = false,
                        solvers::Union{Nothing,Solvers} = nothing, optlevel::Union{Nothing,Integer} = nothing)
    check_optlevel(optlevel)
    @requires optlevel === nothing || !expression_flag(expression) "optlevel sets the compilation of the returned functions, so it needs expression = Val{false}"
    if cache !== false
        @requires !expression_flag(expression) "the cache holds compiled functions, so it needs expression = Val{false}"
        return cached_functions(f, cache_directory(cache); nonzeros, force_SA, name, expand, solvers, chunk_size, split_above, nanmath, optlevel,
                                vector_columns)
    end
    optlevel === nothing ||
        return Base.ScopedValues.with(CONTEXT => OPTLEVEL_CONTEXTS[optlevel+1]) do
            build_function(f; expression, force_SA, nonzeros, vector_columns, name, chunk_size, split_above, nanmath, expand, solvers)
        end
    chunk_size = Split(chunk_size, split_above)
    alg = one_function(algorithm(f; expand, solvers), chunk_size)
    ref = nanmath ? global_ref : throwing(global_ref)
    if nonzeros
        return expression_flag(expression) ? Expr(:block, function_definitions(alg, name, chunk_size, ref; key = unique_key)...) :
               runtime_function(alg, chunk_size, ref)
    end
    if expression_flag(expression)
        definitions = Expr[function_definitions(alg, core_name(name), chunk_size, ref; key = unique_key);
                           form_definitions(alg, name, chunk_size, ref, force_SA; key = unique_key, log_id = unique_key(Symbol(name, :_static)),
                                            vector_columns)]
        check_names(alg, (; name, outofplace = outofplace_name(name)), definitions)
        Expr(:block, definitions...)
    else
        runtime_forms(alg, chunk_size, ref, force_SA; vector_columns)
    end
end

"""
    Inlined(g!)

The function `g!(res, arg)` with each call compiled inline. A call of a small generated
function otherwise costs more than its arithmetic, as in the right side of an ODE.
"""
struct Inlined{G<:RuntimeGeneratedFunction}
    g!::G
end
# The call of a runtime generated function goes through a method that the compiler does not
# inline when the body is large enough to matter; its inner function takes the inline request.
(i::Inlined)(res, arg) = @inline RuntimeGeneratedFunctions.generated_callfunc(i.g!, res, arg)

"""
    build_inplace(f; chunk_size = nothing, split_above = nothing, nanmath = true, expand = true, optlevel = nothing) -> g!

Return the compiled in-place function `g!(res, arg)` of `build_function(f; expression =
Val{false})` alone. The out-of-place forms are not generated: their static method has one
element per place of each output matrix, which for a large sparse Jacobian costs more
time and memory than the rest of the code. A scalar function of at most `INLINE_LIMIT`
instructions in one piece comes as an `Inlined` function.
"""
function build_inplace(f; chunk_size::Union{Nothing,Integer} = nothing, split_above::Union{Nothing,Integer} = nothing,
                       nanmath::Bool = true, expand::Bool = true, optlevel::Union{Nothing,Integer} = nothing)
    check_optlevel(optlevel)
    optlevel === nothing ||
        return Base.ScopedValues.with(CONTEXT => OPTLEVEL_CONTEXTS[optlevel+1]) do
            build_inplace(f; chunk_size, split_above, nanmath, expand)
        end
    split = Split(chunk_size, split_above)
    alg = one_function(algorithm(f; expand), split)
    (; inplace, frame) = runtime_inplace(alg, split, nanmath ? global_ref : throwing(global_ref))
    g! = RuntimeGeneratedFunctions.drop_expr(inplace)
    alg isa Algorithm && frame === nothing && length(alg.instructions) <= INLINE_LIMIT ? Inlined(g!) : g!
end
