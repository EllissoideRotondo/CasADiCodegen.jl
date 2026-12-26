# A function of a compiled library (`external` of CasADi) is called directly
# from generated code, with the interface of the C code that CasADi generates,
# so that no call goes through CasADi.

import Libdl

"The work space of one task for an external function: the pointers to the arguments and to the results, the work vectors of the function, and the results that it returns."
struct ExternalWork{R<:Tuple}
    arg::Vector{Ptr{Float64}}
    res::Vector{Ptr{Float64}}
    iw::Vector{Clonglong}
    w::Vector{Float64}
    results::Vector{Vector{Float64}}
    returned::R
end

"""
    ExternalCall(name, library, nnz_in, nnz_out, config_args = String[]; configured = false)

The function `name` of the compiled library `library`, as the Julia function
that generated code calls. The library function has the interface of the C
code that CasADi generates.

A call takes one vector of nonzeros per input. It returns a tuple with one
vector of nonzeros per result that has nonzeros. The returned vectors belong
to the task, and the next call overwrites them. A call allocates no memory
after the first one of a task.

The library gives the sizes of the work vectors with `name_work`, and a memory
object with `name_checkout` and `name_release`; each of the three can be
absent. A call throws an error when `name_checkout` gives no memory object.

A library with `name_config` gets the path of the library and `config_args` when it is opened,
as from CasADi. With `configured = true` CasADi has done that in this process.

Opening throws an error when the library gives other numbers of inputs, outputs or nonzeros
than `nnz_in` and `nnz_out`, because the call would write outside its vectors.

A precompiled package can hold the object. The addresses of the library are not
valid in another process, and Julia loads them as null, so the first call there
opens the library again and reads the addresses and the sizes from it.

Arguments of `Float64` must be contiguous vectors, because the function is compiled code;
this is not checked. Dual numbers of ForwardDiff.jl, nested ones too, go through the
derivative functions of the library, with the names and interfaces of CasADi:
`jac_<name>` with its sparsity patterns, or else `fwd1_<name>`. A library with neither
throws an error, as do other element types.
"""
mutable struct ExternalCall
    const name::String
    const library::String
    const nnz_in::Vector{Int}
    const nnz_out::Vector{Int}
    const config_args::Vector{String}
    @atomic entry::Ptr{Cvoid}                   # null: the library is not open, and the fields below are not valid
    checkout::Ptr{Cvoid}
    release::Ptr{Cvoid}
    sizes::NTuple{4,Int}                        # of the pointers to arguments and to results, and of the two work vectors
    @atomic derivative::Any                     # `nothing`, or the `ExternalDerivative` that the first call with dual numbers makes
    ExternalCall(name::AbstractString, library::AbstractString, nnz_in, nnz_out, config_args = String[]; configured::Bool = false) =
        open_library!(new(String(name), String(library), collect(Int, nnz_in), collect(Int, nnz_out), collect(String, config_args), C_NULL, C_NULL, C_NULL, (0, 0, 0, 0), nothing); configured)
end

const LIBRARY_LOCK = ReentrantLock()

"""
    open_library!(e::ExternalCall; configured = false) -> e

Open the library of `e`, configure it unless it is `configured`, compare its sizes with those
of `e`, and read the addresses of its functions and the sizes of the work vectors, unless
another task has done so. The address of the function is written last, so a task that finds it
also finds the other fields.
"""
@noinline function open_library!(e::ExternalCall; configured::Bool = false)
    lock(LIBRARY_LOCK) do
        (@atomic :acquire e.entry) == C_NULL || return
        handle = Libdl.dlopen(e.library)
        entry = Libdl.dlsym(handle, e.name)
        optional(suffix) = something(Libdl.dlsym(handle, e.name * suffix; throw_error = false), C_NULL)
        config = optional("_config")
        if config != C_NULL && !configured
            texts = [e.library; e.config_args]
            flag = GC.@preserve texts ccall(config, Cint, (Cint, Ptr{Cstring}), length(texts), Cstring[Base.unsafe_convert(Cstring, text) for text in texts])
            flag == 0 || error("the configuration of the external function \"$(e.name)\" failed with the code $flag")
        end
        for (suffix, expected) in (("_n_in", length(e.nnz_in)), ("_n_out", length(e.nnz_out)))
            count = optional(suffix)
            count == C_NULL && continue
            found = Int(ccall(count, Clonglong, ()))
            found == expected || error("the library $(e.library) has changed: \"$(e.name)$suffix\" gives $found, and the code was generated for $expected; generate the code again")
        end
        for (suffix, expected) in (("_sparsity_in", e.nnz_in), ("_sparsity_out", e.nnz_out))
            pattern = optional(suffix)
            pattern == C_NULL && continue
            found = [pattern_nonzeros(ccall(pattern, Ptr{Clonglong}, (Clonglong,), k)) for k in 0:length(expected)-1]
            found == expected || error("the library $(e.library) has changed: \"$(e.name)$suffix\" gives $found nonzeros, and the code was generated for $expected; generate the code again")
        end
        sizes = [Ref{Clonglong}(0) for _ in 1:4]
        work = optional("_work")
        work == C_NULL || ccall(work, Cint, (Ref{Clonglong}, Ref{Clonglong}, Ref{Clonglong}, Ref{Clonglong}), sizes[1], sizes[2], sizes[3], sizes[4])
        counted = optional("_incref")
        counted == C_NULL || ccall(counted, Cvoid, ())
        e.checkout, e.release = optional("_checkout"), optional("_release")
        e.sizes = (max(sizes[1][], length(e.nnz_in)), max(sizes[2][], length(e.nnz_out)), sizes[3][], sizes[4][])
        @atomic :release e.derivative = nothing      # that of another process can be of another library
        @atomic :release e.entry = entry
    end
    e
end

"""
    pattern_nonzeros(p) -> Int

Return the number of nonzeros of a sparsity pattern in the C form of CasADi: the numbers of
rows and columns, then 1 for a dense pattern or the column pointers. A null pointer, which
is no pattern, gives -1.
"""
function pattern_nonzeros(p::Ptr{Clonglong})
    p == C_NULL && return -1
    rows, columns, start = (Int(unsafe_load(p, k)) for k in 1:3)
    start == 1 ? rows * columns : Int(unsafe_load(p, 3 + columns))
end

function external_work(e::ExternalCall)
    get!(task_local_storage(), e) do
        results = [Vector{Float64}(undef, n) for n in e.nnz_out]
        ExternalWork(fill(Ptr{Float64}(C_NULL), e.sizes[1]), fill(Ptr{Float64}(C_NULL), e.sizes[2]),
                     zeros(Clonglong, e.sizes[3]), zeros(e.sizes[4]), results, Tuple(r for r in results if !isempty(r)))
    end
end

function (e::ExternalCall)(arguments::Vararg{Any,N}) where {N}
    if !all(a -> eltype(a) === Float64, arguments)
        T = promote_type(Float64, map(eltype, arguments)...)
        @requires is_dual(T) && value_type(T) === Float64 "\"$(e.name)\" is compiled code, which takes Float64 and dual numbers of Float64 only; got $(join(unique(map(eltype, arguments)), ", "))"
        return dual_call(e, T, arguments)
    end
    compiled_results(e, arguments)
end

"""
    external_results(e::ExternalCall, arguments) -> tuple of results

Call `e` with the collection `arguments` of its arguments, all of `Float64` or all of the same dual numbers.
"""
external_results(e::ExternalCall, arguments::AbstractVector{Vector{T}}) where {T} = dual_call(e, T, arguments)
external_results(e::ExternalCall, arguments::AbstractVector{Vector{Float64}}) = compiled_results(e, arguments)

function compiled_results(e::ExternalCall, arguments)
    (@atomic :acquire e.entry) == C_NULL && open_library!(e)
    s = external_work(e)::ExternalWork
    flag = GC.@preserve arguments s begin
        for (i, a) in enumerate(arguments)
            s.arg[i] = isempty(a) ? C_NULL : pointer(a)
        end
        for (o, r) in enumerate(s.results)
            s.res[o] = isempty(r) ? C_NULL : pointer(r)
        end
        memory = e.checkout == C_NULL ? Cint(0) : ccall(e.checkout, Cint, ())
        memory >= 0 || error("the external function \"$(e.name)\" gave no memory object (its checkout returned $memory): all of them are in use, or one could not be initialized")
        flag = ccall((@atomic :monotonic e.entry), Cint, (Ptr{Ptr{Float64}}, Ptr{Ptr{Float64}}, Ptr{Clonglong}, Ptr{Float64}, Cint), s.arg, s.res, s.iw, s.w, memory)
        e.release == C_NULL || ccall(e.release, Cvoid, (Cint,), memory)
        flag
    end
    flag == 0 || error("the external function \"$(e.name)\" failed with the code $flag")
    s.returned
end

# Dual numbers. The fields `value` and `partials` are those of ForwardDiff.jl, as in the helper `primal`
# of generated code, so the package needs no dependency.
is_dual(::Type{T}) where {T} = isconcretetype(T) && hasfield(T, :value) && hasfield(T, :partials)

"The type of the values of the dual numbers `T`, which can be nested, or else `T`."
value_type(::Type{T}) where {T} = is_dual(T) ? value_type(fieldtype(T, :value)) : T

"""
    ExternalDerivative

The function `call` of the library that gives the derivative of an external function: its
Jacobian blocks, ordered by result first, when `blocks` is true, or else the derivative along
one direction, which follows the arguments and the results in its inputs.

`gather` has, for each nonzero of each input of `call`, the nonzero of the argument, result or
direction that it takes, or 0. An entry of `terms` is `(o, i, b, k, row, column)` for the
nonzero `k` of the vector `b` that `call` returns, which is the derivative of the nonzero `row`
of result `o` by the nonzero `column` of argument `i`. Without `blocks`, `i` and `column` are 0.
"""
struct ExternalDerivative
    call::ExternalCall
    blocks::Bool
    gather::Vector{Vector{Int}}
    terms::Vector{NTuple{6,Int}}
end

"""
    pattern_elements(p) -> (size, elements)

Return the number of elements of a sparsity pattern in the C form of CasADi, and the
place of each nonzero among the elements, column by column.
"""
function pattern_elements(p::Ptr{Clonglong})
    rows, columns, start = (Int(unsafe_load(p, k)) for k in 1:3)
    start == 1 && return rows * columns, collect(1:rows*columns)
    at(k) = Int(unsafe_load(p, k))
    rows * columns, [at(3 + columns + k) + 1 + rows * (c - 1) for c in 1:columns for k in at(2+c)+1:at(3+c)]
end

"""
    external_derivative(e::ExternalCall) -> ExternalDerivative

Find the derivative function of the open library of `e`: `jac_<name>`, or else `fwd1_<name>`.
Throws an error when the library has neither, or when the sizes of the function do not agree
with those of `e`.
"""
@noinline function external_derivative(e::ExternalCall)
    lock(LIBRARY_LOCK) do
        found = @atomic :acquire e.derivative
        found === nothing || return found::ExternalDerivative
        handle = Libdl.dlopen(e.library)
        symbol(name) = Libdl.dlsym(handle, name; throw_error = false)
        # The size and the nonzeros of each input or output, which are `known` when the library has no pattern.
        function patterns(name, suffix, known)
            pattern = symbol(name * suffix)
            pattern === nothing && return known
            map(eachindex(known)) do k
                p = ccall(pattern, Ptr{Clonglong}, (Clonglong,), k - 1)
                p == C_NULL && error("the library $(e.library) has no pattern $k in \"$name$suffix\"")
                pattern_elements(p)
            end
        end
        vectors(counts) = [(n, collect(1:n)) for n in counts]
        ins, outs = patterns(e.name, "_sparsity_in", vectors(e.nnz_in)), patterns(e.name, "_sparsity_out", vectors(e.nnz_out))
        jacobian = "jac_" * e.name
        blocks = symbol(jacobian) !== nothing && symbol(jacobian * "_sparsity_out") !== nothing
        name = blocks ? jacobian : "fwd1_" * e.name
        symbol(name) === nothing && error("the library $(e.library) has no derivative of \"$(e.name)\" for dual numbers: it needs \"$jacobian\" with \"$(jacobian)_sparsity_out\", or \"fwd1_$(e.name)\"")
        sources = blocks ? [ins; outs] : [ins; outs; ins]
        pairs = blocks ? [(o, i) for o in eachindex(outs) for i in eachindex(ins)] : [(o, 0) for o in eachindex(outs)]
        for (suffix, expected) in (("_n_in", length(sources)), ("_n_out", length(pairs)))
            count = symbol(name * suffix)
            given = count === nothing ? expected : Int(ccall(count, Clonglong, ()))
            given == expected || error("the library $(e.library) has a derivative function with other arguments or results: \"$name$suffix\" gives $given, and the derivative of \"$(e.name)\" needs $expected")
        end
        inputs = patterns(name, "_sparsity_in", sources)
        results = patterns(name, "_sparsity_out", blocks ? vectors(zeros(Int, length(pairs))) : outs)
        call = ExternalCall(name, e.library, map(length ∘ last, inputs), map(length ∘ last, results))
        agree = all(((a, b),) -> a[1] == b[1], zip(inputs, sources)) &&
                all(((r, (o, i)),) -> r[1] == outs[o][1] * (i == 0 ? 1 : ins[i][1]), zip(results, pairs))
        agree || error("the library $(e.library) has sizes in \"$name\" that do not agree with those of \"$(e.name)\"")
        gather = [Int[something(place, 0) for place in indexin(input[2], source[2])] for (input, source) in zip(inputs, sources)]
        # The places of the nonzeros are in increasing order.
        place(set, x) = (k = searchsortedfirst(set, x); k <= length(set) && set[k] == x ? k : 0)
        terms = NTuple{6,Int}[]
        returned = cumsum(!isempty(elements) for (_, elements) in results)       # a call returns only the results with nonzeros
        for ((_, elements), (o, i), b) in zip(results, pairs, returned), (k, element) in enumerate(elements)
            column, row = fldmod1(element, max(outs[o][1], 1))
            at_row, at_column = place(outs[o][2], row), i == 0 ? 0 : place(ins[i][2], column)
            # The derivative of a structural zero, or by one, has no place in the arguments and results.
            at_row == 0 || (i > 0 && at_column == 0) || push!(terms, (o, i, b, k, at_row, at_column))
        end
        made = ExternalDerivative(call, blocks, gather, terms)
        @atomic :release e.derivative = made
        made
    end
end

"The arrays of one task for calls of an external function with the dual numbers `T` of the values `V`."
struct DualWork{T,V,R<:Tuple}
    arguments::Vector{Vector{T}}
    values::Vector{Vector{V}}       # of the arguments, the results and the direction, in the order of `gather`
    inputs::Vector{Vector{V}}       # of the derivative function
    results::Vector{Vector{T}}
    returned::R
end

function dual_work(e::ExternalCall, d::ExternalDerivative, ::Type{T}) where {T}
    works = get!(() -> IdDict{Any,Any}(), task_local_storage(), d)::IdDict{Any,Any}
    get!(works, T) do
        vectors(S, sizes) = [Vector{S}(undef, n) for n in sizes]
        V, results = fieldtype(T, :value), vectors(T, e.nnz_out)
        DualWork(vectors(T, e.nnz_in), vectors(V, [e.nnz_in; e.nnz_out; d.blocks ? Int[] : e.nnz_in]), vectors(V, map(length, d.gather)),
                 results, Tuple(r for r in results if !isempty(r)))
    end
end

"""
    dual_call(e::ExternalCall, T, arguments) -> tuple of results

Return the results of `e` for arguments of the dual numbers `T`. The values and the
derivatives come from calls with the values of the dual numbers, which can be dual numbers too.
"""
function dual_call(e::ExternalCall, ::Type{T}, arguments) where {T}
    (@atomic :acquire e.entry) == C_NULL && open_library!(e)
    known = @atomic :acquire e.derivative
    d = (known === nothing ? external_derivative(e) : known)::ExternalDerivative
    dual_results!(dual_work(e, d, T)::DualWork{T}, e, d, arguments)
end

function dual_results!(m::DualWork{T,V}, e::ExternalCall, d::ExternalDerivative, arguments) where {T,V}
    n_in, n_out = length(e.nnz_in), length(e.nnz_out)
    foreach(copyto!, m.arguments, arguments)
    for i in 1:n_in
        m.values[i] .= getfield.(m.arguments[i], :value)
    end
    # The next call overwrites the results, and the derivative function takes them as inputs.
    y = external_results(e, view(m.values, 1:n_in))
    foreach(copyto!, Iterators.filter(!isempty, view(m.values, n_in+1:n_in+n_out)), y)
    for o in 1:n_out
        m.results[o] .= T.(m.values[n_in+o])
    end
    if d.blocks
        add_blocks!(m, derivative_results(m, d), d.terms)
    else
        for direction in 1:fieldcount(fieldtype(fieldtype(T, :partials), :values))
            for i in 1:n_in
                m.values[n_in+n_out+i] .= (getfield(getfield(x, :partials), :values)[direction] for x in m.arguments[i])
            end
            set_direction!(m, derivative_results(m, d), d.terms, direction)
        end
    end
    m.returned
end

"Call the derivative function of `d` with the values in `m.values`; an input without a source is zero."
function derivative_results(m::DualWork{T,V}, d::ExternalDerivative) where {T,V}
    for (input, source, places) in zip(m.inputs, m.values, d.gather), k in eachindex(input)
        input[k] = places[k] == 0 ? zero(V) : source[places[k]]
    end
    external_results(d.call, m.inputs)
end

function add_blocks!(m::DualWork{T}, blocks, terms) where {T}
    for (o, i, b, k, row, column) in terms
        r = m.results[o]
        r[row] = T(getfield(r[row], :value), getfield(r[row], :partials) + getfield(m.arguments[i][column], :partials) * blocks[b][k])
    end
end

function set_direction!(m::DualWork{T}, slopes, terms, direction) where {T}
    P = fieldtype(T, :partials)
    for (o, _, b, k, row, _) in terms
        r = m.results[o]
        r[row] = T(getfield(r[row], :value), P(Base.setindex(getfield(getfield(r[row], :partials), :values), slopes[b][k], direction)))
    end
end

"True when `path` names a file, and false for a text that the system refuses as a path, such as one that is too long."
names_file(path::String) = try isfile(path) catch err; err isa Base.IOError ? false : rethrow() end

"The bytes `v` in the serial form of CasADi: two letters from `a` to `p` for each byte, the low four bits first."
serial_letters(v) = String(reduce(vcat, ([0x61 + (b & 0x0f), 0x61 + (b >> 4)] for b in v)))

"""
    external_library(f) -> String

Return the path of the compiled library of the external function `f`. The
CasADi interface does not expose it, so it is read from the serial form of
`f`. There a text follows its length in four bytes, and the record of a library
is the text `DllLibrary`, a version number of four bytes and the path.

Throws `ArgumentError` when no such file exists. CasADi can also compile a
library in memory, which has no path. A relative path is refused when it names
another file than the library that CasADi has opened, because the current
directory has changed.
"""
function external_library(f::casadi.Function)
    code = casadi.serialize(f)
    letters = codeunits(code)
    record = serial_letters([0x0a, 0x00, 0x00, 0x00, codeunits("DllLibrary")...])
    # The name of a function can be the same text, so each place is tried.
    for place in findall(record, code)
        bytes = UInt8[(letters[k+1] - 0x61) << 4 | (letters[k] - 0x61) & 0x0f for k in last(place)+1:2:length(letters)-1]
        length(bytes) > 8 || continue
        len = sum(Int(bytes[4+i]) << 8(i - 1) for i in 1:4)
        1 <= len <= length(bytes) - 8 || continue
        path = String(bytes[9:8+len])
        isvalid(path) && !any(iscntrl, path) && names_file(path) || continue
        @requires isabspath(path) || is_loaded(path) "the path \"$path\" of the external function \"$(casadi.name(f))\" does not name the library that CasADi has opened; give `external` an absolute path"
        return abspath(path)
    end
    throw(ArgumentError("the library of the external function \"$(casadi.name(f))\" is not a file that this package can find; give `external` the absolute path of a library"))
end

"True when the relative path `path`, which a loaded library was opened with, names the file of that library in the current directory."
function is_loaded(path::String)
    Sys.iswindows() && return is_only_loaded(path)      # Windows does not keep the text that a library was opened with
    handles = [Libdl.dlopen(p, Libdl.RTLD_LAZY | Libdl.RTLD_NOLOAD; throw_error = false) for p in (path, abspath(path))]
    foreach(h -> h === nothing || Libdl.dlclose(h), handles)
    handles[1] !== nothing && handles[1] == handles[2]
end

"True when the file `path` is one of the loaded `libraries`, given by absolute paths, and no other one has the same file name."
function is_only_loaded(path::String, libraries = Libdl.dllist())
    file(library) = lowercase(basename(library))
    named = filter(library -> file(library) == file(path), libraries)
    length(named) == 1 && ispath(only(named)) && samefile(only(named), path)
end

function external_call(f::casadi.Function)
    nnz_in, nnz_out = [casadi.nnz_in(f, i) for i in 0:casadi.n_in(f)-1], [casadi.nnz_out(f, o) for o in 0:casadi.n_out(f)-1]
    call = ExternalCall(casadi.name(f), external_library(f), nnz_in, nnz_out, serial_value(serial_bytes(f), "External::config_args"); configured = true)
    JuliaCall(casadi.name(f), call, length(nnz_in), Tuple{Vararg{Int}}[(n,) for n in nnz_in], Tuple{Vararg{Int}}[(n,) for n in nnz_out], nnz_in, nnz_out)
end
