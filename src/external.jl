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

The arguments must be contiguous vectors of `Float64`, because the function is
compiled code. Only the element type is checked.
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
    ExternalCall(name::AbstractString, library::AbstractString, nnz_in, nnz_out, config_args = String[]; configured::Bool = false) =
        open_library!(new(String(name), String(library), collect(Int, nnz_in), collect(Int, nnz_out), collect(String, config_args), C_NULL, C_NULL, C_NULL, (0, 0, 0, 0)); configured)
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
    for a in arguments
        @requires eltype(a) === Float64 "\"$(e.name)\" is compiled code, which takes Float64 only; got $(eltype(a))"
    end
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
