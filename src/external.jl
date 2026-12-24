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
    ExternalCall(name, library, nnz_in, nnz_out)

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
    @atomic entry::Ptr{Cvoid}                   # null: the library is not open, and the fields below are not valid
    checkout::Ptr{Cvoid}
    release::Ptr{Cvoid}
    sizes::NTuple{4,Int}                        # of the pointers to arguments and to results, and of the two work vectors
    ExternalCall(name::AbstractString, library::AbstractString, nnz_in, nnz_out) =
        open_library!(new(String(name), String(library), collect(Int, nnz_in), collect(Int, nnz_out), C_NULL, C_NULL, C_NULL, (0, 0, 0, 0)))
end

const LIBRARY_LOCK = ReentrantLock()

"""
    open_library!(e::ExternalCall) -> e

Open the library of `e` and read the addresses of its functions and the sizes of the work
vectors, unless another task has done so. The address of the function is written last, so a
task that finds it also finds the other fields.
"""
@noinline function open_library!(e::ExternalCall)
    lock(LIBRARY_LOCK) do
        (@atomic :acquire e.entry) == C_NULL || return
        handle = Libdl.dlopen(e.library)
        entry = Libdl.dlsym(handle, e.name)
        optional(suffix) = something(Libdl.dlsym(handle, e.name * suffix; throw_error = false), C_NULL)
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
library in memory, which has no path.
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
        isvalid(path) && !any(iscntrl, path) && names_file(path) && return abspath(path)
    end
    throw(ArgumentError("the library of the external function \"$(casadi.name(f))\" is not a file that this package can find"))
end

function external_call(f::casadi.Function)
    nnz_in, nnz_out = [casadi.nnz_in(f, i) for i in 0:casadi.n_in(f)-1], [casadi.nnz_out(f, o) for o in 0:casadi.n_out(f)-1]
    call = ExternalCall(casadi.name(f), external_library(f), nnz_in, nnz_out)
    JuliaCall(casadi.name(f), call, length(nnz_in), Tuple{Vararg{Int}}[(n,) for n in nnz_in], Tuple{Vararg{Int}}[(n,) for n in nnz_out], nnz_in, nnz_out)
end
