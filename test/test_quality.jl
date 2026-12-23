# Static checks of the package: Aqua.jl, ExplicitImports.jl and JET.jl.
import Aqua
import ExplicitImports
import JET

@testset "Aqua" begin
    # The solves of a traced matrix by a vector are ambiguous with the solves of the
    # structured matrices of LinearAlgebra, such as `Diagonal`, whose element type is
    # left open there; a traced model builds a plain matrix. `solve` of CommonSolve.jl has
    # methods for the types of CasADi, which CasADiNative.jl does not define.
    Aqua.test_all(CasADiCodegen; ambiguities = (exclude = [Base.:\],), piracies = (treat_as_own = [CasADiCodegen.solve],))
end

@testset "ExplicitImports" begin
    # The modules that set the optimization level of generated code are made with `@eval`.
    generated = CasADiCodegen.Codegen.OPTLEVEL_CONTEXTS
    @test ExplicitImports.check_no_implicit_imports(CasADiCodegen; allow_unanalyzable = generated) === nothing
    # The extension for SparseArrays.jl uses these names in code that it reads from a string.
    @test ExplicitImports.check_no_stale_explicit_imports(CasADiCodegen; allow_unanalyzable = generated,
        ignore = (:stored, :is_stored, :PatternCheck)) === nothing
    @test ExplicitImports.check_all_explicit_imports_via_owners(CasADiCodegen) === nothing
    @test ExplicitImports.check_all_qualified_accesses_via_owners(CasADiCodegen) === nothing
    @test ExplicitImports.check_no_self_qualified_accesses(CasADiCodegen) === nothing
end

# The front end returns `Union{DM, MX, SX}` from most functions, so that the default mode
# of JET reports each method that one member of the union lacks; the typo mode reports
# undefined names and calls with no method at all.
@testset "JET" begin
    JET.test_package(CasADiCodegen; target_modules = (CasADiCodegen,), mode = :typo)
end
