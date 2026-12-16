using DiffTests, ForwardDiff, ReverseDiff, StaticArrays, Test

include(joinpath(dirname(@__FILE__), "../utils.jl"))

function test_unary_jacobian(f, x)
    test_val = f(x)
    test = ForwardDiff.jacobian!(DiffResults.JacobianResult(test_val, x), f, x, ForwardDiff.JacobianConfig(f, x))

    # without JacobianConfig

    test_approx(ReverseDiff.jacobian(f, x), DiffResults.jacobian(test))

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, f, x)
    test_approx(out, DiffResults.jacobian(test))

    result = DiffResults.JacobianResult(test_val, x)
    ReverseDiff.jacobian!(result, f, x)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))

    # with JacobianConfig

    cfg = ReverseDiff.JacobianConfig(x)

    test_approx(ReverseDiff.jacobian(f, x, cfg), DiffResults.jacobian(test))

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, f, x, cfg)
    test_approx(out, DiffResults.jacobian(test))

    result = DiffResults.JacobianResult(test_val, x)
    ReverseDiff.jacobian!(result, f, x, cfg)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))

    # with JacobianTape

    tp = ReverseDiff.JacobianTape(f, rand(eltype(x), size(x)))

    test_approx(ReverseDiff.jacobian!(tp, x), DiffResults.jacobian(test))

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, tp, x)
    test_approx(out, DiffResults.jacobian(test))

    result = DiffResults.JacobianResult(test_val, x)
    ReverseDiff.jacobian!(result, tp, x)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))

    # with compiled JacobianTape

    if length(tp.tape) <= COMPILED_TAPE_LIMIT # otherwise compile time can be crazy
        ctp = ReverseDiff.compile(tp)

        test_approx(ReverseDiff.jacobian!(ctp, x), DiffResults.jacobian(test))

        out = similar(DiffResults.jacobian(test))
        ReverseDiff.jacobian!(out, ctp, x)
        test_approx(out, DiffResults.jacobian(test))

        result = DiffResults.JacobianResult(test_val, x)
        ReverseDiff.jacobian!(result, ctp, x)
        test_approx(DiffResults.value(result), DiffResults.value(test))
        test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))
    end
    return nothing
end

function test_unary_jacobian(f!, y, x)
    y_original = copy(y)
    y_copy = copy(y)
    test = ForwardDiff.jacobian!(DiffResults.JacobianResult(y_copy, x), f!, y_copy, x)

    # without JacobianConfig

    out = ReverseDiff.jacobian(f!, y, x)
    test_approx(y, DiffResults.value(test))
    test_approx(out, DiffResults.jacobian(test))
    copyto!(y, y_original)

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, f!, y, x)
    test_approx(y, DiffResults.value(test))
    test_approx(out, DiffResults.jacobian(test))
    copyto!(y, y_original)

    result = DiffResults.JacobianResult(y, x)
    ReverseDiff.jacobian!(result, f!, y, x)
    @test DiffResults.value(result) == y
    test_approx(y, DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))
    copyto!(y, y_original)

    # with JacobianConfig

    cfg = ReverseDiff.JacobianConfig(y, x)

    out = ReverseDiff.jacobian(f!, y, x, cfg)
    test_approx(y, DiffResults.value(test))
    test_approx(out, DiffResults.jacobian(test))
    copyto!(y, y_original)

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, f!, y, x, cfg)
    test_approx(y, DiffResults.value(test))
    test_approx(out, DiffResults.jacobian(test))
    copyto!(y, y_original)

    result = DiffResults.JacobianResult(y, x)
    ReverseDiff.jacobian!(result, f!, y, x, cfg)
    @test DiffResults.value(result) == y
    test_approx(y, DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))
    copyto!(y, y_original)

    # with JacobianTape

    tp = ReverseDiff.JacobianTape(f!, y, rand(eltype(x), size(x)))

    out = ReverseDiff.jacobian!(tp, x)
    test_approx(out, DiffResults.jacobian(test))

    out = similar(DiffResults.jacobian(test))
    ReverseDiff.jacobian!(out, tp, x)
    test_approx(out, DiffResults.jacobian(test))

    result = DiffResults.JacobianResult(y, x)
    ReverseDiff.jacobian!(result, tp, x)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))

    # with compiled JacobianTape

    if length(tp.tape) <= COMPILED_TAPE_LIMIT # otherwise compile time can be crazy
        ctp = ReverseDiff.compile(tp)

        out = ReverseDiff.jacobian!(ctp, x)

        test_approx(out, DiffResults.jacobian(test))

        out = similar(DiffResults.jacobian(test))
        ReverseDiff.jacobian!(out, ctp, x)
        test_approx(out, DiffResults.jacobian(test))

        result = DiffResults.JacobianResult(y, x)
        ReverseDiff.jacobian!(result, ctp, x)
        test_approx(DiffResults.value(result), DiffResults.value(test))
        test_approx(DiffResults.jacobian(result), DiffResults.jacobian(test))
    end
    return nothing
end

function test_binary_jacobian(f, a, b)
    test_val = f(a, b)
    test_a = ForwardDiff.jacobian(x -> f(x, b), a)
    test_b = ForwardDiff.jacobian(x -> f(a, x), b)

    # without JacobianConfig

    Ja, Jb = ReverseDiff.jacobian(f, (a, b))
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = similar(a, length(test_val), length(a))
    Jb = similar(b, length(test_val), length(b))
    ReverseDiff.jacobian!((Ja, Jb), f, (a, b))
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = DiffResults.JacobianResult(test_val, a)
    Jb = DiffResults.JacobianResult(test_val, b)
    ReverseDiff.jacobian!((Ja, Jb), f, (a, b))
    test_approx(DiffResults.value(Ja), test_val)
    test_approx(DiffResults.value(Jb), test_val)
    test_approx(DiffResults.gradient(Ja), test_a)
    test_approx(DiffResults.gradient(Jb), test_b)

    # with JacobianConfig

    cfg = ReverseDiff.JacobianConfig((a, b))

    Ja, Jb = ReverseDiff.jacobian(f, (a, b), cfg)
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = similar(a, length(test_val), length(a))
    Jb = similar(b, length(test_val), length(b))
    ReverseDiff.jacobian!((Ja, Jb), f, (a, b), cfg)
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = DiffResults.JacobianResult(test_val, a)
    Jb = DiffResults.JacobianResult(test_val, b)
    ReverseDiff.jacobian!((Ja, Jb), f, (a, b), cfg)
    test_approx(DiffResults.value(Ja), test_val)
    test_approx(DiffResults.value(Jb), test_val)
    test_approx(DiffResults.jacobian(Ja), test_a)
    test_approx(DiffResults.jacobian(Jb), test_b)

    # with JacobianTape

    tp = ReverseDiff.JacobianTape(f, (rand(eltype(a), size(a)), rand(eltype(b), size(b))))

    Ja, Jb = ReverseDiff.jacobian!(tp, (a, b))
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = similar(a, length(test_val), length(a))
    Jb = similar(b, length(test_val), length(b))
    ReverseDiff.jacobian!((Ja, Jb), tp, (a, b))
    test_approx(Ja, test_a)
    test_approx(Jb, test_b)

    Ja = DiffResults.JacobianResult(test_val, a)
    Jb = DiffResults.JacobianResult(test_val, b)
    ReverseDiff.jacobian!((Ja, Jb), tp, (a, b))
    test_approx(DiffResults.value(Ja), test_val)
    test_approx(DiffResults.value(Jb), test_val)
    test_approx(DiffResults.gradient(Ja), test_a)
    test_approx(DiffResults.gradient(Jb), test_b)

    # with compiled JacobianTape

    if length(tp.tape) <= COMPILED_TAPE_LIMIT # otherwise compile time can be crazy
        ctp = ReverseDiff.compile(tp)

        Ja, Jb = ReverseDiff.jacobian!(ctp, (a, b))
        test_approx(Ja, test_a)
        test_approx(Jb, test_b)

        Ja = similar(a, length(test_val), length(a))
        Jb = similar(b, length(test_val), length(b))
        ReverseDiff.jacobian!((Ja, Jb), ctp, (a, b))
        test_approx(Ja, test_a)
        test_approx(Jb, test_b)

        Ja = DiffResults.JacobianResult(test_val, a)
        Jb = DiffResults.JacobianResult(test_val, b)
        ReverseDiff.jacobian!((Ja, Jb), ctp, (a, b))
        test_approx(DiffResults.value(Ja), test_val)
        test_approx(DiffResults.value(Jb), test_val)
        test_approx(DiffResults.gradient(Ja), test_a)
        test_approx(DiffResults.gradient(Jb), test_b)
    end
    return nothing
end

for f in (DiffTests.ARRAY_TO_ARRAY_FUNCS..., DiffTests.MATRIX_TO_MATRIX_FUNCS...)
    test_println("ARRAY_TO_ARRAY_FUNCS + MATRIX_TO_MATRIX_FUNCS", f)
    test_unary_jacobian(f, rand(5, 5))
end

for f in DiffTests.VECTOR_TO_VECTOR_FUNCS
    test_println("VECTOR_TO_VECTOR_FUNCS", f)
    test_unary_jacobian(f, rand(5))
end

for f! in DiffTests.INPLACE_ARRAY_TO_ARRAY_FUNCS
    test_println("INPLACE_ARRAY_TO_ARRAY_FUNCS", f!)
    test_unary_jacobian(f!, rand(25), rand(25))
end

for f in DiffTests.BINARY_MATRIX_TO_MATRIX_FUNCS
    test_println("BINARY_MATRIX_TO_MATRIX_FUNCS", f)
    test_binary_jacobian(f, rand(5, 5), rand(5, 5))
end

############################################################################################

f251(x) = x .^ 2

@testset "primal value of an immutable result (#251)" begin
    x = MVector{2}(3.0, 5.0)
    value, jac = [9.0, 25.0], [6.0 0.0; 0.0 10.0]

    result = ReverseDiff.jacobian!(DiffResults.JacobianResult(SVector{2}(0.0, 0.0), x), f251, x)
    @test result isa DiffResults.ImmutableDiffResult
    @test DiffResults.value(result) == value
    @test DiffResults.jacobian(result) == jac

    tape = ReverseDiff.JacobianTape(f251, x)
    for t in (tape, ReverseDiff.compile(tape))
        result = ReverseDiff.jacobian!(DiffResults.JacobianResult(SVector{2}(0.0, 0.0), x), t, x)
        @test DiffResults.value(result) == value
        @test DiffResults.jacobian(result) == jac
    end
end

prod2!(y, a, b) = (y .= a .* b; y)

@testset "`f!(y, a, b)`" begin
    a, b = [1.0, 2.0], [3.0, 4.0]
    Ja, Jb = [3.0 0.0; 0.0 4.0], [1.0 0.0; 0.0 2.0]

    y = zeros(2)
    @test ReverseDiff.jacobian(prod2!, y, (a, b)) == (Ja, Jb)
    @test y == [3.0, 8.0]

    results = (zeros(2, 2), zeros(2, 2))
    ReverseDiff.jacobian!(results, prod2!, zeros(2), (a, b))
    @test results == (Ja, Jb)

    tape = ReverseDiff.JacobianTape(prod2!, zeros(2), (zeros(2), zeros(2)))
    for t in (tape, ReverseDiff.compile(tape))
        @test ReverseDiff.jacobian!(t, (a, b)) == (Ja, Jb)
    end
end

@testset "outputs whose element type is not `Real`" begin
    @test ReverseDiff.jacobian(x -> Any[2 * x[1], 3 * x[2]], [1.0, 2.0]) == [2.0 0.0; 0.0 3.0]
    @test ReverseDiff.jacobian(x -> [1.0, 2.0], rand(3)) == zeros(2, 3)

    # an element that is not a number has no single derivative to seed
    @test_throws ArgumentError ReverseDiff.jacobian(x -> [x, x], [1.0, 2.0])
end

@testset "a tracked output of an enclosing differentiation" begin
    x = [3.0]
    # `∂y/∂x` is the original output if `f!` reads it, and `2x` if `f!` overwrites it
    read!(y, x) = (y[1] = y[1] * x[1]; nothing)
    overwrite!(y, x) = (y[1] = x[1]^2; nothing)
    for (f!, grad) in ((read!, [4.0]), (overwrite!, [6.0]))
        @test ReverseDiff.gradient(u -> u[1] * sum(ReverseDiff.jacobian(f!, [u[1] * 1], x)), [2.0]) == grad
        # an untracked config cannot hold the output, and must not silently drop its tape
        cfg = ReverseDiff.JacobianConfig([2.0], x)
        @test_throws ArgumentError ReverseDiff.gradient(
            u -> u[1] * sum(ReverseDiff.jacobian(f!, [u[1] * 1], x, cfg)), [2.0]
        )
    end
end
