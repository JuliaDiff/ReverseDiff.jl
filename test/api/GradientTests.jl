using DiffTests, ForwardDiff, ReverseDiff, StaticArrays, Test, LinearAlgebra

include(joinpath(dirname(@__FILE__), "../utils.jl"))

function test_unary_gradient(f, x)
    test = ForwardDiff.gradient!(DiffResults.GradientResult(x), f, x)

    # without GradientConfig

    test_approx(ReverseDiff.gradient(f, x), DiffResults.gradient(test))

    out = similar(x)
    ReverseDiff.gradient!(out, f, x)
    test_approx(out, DiffResults.gradient(test))

    result = DiffResults.GradientResult(x)
    ReverseDiff.gradient!(result, f, x)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.gradient(result), DiffResults.gradient(test))

    # with GradientConfig

    cfg = ReverseDiff.GradientConfig(x)

    test_approx(ReverseDiff.gradient(f, x, cfg), DiffResults.gradient(test))

    out = similar(x)
    ReverseDiff.gradient!(out, f, x, cfg)
    test_approx(out, DiffResults.gradient(test))

    result = DiffResults.GradientResult(x)
    ReverseDiff.gradient!(result, f, x, cfg)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.gradient(result), DiffResults.gradient(test))

    # with GradientTape

    seedx = rand(eltype(x), size(x))
    tp = ReverseDiff.GradientTape(f, seedx)

    test_approx(ReverseDiff.gradient!(tp, x), DiffResults.gradient(test))

    out = similar(x)
    ReverseDiff.gradient!(out, tp, x)
    test_approx(out, DiffResults.gradient(test))

    result = DiffResults.GradientResult(x)
    ReverseDiff.gradient!(result, tp, x)
    test_approx(DiffResults.value(result), DiffResults.value(test))
    test_approx(DiffResults.gradient(result), DiffResults.gradient(test))

    # with compiled GradientTape

    if length(tp.tape) <= COMPILED_TAPE_LIMIT # otherwise compile time can be crazy
        ctp = ReverseDiff.compile(tp)

        test_approx(ReverseDiff.gradient!(ctp, x), DiffResults.gradient(test))

        out = similar(x)
        ReverseDiff.gradient!(out, ctp, x)
        test_approx(out, DiffResults.gradient(test))

        result = DiffResults.GradientResult(x)
        ReverseDiff.gradient!(result, ctp, x)
        test_approx(DiffResults.value(result), DiffResults.value(test))
        test_approx(DiffResults.gradient(result), DiffResults.gradient(test))
    end
    return nothing
end

function test_ternary_gradient(f, a, b, c)
    test_val = f(a, b, c)
    test_a = ForwardDiff.gradient(x -> f(x, b, c), a)
    test_b = ForwardDiff.gradient(x -> f(a, x, c), b)
    test_c = ForwardDiff.gradient(x -> f(a, b, x), c)

    # without GradientConfig

    ∇a, ∇b, ∇c = ReverseDiff.gradient(f, (a, b, c))
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(similar, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), f, (a, b, c))
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(DiffResults.GradientResult, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), f, (a, b, c))
    test_approx(DiffResults.value(∇a), test_val)
    test_approx(DiffResults.value(∇b), test_val)
    test_approx(DiffResults.value(∇c), test_val)
    test_approx(DiffResults.gradient(∇a), test_a)
    test_approx(DiffResults.gradient(∇b), test_b)
    test_approx(DiffResults.gradient(∇c), test_c)

    # with GradientConfig

    cfg = ReverseDiff.GradientConfig((a, b, c))

    ∇a, ∇b, ∇c = ReverseDiff.gradient(f, (a, b, c), cfg)
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(similar, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), f, (a, b, c), cfg)
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(DiffResults.GradientResult, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), f, (a, b, c), cfg)
    test_approx(DiffResults.value(∇a), test_val)
    test_approx(DiffResults.value(∇b), test_val)
    test_approx(DiffResults.value(∇c), test_val)
    test_approx(DiffResults.gradient(∇a), test_a)
    test_approx(DiffResults.gradient(∇b), test_b)
    test_approx(DiffResults.gradient(∇c), test_c)

    # with GradientTape

    tp = ReverseDiff.GradientTape(f, (rand(eltype(a), size(a)), rand(eltype(b), size(b)), rand(eltype(c), size(c))))

    ∇a, ∇b, ∇c = ReverseDiff.gradient!(tp, (a, b, c))
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(similar, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), tp, (a, b, c))
    test_approx(∇a, test_a)
    test_approx(∇b, test_b)
    test_approx(∇c, test_c)

    ∇a, ∇b, ∇c = map(DiffResults.GradientResult, (a, b, c))
    ReverseDiff.gradient!((∇a, ∇b, ∇c), tp, (a, b, c))
    test_approx(DiffResults.value(∇a), test_val)
    test_approx(DiffResults.value(∇b), test_val)
    test_approx(DiffResults.value(∇c), test_val)
    test_approx(DiffResults.gradient(∇a), test_a)
    test_approx(DiffResults.gradient(∇b), test_b)
    test_approx(DiffResults.gradient(∇c), test_c)

    # with compiled GradientTape

    if length(tp.tape) <= COMPILED_TAPE_LIMIT # otherwise compile time can be crazy
        ctp = ReverseDiff.compile(tp)

        ∇a, ∇b, ∇c = ReverseDiff.gradient!(ctp, (a, b, c))
        test_approx(∇a, test_a)
        test_approx(∇b, test_b)
        test_approx(∇c, test_c)

        ∇a, ∇b, ∇c = map(similar, (a, b, c))
        ReverseDiff.gradient!((∇a, ∇b, ∇c), ctp, (a, b, c))
        test_approx(∇a, test_a)
        test_approx(∇b, test_b)
        test_approx(∇c, test_c)

        ∇a, ∇b, ∇c = map(DiffResults.GradientResult, (a, b, c))
        ReverseDiff.gradient!((∇a, ∇b, ∇c), ctp, (a, b, c))
        test_approx(DiffResults.value(∇a), test_val)
        test_approx(DiffResults.value(∇b), test_val)
        test_approx(DiffResults.value(∇c), test_val)
        test_approx(DiffResults.gradient(∇a), test_a)
        test_approx(DiffResults.gradient(∇b), test_b)
        test_approx(DiffResults.gradient(∇c), test_c)
    end
    return nothing
end

# issue https://github.com/JuliaDiff/ReverseDiff.jl/issues/140
nested_array_mul_140(x) = sum(sum(x[1] * [[x[2], x[3]]]))
test_println("Issue #140", nested_array_mul_140)
test_unary_gradient(nested_array_mul_140, [1.0, 2.0, 1.0, -2.4, 4.0])

for f in DiffTests.MATRIX_TO_NUMBER_FUNCS
    test_println("MATRIX_TO_NUMBER_FUNCS", f)
    test_unary_gradient(f, rand(5, 5))
end

for f in DiffTests.VECTOR_TO_NUMBER_FUNCS
    test_println("VECTOR_TO_NUMBER_FUNCS", f)
    test_unary_gradient(f, rand(5))
end

# PR #227
norm_hermitian1(v) = (A = I - 2 * v * v'; norm(A' * A))
norm_hermitian2(v) = (A = I - 2 * v * transpose(v); norm(transpose(A) * A))
norm_hermitian3(v) = (A = I - 2 * v * collect(v'); norm(collect(A') * A))
norm_hermitian4(v) = (A = I - 2 * v * v'; norm(transpose(A) * A))
norm_hermitian5(v) = (A = I - 2 * v * transpose(v); norm(A' * A))
norm_hermitian6(v) = (A = (v'v) * I - 2 * v * v'; norm(A' * A))

for f in (
        norm_hermitian1, norm_hermitian2, norm_hermitian3,
        norm_hermitian4, norm_hermitian5, norm_hermitian6,
    )
    test_println("VECTOR_TO_NUMBER_FUNCS", f)
    test_unary_gradient(f, rand(5))
end

for f in DiffTests.TERNARY_MATRIX_TO_NUMBER_FUNCS
    test_println("TERNARY_MATRIX_TO_NUMBER_FUNCS", f)
    test_ternary_gradient(f, rand(5, 5), rand(5, 5), rand(5, 5))
end

# logical indices, which are only normalized when the instruction is executed
getindex_logical(x) = sum(abs2, x[[true, false, true, false, true]])
getindex_logical_bitvector(x) = sum(abs2, x[BitVector([false, true, true, false, true])])
getindex_logical_rows(m) = sum(abs2, m[[true, false, true, false, true], :])
getindex_logical_mask(m) = sum(abs2, m[isodd.(LinearIndices(m))])

# issue #281
view_intermediate(x) = sum(abs2, view(2 .* x, 2:4))
view_and_parent(x) = sum(view(x, 2:4)) + 3 * sum(x)
view_overlapping(x) = sum(view(x, 1:4)) * sum(view(x, 3:5))
view_nested(x) = sum(abs2, view(view(x, 1:4), 2:3))
view_logical(x) = sum(abs2, view(x, [true, false, true, false, true]))
view_dot(x) = dot(view(x, 1:3), view(x, 3:5))
view_cartesian(m) = sum(abs2, view(m, 1:2, :))
view_strided(m) = sum(abs2, view(m, :, 2:3)' * view(m, :, 1:2))

for f in (
        getindex_logical, getindex_logical_bitvector, view_intermediate, view_and_parent,
        view_overlapping, view_nested, view_logical, view_dot,
    )
    test_println("VECTOR_TO_NUMBER_FUNCS", f)
    test_unary_gradient(f, rand(5))
end

for f in (getindex_logical_rows, getindex_logical_mask, view_cartesian, view_strided)
    test_println("MATRIX_TO_NUMBER_FUNCS", f)
    test_unary_gradient(f, rand(5, 5))
end

############################################################

@testset "`float` keeps the tape (#107, #276)" begin
    @testset "`TrackedReal`" begin
        g(x) = float(x[1])^3 * x[2]
        @test ReverseDiff.gradient(g, [2.0, 3.0]) == [36.0, 8.0]
        @test ReverseDiff.gradient(g, Rational{Int}[2 // 1, 3 // 1]) == [36, 8]
    end

    @testset "`TrackedArray`" begin
        g(x) = sum((float(x)::ReverseDiff.TrackedArray) .^ 3)
        @test ReverseDiff.gradient(g, [2.0, 3.0]) == [12.0, 27.0]
        @test ReverseDiff.gradient(g, Rational{Int}[2 // 1, 3 // 1]) == [12, 27]
    end

    @testset "replaying a recorded tape" begin
        g(x) = float(x[1])^3 * x[2]
        tape = ReverseDiff.GradientTape(g, Rational{Int}[2 // 1, 3 // 1])
        @test ReverseDiff.gradient!(tape, Rational{Int}[2 // 1, 3 // 1]) == [36, 8]
        @test ReverseDiff.gradient!(tape, Rational{Int}[1 // 1, 4 // 1]) == [12, 1]

        ga(x) = sum(float(x) .^ 3)
        tape = ReverseDiff.GradientTape(ga, Rational{Int}[2 // 1, 3 // 1])
        @test ReverseDiff.gradient!(tape, Rational{Int}[2 // 1, 3 // 1]) == [12, 27]
        @test ReverseDiff.gradient!(tape, Rational{Int}[1 // 1, 4 // 1]) == [3, 48]
    end
end

############################################################################################

# Top level, not inside the `@testset`: closures would change the inlining decisions.
f269(x) = sum(abs2, x)

function value_and_gradient269!(grad, tape, x)
    result = DiffResults.MutableDiffResult(zero(eltype(x)), (grad,))
    result = ReverseDiff.gradient!(result, tape, x)
    return DiffResults.value(result), DiffResults.gradient(result)
end

nested269!(grad, tape, x) = (y = value_and_gradient269!(grad, tape, x)[1]; (y, grad))

@testset "primal value survives inlining into a caller (#269)" begin
    x = [3.0, 5.0]
    tape = ReverseDiff.GradientTape(f269, x)
    for t in (tape, ReverseDiff.compile(tape))
        @test nested269!(similar(x), t, x) == (34.0, [6.0, 10.0])
    end
end

############################################################################################

f251(x) = sum(abs2, x)

# An `MVector` gives an `ImmutableDiffResult` with a writable gradient buffer; an `SVector`
# buffer cannot be written to at all.
@testset "primal value of an immutable result (#251)" begin
    x = MVector{2}(3.0, 5.0)
    value, grad = 34.0, [6.0, 10.0]

    # `GradientResult` aliases its argument as the gradient buffer, so pass a copy.
    result = ReverseDiff.gradient!(DiffResults.GradientResult(MVector(x)), f251, x)
    @test result isa DiffResults.ImmutableDiffResult
    @test DiffResults.value(result) == value
    @test DiffResults.gradient(result) == grad

    tape = ReverseDiff.GradientTape(f251, x)
    for t in (tape, ReverseDiff.compile(tape))
        result = ReverseDiff.gradient!(DiffResults.GradientResult(MVector(x)), t, x)
        @test DiffResults.value(result) == value
        @test DiffResults.gradient(result) == grad
    end
end

g251(x, y) = sum(abs2, x) + sum(abs2, y)

@testset "primal value of immutable results in a tuple (#251)" begin
    x, y = MVector{2}(3.0, 5.0), MVector{2}(2.0, 4.0)
    value, grads = 54.0, ([6.0, 10.0], [4.0, 8.0])

    result = (DiffResults.GradientResult(MVector(x)), DiffResults.GradientResult(MVector(y)))
    result = ReverseDiff.gradient!(result, g251, (x, y))
    @test all(r -> r isa DiffResults.ImmutableDiffResult, result)
    @test map(DiffResults.value, result) == (value, value)
    @test map(DiffResults.gradient, result) == grads

    tape = ReverseDiff.GradientTape(g251, (x, y))
    for t in (tape, ReverseDiff.compile(tape))
        result = (DiffResults.GradientResult(MVector(x)), DiffResults.GradientResult(MVector(y)))
        result = ReverseDiff.gradient!(result, t, (x, y))
        @test map(DiffResults.value, result) == (value, value)
        @test map(DiffResults.gradient, result) == grads
    end

    # a result tuple that does not match the input tuple is rejected by dispatch
    @test_throws MethodError ReverseDiff.gradient!((MVector(x),), g251, (x, y))
    @test_throws MethodError ReverseDiff.gradient!((MVector(x), MVector(y), MVector(x)), g251, (x, y))
end

############################################################################################

# The output does not depend on the input, so it is recorded untracked and all derivatives
# are zero.
f_untracked(x) = 1.0
g_untracked(x, y) = 2.0

@testset "output that does not depend on the input" begin
    x, y = rand(3), rand(2)

    @test ReverseDiff.gradient(f_untracked, x) == zeros(3)
    @test ReverseDiff.gradient(g_untracked, (x, y)) == (zeros(3), zeros(2))

    result = ReverseDiff.gradient!(DiffResults.GradientResult(x), f_untracked, x)
    @test DiffResults.value(result) == 1.0
    @test DiffResults.gradient(result) == zeros(3)

    result = (DiffResults.GradientResult(x), DiffResults.GradientResult(y))
    result = ReverseDiff.gradient!(result, g_untracked, (x, y))
    @test map(DiffResults.value, result) == (2.0, 2.0)
    @test map(DiffResults.gradient, result) == (zeros(3), zeros(2))

    tape = ReverseDiff.GradientTape(g_untracked, (x, y))
    for t in (tape, ReverseDiff.compile(tape))
        @test ReverseDiff.gradient!(t, (x, y)) == (zeros(3), zeros(2))
        @test ReverseDiff.gradient!((similar(x), similar(y)), t, (x, y)) == (zeros(3), zeros(2))
    end

    # a result that does not match the input tuple is rejected by dispatch, as when tracked
    @test_throws MethodError ReverseDiff.gradient!((similar(x),), g_untracked, (x, y))
    @test_throws MethodError ReverseDiff.gradient!(similar(x), g_untracked, (x, y))
    @test_throws MethodError ReverseDiff.gradient!(similar(x), g251, (x, y))
    @test_throws MethodError ReverseDiff.gradient!(DiffResults.GradientResult(x), g251, (x, y))
end

############################################################################################

@testset "arrays with non-concrete eltype (#264)" begin
    # the MWE from the issue
    f(u) = last((Real[1.0, 2.0] * u[], u[]))
    @test ReverseDiff.gradient(f, [2.0]) == [1.0]

    # each operator reaches a different propagation path
    @test ReverseDiff.gradient(u -> sum(Real[1.0, 2.0] .* u[]), [2.0]) == [3.0]
    @test ReverseDiff.gradient(u -> sum(Real[1.0, 2.0] .+ u[]), [2.0]) == [2.0]
    @test ReverseDiff.gradient(u -> sum(Real[1.0, 2.0] .- u[]), [2.0]) == [-2.0]
    @test ReverseDiff.gradient(u -> sum(u[] .- Real[1.0, 2.0]), [2.0]) == [2.0]
    @test ReverseDiff.gradient(u -> sum(Real[1.0, 2.0] ./ u[]), [2.0]) == [-0.75]
    @test ReverseDiff.gradient(u -> sum(u[] ./ Real[1.0, 2.0]), [2.0]) == [1.5]

    # tracked elements must still accumulate, including when one input repeats
    @test ReverseDiff.gradient(u -> sum(Real[u[1], u[2]] .* 2.0), [2.0, 3.0]) == [2.0, 2.0]
    @test ReverseDiff.gradient(u -> sum(Real[u[1], u[1]] .* 2.0), [2.0, 3.0]) == [4.0, 0.0]

    # mixed tracked/untracked elements, and `Any` eltype
    @test ReverseDiff.gradient(u -> sum(Real[3.0, u[2]] .* 2.0), [2.0, 3.0]) == [0.0, 2.0]
    @test ReverseDiff.gradient(u -> sum(2.0 .- Real[3.0, u[2]]), [2.0, 3.0]) == [0.0, -1.0]
    @test ReverseDiff.gradient(u -> sum(Any[3.0, u[2]] .* 2.0), [2.0, 3.0]) == [0.0, 2.0]

    # linalg, the other APIs, and tape replay
    A = Real[1.0 2.0; 3.0 4.0]
    @test ReverseDiff.gradient(u -> sum(A * u), [1.0, 2.0]) == [4.0, 6.0]
    @test ReverseDiff.jacobian(u -> A * u, [1.0, 2.0]) == [1.0 2.0; 3.0 4.0]
    @test ReverseDiff.hessian(u -> sum((A * u) .^ 2), [1.0, 2.0]) == 2 * (A' * A)

    tape = ReverseDiff.GradientTape(u -> sum(A * u), [1.0, 2.0])
    @test ReverseDiff.gradient!(tape, [5.0, 6.0]) == [4.0, 6.0]

    # `@grad` rules propagate to non-concrete eltype inputs (#145)
    @test ReverseDiff.gradient(x -> sum([Real[x[1], x[2]]; x[3]]), [1.0, 2.0, 3.0]) == [1.0, 1.0, 1.0]
    @test ReverseDiff.gradient(x -> sum([Any[x[1], x[2]]; x[3]]), [1.0, 2.0, 3.0]) == [1.0, 1.0, 1.0]
    @test ReverseDiff.gradient(x -> sum([Real[5.0, x[2]]; x[3]]), [1.0, 2.0, 3.0]) == [0.0, 1.0, 1.0]
    @test ReverseDiff.gradient(x -> sum([Real[x[1], x[2]] x[3] * ones(2)]), [1.0, 2.0, 3.0]) == [1.0, 1.0, 2.0]
end

############################################################################################

@testset "indexing a zero-dimensional `TrackedArray` (#126)" begin
    # the MWE from the issue
    @test ReverseDiff.gradient(x -> x[], fill(1.0)) == fill(1.0)

    # `t[]`, `t[1]` and `t[CartesianIndex()]` are the same element
    @test ReverseDiff.gradient(x -> x[]^3, fill(2.0)) == fill(12.0)
    @test ReverseDiff.gradient(x -> x[1]^3, fill(2.0)) == fill(12.0)
    @test ReverseDiff.gradient(x -> x[CartesianIndex()]^3, fill(2.0)) == fill(12.0)

    # the other APIs, and tape replay
    @test ReverseDiff.jacobian(x -> fill(x[]^2), fill(3.0)) == fill(6.0, 1, 1)
    @test ReverseDiff.hessian(x -> x[]^3, fill(2.0)) == fill(12.0, 1, 1)

    tape = ReverseDiff.GradientTape(x -> x[]^3, fill(2.0))
    @test ReverseDiff.gradient!(tape, fill(4.0)) == fill(48.0)
    @test ReverseDiff.gradient!(ReverseDiff.compile(tape), fill(4.0)) == fill(48.0)
end

############################################################################################

@testset "reductions with `dims` over mixed tracked reals (#172)" begin
    # `x[i]` has an origin and `2 * x[i]` has none, so the eltype leaves it free
    mixed(x) = map(i -> isodd(i) ? x[i] : 2 * x[i], eachindex(x))

    @test ReverseDiff.gradient(x -> sum(sum(mixed(x); dims = 1)), [1.0, 2.0]) == [1.0, 2.0]
    @test ReverseDiff.gradient(x -> sum(prod(mixed(x); dims = 1)), [3.0, 5.0]) == [10.0, 6.0]
    @test ReverseDiff.gradient(
        x -> sum(sum(reshape(mixed(x), 2, 2); dims = 2)),
        [1.0, 2.0, 3.0, 4.0]
    ) == [1.0, 2.0, 1.0, 2.0]
    @test ReverseDiff.hessian(x -> sum(sum(mixed(x); dims = 1))^2, [1.0, 2.0]) ==
        [2.0 4.0; 4.0 8.0]

    # `prod` is nonlinear, so a replay reusing stale values would be caught here
    tape = ReverseDiff.GradientTape(x -> sum(prod(mixed(x); dims = 1)), [3.0, 5.0])
    @test ReverseDiff.gradient!(tape, [5.0, 6.0]) == [12.0, 10.0]
    @test ReverseDiff.gradient!(ReverseDiff.compile(tape), [5.0, 6.0]) == [12.0, 10.0]

    # an abstract eltype reaches a different reduction path
    @test ReverseDiff.gradient(x -> sum(sum(Real[x[1], 2 * x[2]]; dims = 1)), [1.0, 2.0]) ==
        [1.0, 2.0]
    @test ReverseDiff.gradient(x -> sum(sum(Any[x[1], 2 * x[2]]; dims = 1)), [1.0, 2.0]) ==
        [1.0, 2.0]
end

############################################################################################

@testset "in-place `mul!` into a preallocated buffer (#171)" begin
    function tensor_conv!(est, W, H)
        L = size(W, 3)
        T = size(H, 2)
        @. est = 0
        for lag in 0:(L - 1)
            @views mul!(est[:, (lag + 1):T], W[:, :, lag + 1]', H[:, 1:(T - lag)], 1, 1)
        end
        return est
    end
    loss(est, W, H) = sum(abs2, tensor_conv!(est, W, H))

    W = rand(2, 3, 2)
    H = rand(2, 5)
    f(W, H) = loss(similar(W, promote_type(eltype(W), eltype(H)), 3, 5), W, H)

    gW = ForwardDiff.gradient(W -> f(W, H), W)
    gH = ForwardDiff.gradient(H -> f(W, H), H)
    test_approx(ReverseDiff.gradient(W -> f(W, H), W), gW)
    foreach(test_approx, ReverseDiff.gradient(f, (W, H)), (gW, gH))

    # tape replay
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, (W, H)))
    foreach(test_approx, ReverseDiff.gradient!(map(similar, (W, H)), tape, (W, H)), (gW, gH))

    # a `Float64` buffer throws instead of zeroing the gradient
    @test_throws ArgumentError ReverseDiff.gradient(W -> loss(zeros(3, 5), W, H), W)
end

############################################################################################

deepcopy_real(x) = deepcopy(x[1]) * deepcopy(x[2])
deepcopy_vector(x) = prod(deepcopy([x[1], x[2]]))
deepcopy_tuple(x) = prod(deepcopy((x[1], x[2])))
deepcopy_namedtuple(x) = (y = deepcopy((; a = x[1], b = x[2])); y.a * y.b)
deepcopy_array(x) = prod(deepcopy(x))
deepcopy_aliased(x) = x[1] * x[2] + x[1] - deepcopy((x[1],))[1]

@testset "`deepcopy` keeps the tape (#327)" begin
    for f in (
            deepcopy_real, deepcopy_vector, deepcopy_tuple, deepcopy_namedtuple, deepcopy_array,
            deepcopy_aliased,
        )
        @test ReverseDiff.gradient(f, [3.0, 4.0]) == [4.0, 3.0]
        tape = ReverseDiff.GradientTape(f, [3.0, 4.0])
        for t in (tape, ReverseDiff.compile(tape))
            @test ReverseDiff.gradient!(t, [5.0, 2.0]) == [2.0, 5.0]
        end
    end
end

@testset "`deepcopy` of a tape is independent (#327)" begin
    tape = ReverseDiff.GradientTape(x -> sum(abs2, x), [3.0, 4.0])
    for t in (tape, ReverseDiff.compile(tape))
        copied = deepcopy(t)
        @test ReverseDiff.gradient!(copied, [1.0, 2.0]) == [2.0, 4.0]
        @test ReverseDiff.gradient!(t, [5.0, 6.0]) == [10.0, 12.0]
        @test ReverseDiff.gradient!(copied, [1.0, 2.0]) == [2.0, 4.0]

        # aliased tapes stay aliased
        copied = deepcopy((t, t))
        @test copied[1] === copied[2]
        @test ReverseDiff.gradient!(copied[1], [1.0, 2.0]) == [2.0, 4.0]
    end
end

@testset "arrays of outer tracked numbers in a nested gradient (#45)" begin
    x = [1.0, 2.0]
    nested(c) = ReverseDiff.gradient(u -> sum(ReverseDiff.gradient(y -> dot(y .* y, c(u)), u)), x)
    nested_sub(c) = ReverseDiff.gradient(u -> sum(ReverseDiff.gradient(y -> sum(abs2, y - c(u)), u)), x)

    # constants in an array of plain numbers
    @test nested(u -> [3.0, 5.0]) == [6.0, 10.0]
    @test nested_sub(u -> [3.0, 5.0]) == [2.0, 2.0]

    # tracked numbers without a tape can be constants, or depend on `u` like the gradient `u` of
    # `h`, so they must not be taken for constants
    constants(u) = copyto!(similar(u), [3.0, 5.0])
    h(u) = z -> sum(z .* z .* u) / 2
    dependent(u) = ReverseDiff.gradient!(similar(u), h(u), [1.0, 1.0])
    for c in (constants, dependent)
        @test_throws ArgumentError nested(c)
        @test_throws "use an array of plain numbers instead" nested(c)
        @test_throws "use an array of plain numbers instead" nested_sub(c)
    end
end
