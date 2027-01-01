using ReverseDiff, ForwardDiff, Test, LinearAlgebra, StaticArrays
using Statistics

@test Base.get_extension(ReverseDiff, :StatisticsExt) !== nothing

include("../utils.jl")

x, a, b = rand(3, 3), rand(3, 3), rand(3, 3)
tp = InstructionTape()

function test_arr2num(f, x, tp; ignore_tape_length = false)
    xt = track(copy(x), tp)
    y = f(x)

    # record
    yt = f(xt)
    ReverseDiff.finish!(tp)
    if !ignore_tape_length
        @test length(tp) == 1
    end
    @test abs(value(yt) - y) <= abs(y) * eps(typeof(y))

    # reverse
    ReverseDiff.seed!(yt)
    ReverseDiff.reverse_pass!(tp)
    test_approx(deriv(xt), ForwardDiff.gradient(f, x))

    # forward
    x2 = rand(eltype(x), size(x))
    ReverseDiff.value!(xt, x2)
    ReverseDiff.forward_pass!(tp)
    y = f(x2)
    @test abs(value(yt) - y) <= abs(y) * eps(typeof(y))
    ReverseDiff.value!(xt, x)

    empty!(tp)
    return nothing
end

function test_arr2arr(f, x, tp)
    xt = track(copy(x), tp)
    y = f(x)

    # record
    yt = f(xt)
    @test yt == y
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out = similar(y, (length(y), length(x)))
    ReverseDiff.seeded_reverse_pass!(out, yt, xt, tp)
    test_approx(out, ForwardDiff.jacobian(f, x))

    # forward
    x2 = rand(eltype(x), size(x))
    ReverseDiff.value!(xt, x2)
    ReverseDiff.forward_pass!(tp)
    @test value(yt) == f(x2)
    ReverseDiff.value!(xt, x)

    empty!(tp)
    return nothing
end

function test_arr2arr(f, a, b, tp)
    at, bt = track(copy(a), tp), track(copy(b), tp)
    c = f(a, b)

    ########################################

    # record
    ct = f(at, b)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out = similar(c, (length(c), length(a)))
    ReverseDiff.seeded_reverse_pass!(out, ct, at, tp)
    test_approx(out, ForwardDiff.jacobian(x -> f(x, b), a))

    # forward
    a2 = rand(eltype(a), size(a))
    ReverseDiff.value!(at, a2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a2, b)

    ReverseDiff.value!(at, a)
    empty!(tp)

    ########################################

    # record
    ct = f(a, bt)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out = similar(c, (length(c), length(b)))
    ReverseDiff.seeded_reverse_pass!(out, ct, bt, tp)
    test_approx(out, ForwardDiff.jacobian(x -> f(a, x), b))

    # forward
    b2 = rand(eltype(b), size(b))
    ReverseDiff.value!(bt, b2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a, b2)
    ReverseDiff.value!(bt, b)

    empty!(tp)

    ########################################

    # record
    ct = f(at, bt)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out_a = similar(c, (length(c), length(a)))
    out_b = similar(c, (length(c), length(b)))
    ReverseDiff.seeded_reverse_pass!(out_a, ct, at, tp)
    ReverseDiff.seeded_reverse_pass!(out_b, ct, bt, tp)
    test_approx(out_a, ForwardDiff.jacobian(x -> f(x, b), a))
    test_approx(out_b, ForwardDiff.jacobian(x -> f(a, x), b))

    # forward
    a2, b2 = rand(eltype(a), size(a)), rand(eltype(b), size(b))
    ReverseDiff.value!(at, a2)
    ReverseDiff.value!(bt, b2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a2, b2)
    ReverseDiff.value!(at, a)
    ReverseDiff.value!(bt, b)

    empty!(tp)
    return nothing
end

function test_arr2arr_inplace(f!, f, c, a, b, tp)
    at, bt = track(copy(a), tp), track(copy(b), tp)
    f!(c, a, b)

    ########################################

    # record
    ct = track(c, eltype(c), ReverseDiff.NULL_TAPE)
    f!(ct, at, b)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out = similar(c, (length(c), length(a)))
    ReverseDiff.seeded_reverse_pass!(out, ct, at, tp)
    test_approx(out, ForwardDiff.jacobian(x -> f(x, b), a))

    # forward
    a2 = rand(eltype(a), size(a))
    ReverseDiff.value!(at, a2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a2, b)
    ReverseDiff.value!(at, a)

    empty!(tp)

    ########################################

    # record
    ct = track(c, eltype(c), ReverseDiff.NULL_TAPE)
    f!(ct, a, bt)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out = similar(c, (length(c), length(b)))
    ReverseDiff.seeded_reverse_pass!(out, ct, bt, tp)
    test_approx(out, ForwardDiff.jacobian(x -> f(a, x), b))

    # forward
    b2 = rand(eltype(b), size(b))
    ReverseDiff.value!(bt, b2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a, b2)
    ReverseDiff.value!(bt, b)

    empty!(tp)

    ########################################

    # record
    ct = track(c, eltype(c), ReverseDiff.NULL_TAPE)
    f!(ct, at, bt)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    out_a = similar(c, (length(c), length(a)))
    out_b = similar(c, (length(c), length(b)))
    ReverseDiff.seeded_reverse_pass!(out_a, ct, at, tp)
    ReverseDiff.seeded_reverse_pass!(out_b, ct, bt, tp)
    test_approx(out_a, ForwardDiff.jacobian(x -> f(x, b), a))
    test_approx(out_b, ForwardDiff.jacobian(x -> f(a, x), b))

    # forward
    a2, b2 = rand(eltype(a), size(a)), rand(eltype(b), size(b))
    ReverseDiff.value!(at, a2)
    ReverseDiff.value!(bt, b2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a2, b2)
    ReverseDiff.value!(at, a)
    ReverseDiff.value!(bt, b)

    empty!(tp)
    return nothing
end

for f in (
        sum,
        det,
        mean,
        y -> dot(vec(y), vec(y)),
        y -> vec(y)' * vec(y),
        y -> transpose(vec(y)) * vec(y),
        y -> vec(y)' * ones(length(y)),
        y -> transpose(vec(y)) * ones(length(y)),
        y -> ones(length(y))' * vec(y),
        y -> transpose(ones(length(y))) * vec(y),
    )
    test_println("Array -> Number functions", f)
    test_arr2num(f, x, tp)
end

# PR #227
function norm_hermitian(v)
    A = I - 2 * v * v'
    return norm(A' * A)
end

for f in (
        y -> vec(y)' * Matrix{Float64}(I, length(y), length(y)) * vec(y),
        norm_hermitian,
    )
    test_println("Array -> Number functions", f)
    test_arr2num(f, x, tp, ignore_tape_length = true)
end

for f in (-, inv)
    test_println("Array -> Array functions", f)
    test_arr2arr(f, x, tp)
end

for f in (x -> copy(transpose(x)), x -> copy(adjoint(x)))
    test_println("Array -> Array functions", f)
    test_arr2arr(f, x, tp)
end

for f in (+, -)
    test_println("(Array, Array) -> Array functions", f)
    test_arr2arr(f, a, b, tp)
end

test_println("*(A, B) functions", "*(a, b)")

test_arr2arr(*, a, b, tp)
test_arr2arr_inplace(mul!, *, x, a, b, tp)

for f in (transpose, adjoint)
    test_println("*(A, B) functions", string("*(", f, "(a), b)"))
    test_arr2arr(*, f(a), b, tp)
    test_arr2arr_inplace(mul!, *, x, f(a), b, tp)
    test_println("*(A, B) functions", string("*(a, ", f, "(b))"))
    test_arr2arr(*, a, f(b), tp)
    test_arr2arr_inplace(mul!, *, x, a, f(b), tp)
    test_println("*(A, B) functions", string("*(", f, "(a), ", f, "(b))"))
    test_arr2arr(*, f(a), f(b), tp)
    test_arr2arr_inplace(mul!, *, x, f(a), f(b), tp)
end

test_println("*(A, B) functions", "*(adjoint(a), transpose(b))")
test_arr2arr(*, adjoint(a), transpose(b), tp)
test_arr2arr_inplace(mul!, *, x, adjoint(a), transpose(b), tp)

test_println("*(A, B) functions", "*(transpose(a), adjoint(b))")
test_arr2arr(*, transpose(a), adjoint(b), tp)
test_arr2arr_inplace(mul!, *, x, transpose(a), adjoint(b), tp)

# Prevent regression on https://github.com/JuliaDiff/ReverseDiff.jl/issues/235
A = [1 2; 3 4]; x = [5, 6];
@test ReverseDiff.gradient(y -> sum(y' * A), x) == [3, 7]

# Derivatives w.r.t. structured factors (https://github.com/JuliaDiff/DiffTests.jl/issues/13)
x = rand(3, 3)
# For a structural projection `S`, d(S(Y) * Y) = S(dY) * Y + S(Y) * dY and
# d(Y * S(Y)) = dY * S(Y) + Y * S(dY)
mask(S) = Diagonal(vec(Matrix(S(ones(3, 3)))))
jac_lmul(S) = kron(transpose(x), I(3)) * mask(S) + kron(I(3), Matrix(S(x)))
jac_rmul(S) = kron(transpose(Matrix(S(x))), I(3)) + kron(I(3), x) * mask(S)
for (f, J) in (
        (y -> Diagonal(y) * y, jac_lmul(Diagonal)),
        (y -> UpperTriangular(y) * y, jac_lmul(UpperTriangular)),
        (y -> y * LowerTriangular(y), jac_rmul(LowerTriangular)),
        (y -> transpose(UpperTriangular(transpose(y))) * y, jac_lmul(LowerTriangular)),
        (y -> y * adjoint(LowerTriangular(adjoint(y))), jac_rmul(UpperTriangular)),
    )
    test_println("*(A, B) functions with structured matrices", f)
    test_approx(ReverseDiff.jacobian(f, x), J)
    ctp = ReverseDiff.compile(ReverseDiff.JacobianTape(f, x))
    test_approx(ReverseDiff.jacobian!(ctp, x), J)
end

function test_jacobian(f, x, J)
    test_approx(ReverseDiff.jacobian(f, x), J)
    ctp = ReverseDiff.compile(ReverseDiff.JacobianTape(f, x))
    test_approx(ReverseDiff.jacobian!(ctp, x), J)
    return nothing
end

# Constant structured factors
c = rand(3, 3)
for W in (Diagonal(diag(c)), UpperTriangular(c), LowerTriangular(c), UnitUpperTriangular(c), UnitLowerTriangular(c))
    test_println("*(A, B) functions with structured matrices", typeof(W))
    test_jacobian(y -> W * y, rand(3), Matrix(W))
    test_jacobian(y -> W * y, rand(3, 2), kron(I(2), Matrix(W)))
    test_jacobian(y -> y * W, rand(2, 3), kron(transpose(Matrix(W)), I(2)))
end

# Row vectors
v, V, M = rand(3), rand(2, 1), rand(3, 2)
for f in (transpose, adjoint)
    test_println("*(A, B) functions with row vectors", f)
    for (h, x) in (
            ((f, u) -> u * f(u), rand(3)),
            ((f, u) -> u * f(v), rand(2, 1)),
            ((f, u) -> V * f(u), rand(3)),
            ((f, u) -> f(u) * M, rand(3)),
            ((f, u) -> f(v) * u, rand(3, 2)),
        )
        test_jacobian(u -> h(f, u), x, ReverseDiff.jacobian(u -> h(x -> reshape(x, 1, :), u), x))
    end
end

@testset "`+`/`-` with untracked elements (#175)" begin
    # the diagonal entries are tracked, the off-diagonal zeros are not
    dense(u) = reshape(u[1:9], 3, 3)
    diagreal(u) = Real[u[10], u[11], u[12]]
    E = Matrix(I(9))[:, [1, 5, 9]]
    for (f, J) in (
            (u -> dense(u) + Diagonal(diagreal(u)), [I(9) E]),
            (u -> dense(u) - diagm(diagreal(u)), [I(9) -E]),
            (u -> diagm(diagreal(u)) - dense(u), [-I(9) E]),
            (u -> dense(u) + Real[i == j ? u[9 + i] : 0.0 for i in 1:3, j in 1:3], [I(9) E]),
        )
        test_jacobian(f, rand(12), J)
    end
end

@testset "`StaticArray`s (#153)" begin
    x = rand(2)
    X = rand(2, 2)
    for (sv, sm) in (
            (SVector(1.0, 2.0), SMatrix{2, 2}(1.0, 2.0, 3.0, 4.0)),
            (MVector(1.0, 2.0), MMatrix{2, 2}(1.0, 2.0, 3.0, 4.0)),
            (SizedVector{2}([1.0, 2.0]), SizedMatrix{2, 2}([1.0 3.0; 2.0 4.0])),
            (SVector{2, BigFloat}(1, 2), SMatrix{2, 2, BigFloat}(1, 2, 3, 4)),
        )
        for (f, J) in (
                (u -> sv + u, I(2)),
                (u -> u + sv, I(2)),
                (u -> sv - u, -I(2)),
                (u -> u - sv, I(2)),
                (u -> sm * u, sm),
            )
            test_jacobian(f, x, J)
        end
        for (f, J) in (
                (U -> sm + U, I(4)),
                (U -> U + sm, I(4)),
                (U -> sm - U, -I(4)),
                (U -> U - sm, I(4)),
                (U -> sm * U, kron(I(2), Matrix(sm))),
                (U -> U * sm, kron(transpose(Matrix(sm)), I(2))),
                (U -> U * sv, kron(transpose(Vector(sv)), I(2))),
            )
            test_jacobian(f, X, J)
        end
        # record at another input so that replaying must recompute the static values
        for (f, g) in (
                (u -> sum(abs2, sm * u + sv), u -> 2 * sm' * (sm * u + sv)),
                (u -> sum(abs2, u' * sm), u -> 2 * sm * sm' * u),
                (u -> sum(abs2, transpose(u) * sm), u -> 2 * sm * transpose(sm) * u),
            )
            tp = ReverseDiff.GradientTape(f, rand(2))
            test_approx(ReverseDiff.gradient!(tp, x), g(x))
        end
    end
    for (f, J) in (
            (u -> SVector(u[1], u[2]) + u, 2I(2)),
            (u -> u - SVector(u[1], u[2]), zeros(2, 2)),
            (u -> SMatrix{2, 2}(u[1], u[2], u[1], u[2]) * u, [2x[1] + x[2] x[1]; x[2] x[1] + 2x[2]]),
        )
        test_jacobian(f, x, J)
        tp = ReverseDiff.JacobianTape(f, rand(2))
        test_approx(ReverseDiff.jacobian!(tp, x), J)
    end
end

# zero (co)tangents are strong zeros, as in ChainRulesCore's `@scalar_rule`: only the first column
# (row) of the product is used, while the second meets an `Inf`
const B_INF = [1.0 Inf; 2.0 3.0]
strong_zero_lmul(x) = sum(view(reshape(x, 2, 2) * B_INF, :, 1))
strong_zero_rmul(x) = sum(view(B_INF' * reshape(x, 2, 2), 1, :))
strong_zero_matvec(x) = ([Inf 1.0; 2.0 3.0] * x)[2]
strong_zero_diagonal(x) = sum(view(Diagonal(reshape(x, 2, 2)) * B_INF, :, 1))
strong_zero_upper(x) = sum(view(UpperTriangular(reshape(x, 2, 2)) * B_INF, :, 1))
strong_zero_lower(x) = sum(view(B_INF' * LowerTriangular(reshape(x, 2, 2)), 1, :))
strong_zero_adjoint(x) = sum(x) + 0 * (x' * [Inf, 1.0])
strong_zero_transpose(x) = sum(x) + 0 * (transpose([Inf, 1.0]) * x)
strong_zero_dot(x) = x[1] + 0 * dot(x, [Inf, 1.0])
# the vector's derivative is a matrix product
strong_zero_outer(x) = sum(view(x * [1.0 Inf], :, 1))
function strong_zero_mul!(x)
    y = similar(x)
    mul!(y, [Inf 1.0; 2.0 3.0], x)
    return y[2]
end
# `inv` of a subnormal number overflows to `Inf`
strong_zero_inv(x) = x[1] + 0 * inv(reshape(x, 1, 1))[1]
strong_zero_det(x) = x[4] + 0 * det(reshape(x, 2, 2))
# the seed `x[1]` is zero, but its derivative is not
strong_zero_nested_dot(x) = x[1] * dot(x[2:3], [2.0, 3.0])
# the second column of the right factor is `sqrt` at 0, and its seed is zero
strong_zero_nested_mul(x) = sum(view(reshape(x[1:4], 2, 2) * sqrt.(reshape(x[5:8], 2, 2)), :, 1))
# linear: the seed of `x` is constant, so its derivatives are zeros that meet the `Inf`
strong_zero_nested_const(x) = dot([1.0, 2.0], [Inf 1.0; 2.0 3.0] * x)
# the seed `x[1]` is zero only when the tape is replayed. The scalar `*` needs ForwardDiff's
# `nansafe_mode`, since ForwardDiff forms its partials and the enclosing derivative is `Inf`.
strong_zero_nested_replay(x) = x[1] * sum(reshape(x[2:3] .^ 2, 1, 2) * [Inf 1.0; 1.0 1.0])

@testset "zero (co)tangents are strong zeros" begin
    subnormal = [1.0e-320, 0.0, 0.0, 1.0]
    for (f, x, g) in (
            (strong_zero_lmul, ones(4), [1.0, 1.0, 2.0, 2.0]),
            (strong_zero_rmul, ones(4), [1.0, 2.0, 1.0, 2.0]),
            (strong_zero_matvec, ones(2), [2.0, 3.0]),
            (strong_zero_diagonal, ones(4), [1.0, 0.0, 0.0, 2.0]),
            (strong_zero_upper, ones(4), [1.0, 0.0, 2.0, 2.0]),
            (strong_zero_lower, ones(4), [1.0, 2.0, 0.0, 2.0]),
            (strong_zero_adjoint, ones(2), [1.0, 1.0]),
            (strong_zero_transpose, ones(2), [1.0, 1.0]),
            (strong_zero_dot, ones(2), [1.0, 0.0]),
            (strong_zero_outer, ones(2), [1.0, 1.0]),
            (strong_zero_mul!, ones(2), [2.0, 3.0]),
            (strong_zero_inv, subnormal[1:1], [1.0]),
            (strong_zero_det, subnormal, [0.0, 0.0, 0.0, 1.0]),
        )
        # recorded at a regular input
        x0 = length(x) == 4 ? [1.0, 0.0, 0.0, 1.0] : fill(2.0, length(x))
        test_strong_zero_gradient(f, x, g; x0)
    end

    # a nonzero seed keeps a genuine `Inf`
    @test ReverseDiff.gradient(x -> sum([Inf 1.0] * x), ones(2)) == [Inf, 1.0]

    v = [1.0, 1.0, 2.0, 2.0]
    test_strong_zero_hessian(x -> strong_zero_lmul(x)^2, ones(4), 2 * v * v')
    test_strong_zero_hessian(strong_zero_nested_dot, [0.0, 1.0, 1.0], [0.0 2.0 3.0; 2.0 0.0 0.0; 3.0 0.0 0.0])
    H = zeros(8, 8)
    H[5, 1:2] .= H[1:2, 5] .= 0.5
    H[6, 3:4] .= H[3:4, 6] .= 0.5
    H[5, 5] = H[6, 6] = -0.5
    test_strong_zero_hessian(strong_zero_nested_mul, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], H)
    test_strong_zero_hessian(strong_zero_nested_const, ones(2), zeros(2, 2))
    test_strong_zero_hessian(strong_zero_nested_replay, [0.0, 1.0, 1.0], [0.0 Inf 4.0; Inf 0.0 0.0; 4.0 0.0 0.0])

    # nested products of tracked or `Dual` entries, at regular inputs
    x = [0.7, 1.3, 0.4, 0.9]
    # `+ 3I` would leave the `TrackedArray`s, whose rules are tested
    M = [3.0 0.0; 0.0 3.0]
    for f in (
            y -> sum(reshape(y, 2, 2) * reshape(y, 2, 2)),
            y -> sum(inv(reshape(y, 2, 2) + M)),
            y -> det(reshape(y, 2, 2) + M),
        )
        H = ForwardDiff.hessian(f, x)
        @test ReverseDiff.hessian(f, x) ≈ H
        @test ReverseDiff.hessian!(similar(H), ReverseDiff.HessianTape(f, ones(4)), x) ≈ H
        @test ForwardDiff.jacobian(y -> ReverseDiff.gradient(f, y), x) ≈ H
    end
end
