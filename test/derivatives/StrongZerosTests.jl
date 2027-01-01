using ReverseDiff, ForwardDiff, LinearAlgebra, Test
using ReverseDiff: Contract, strong_mul, strong_tangent_mul, strong_div, seed_mul!, mul_seed!

include("../utils.jl")

const STRONG_OPS = (
    (strong_mul, *),
    (strong_tangent_mul, *),
    (strong_div, /),
)

@testset "values" begin
    for T in (Float32, Float64, BigFloat), c in (T(Inf), T(-Inf), T(NaN))
        @test @inferred(strong_mul(zero(T), c)) == 0
        @test @inferred(strong_tangent_mul(zero(T), c)) == 0
        @test @inferred(strong_tangent_mul(c, zero(T))) == 0
        # only the seed is strong
        @test isnan(strong_mul(c, zero(T)))
        @test @inferred(strong_div(zero(T), T(NaN))) == 0
    end
    @test strong_div(0.0, 0.0) == 0
    @test strong_div(1.0, 0.0) == Inf
    # no reciprocal, which would overflow
    @test strong_div(1.0e-320, 1.0e-320) == 1
    for (f, op) in STRONG_OPS
        @test f(3.0, 2.0) === op(3.0, 2.0)
        @test @inferred(f(3, 2.0f0)) === op(3, 2.0f0)
    end
end

@testset "derivatives" begin
    x = [3.0, 2.0]
    for (f, op) in STRONG_OPS
        g, h = y -> f(y[1], y[2])^2, y -> op(y[1], y[2])^2
        # both arguments, only the first and only the second one are perturbed
        for (u, v) in ((g, h), (y -> f(y[1], 2.0) * y[2], y -> op(y[1], 2.0) * y[2]), (y -> f(3.0, y[2]) * y[1], y -> op(3.0, y[2]) * y[1]))
            @test ForwardDiff.gradient(u, x) ≈ ForwardDiff.gradient(v, x)
            @test ForwardDiff.hessian(u, x) ≈ ForwardDiff.hessian(v, x)
        end
    end
    # an untracked `y` is no `TrackedReal`
    for (f, op) in STRONG_OPS[1:2]
        g, h = y -> f(y[1], y[2])^2, y -> op(y[1], y[2])^2
        @test ReverseDiff.gradient(g, x) ≈ ForwardDiff.gradient(h, x)
        @test ReverseDiff.hessian(g, x) ≈ ForwardDiff.hessian(h, x)
        @test ForwardDiff.jacobian(y -> ReverseDiff.gradient(g, y), x) ≈ ForwardDiff.hessian(h, x)
    end
    @test ReverseDiff.hessian(y -> strong_div(y[1], 2.0)^2, [3.0]) == [0.5;;]

    # the derivative w.r.t. a zero seed is the partial, that w.r.t. the partial is zero
    for ∇ in (ForwardDiff.gradient, ReverseDiff.gradient)
        @test ∇(y -> strong_mul(y[1], y[2]), [0.0, Inf]) == [Inf, 0.0]
        @test ∇(y -> strong_div(y[1], 0.0), [0.0]) == [Inf]
    end
end

# row `i` of the seed is zero where the partials are not finite
@testset "matrix products do not allocate" begin
    allocated(f!::F, C, A, B) where {F} = (f!(C, A, B); @allocated f!(C, A, B))
    S, P = [0.0 1.0; 2.0 3.0], [Inf 2.0; 3.0 4.0]
    C = similar(S)
    @test seed_mul!(C, S, P) == [3.0 4.0; Inf 16.0]
    @test mul_seed!(C, P', S') == [3.0 Inf; 4.0 16.0]
    for Q in (P, ones(2, 2))
        @test allocated(seed_mul!, C, S, Q) == 0
        @test allocated(mul_seed!, C, Q, S) == 0
        @test allocated(mul_seed!, zeros(2), Q, [0.0, 1.0]) == 0
    end
    # an empty sum
    @test seed_mul!(ones(2, 2), zeros(2, 0), zeros(0, 2)) == zeros(2, 2)
end

# `view(x, IdentityUnitRange(r))` has the axes `r`
@testset "offset axes are rejected where indices are shared" begin
    offset(x) = view(x, Base.IdentityUnitRange(2:3))
    v = [1.0, 2.0, 3.0]
    M = ones(2, 2)
    @test_throws ArgumentError seed_mul!(offset(v), M, ones(2))
    @test_throws ArgumentError seed_mul!(zeros(2, 2), offset(v), ones(1, 2))
    @test_throws ArgumentError mul_seed!(zeros(2), M, offset(v))

    bound = CartesianIndex(2)
    input = track(zeros(2), InstructionTape())
    contract = Contract(strong_mul, (Val(1),))
    @test_throws ArgumentError ReverseDiff.contract_increment_deriv!(input, offset(v), contract, (2.0,), bound)
    @test_throws ArgumentError ReverseDiff.diffresult_increment_deriv!(Nothing, input, offset(v), offset(v), 1, bound)
    @test iszero(deriv(input))
end
