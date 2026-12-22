using ReverseDiff

using DiffRules
using ForwardDiff
using LogExpFunctions
using NaNMath
using SpecialFunctions

using Test

include(joinpath(dirname(@__FILE__), "../utils.jl"))

x, a, b = rand(3)
tp = InstructionTape()
int_range = 1:10

function test_forward(f, x, tp::InstructionTape, fsym::Symbol)
    xt = ReverseDiff.TrackedReal(x, zero(x), tp)
    y = f(x)

    # record
    yt = f(xt)
    @test yt == y
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    ReverseDiff.seed!(yt)
    ReverseDiff.reverse_pass!(tp)
    @test deriv(xt) == ForwardDiff.derivative(f, x)

    # forward
    x2 = modify_input(fsym, rand())
    ReverseDiff.value!(xt, x2)
    ReverseDiff.forward_pass!(tp)
    @test value(yt) == f(x2)
    ReverseDiff.value!(xt, x)

    empty!(tp)
    return nothing
end

function test_forward(f, a, b, tp)
    at = ReverseDiff.TrackedReal(a, 0.0, tp)
    bt = ReverseDiff.TrackedReal(b, 0.0, tp)
    c = f(a, b)

    ########################################

    # record
    ct = f(at, b)
    @test ct == c
    ReverseDiff.finish!(tp)
    @test length(tp) == 1

    # reverse
    ReverseDiff.seed!(ct)
    ReverseDiff.reverse_pass!(tp)
    test_approx(deriv(at), ForwardDiff.derivative(x -> f(x, b), a); nans = true)
    ReverseDiff.unseed!(at)

    # forward
    a2 = isa(a, Int) ? rand(int_range) : rand()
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
    ReverseDiff.seed!(ct)
    ReverseDiff.reverse_pass!(tp)
    test_approx(deriv(bt), ForwardDiff.derivative(x -> f(a, x), b); nans = true)
    ReverseDiff.unseed!(bt)

    # forward
    b2 = isa(b, Int) ? rand(int_range) : rand()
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
    ReverseDiff.seed!(ct)
    ReverseDiff.reverse_pass!(tp)
    grads = ForwardDiff.gradient(x -> f(x[1], x[2]), [a, b])
    test_approx(deriv(at), grads[1]; nans = true)
    test_approx(deriv(bt), grads[2]; nans = true)

    # forward
    a2 = isa(a, Int) ? rand(int_range) : rand()
    b2 = isa(b, Int) ? rand(int_range) : rand()
    ReverseDiff.value!(at, a2)
    ReverseDiff.value!(bt, b2)
    ReverseDiff.forward_pass!(tp)
    @test value(ct) == f(a2, b2)
    ReverseDiff.value!(bt, a)
    ReverseDiff.value!(bt, b)

    empty!(tp)
    return nothing
end

function test_skip(f, x, tp)
    xt = ReverseDiff.TrackedReal(x, zero(x), tp)
    y = f(x)
    yt = f(xt)
    @test yt == y
    @test isempty(take_recorded!(tp))
    return nothing
end

function test_skip(f, a, b, tp)
    at = ReverseDiff.TrackedReal(a, zero(a), tp)
    bt = ReverseDiff.TrackedReal(b, zero(b), tp)
    c = f(a, b)

    ct = f(at, b)
    @test ct == c
    @test isempty(take_recorded!(tp))

    ct = f(a, bt)
    @test ct == c
    @test isempty(take_recorded!(tp))

    ct = f(at, bt)
    @test ct == c
    @test isempty(take_recorded!(tp))
    return nothing
end

for (M, f, arity) in DiffRules.diffrules(; filter_modules = nothing)
    # ensure that function is defined
    if !(isdefined(@__MODULE__, M) && isdefined(getfield(@__MODULE__, M), f))
        error("$M.$f is not available")
    end
    (M, f) in ReverseDiff.SKIPPED_DIFFRULES && continue
    if arity == 1
        test_println("forward-mode unary scalar functions", string(M, ".", f))
        test_forward(eval(:($M.$f)), modify_input(f, x), tp, f)
    elseif arity == 2
        f in SKIPPED_BINARY_SCALAR_TESTS && continue
        test_println("forward-mode binary scalar functions", f)
        test_forward(eval(:($M.$f)), a, b, tp)
    end
end

INT_ONLY_FUNCS = (:iseven, :isodd)

for f in ReverseDiff.SKIPPED_UNARY_SCALAR_FUNCS
    test_println("SKIPPED_UNARY_SCALAR_FUNCS", f)
    n = modify_input(f, x)
    n = in(f, INT_ONLY_FUNCS) ? ceil(Int, n) : n
    test_skip(eval(f), n, tp)
end

for f in ReverseDiff.SKIPPED_BINARY_SCALAR_FUNCS
    test_println("SKIPPED_BINARY_SCALAR_FUNCS", f)
    test_skip(eval(f), a, b, tp)
end

# zero (co)tangents are strong zeros, as in ChainRulesCore's `@scalar_rule`
@testset "zero (co)tangents are strong zeros" begin
    # an unused intermediate still has its instruction replayed
    test_strong_zero_gradient(x -> (sqrt(x[1]); x[1]), [0.0], [1.0])
    test_strong_zero_gradient(x -> x[1] + 0 * sqrt(x[1]), [0.0], [1.0])
    test_strong_zero_gradient(x -> x[1] + 0 * (x[1] / x[2]), [1.0, 0.0], [1.0, 0.0])
    test_strong_zero_gradient(x -> x[1] + 0 * (x[1] / 0.0), [1.0], [1.0])
    test_strong_zero_gradient(x -> x[1] + 0 * (1.0 / x[2]), [1.0, 0.0], [1.0, 0.0])

    # a nonzero seed keeps a genuine singularity
    @test ReverseDiff.gradient(x -> sqrt(x[1]), [0.0]) == [Inf]

    @test ReverseDiff.jacobian(x -> [x[1], sqrt(x[2])], [1.0, 0.0]) == [1.0 0.0; 0.0 Inf]
    test_strong_zero_hessian(x -> x[1]^2 + 0 * sqrt(x[2]), [1.0, 0.0], [2.0 0.0; 0.0 0.0])

    # the seed `x[1]` of `sqrt`'s partial is zero, but its derivative is not
    test_strong_zero_hessian(x -> x[1] * sqrt(x[2]), [0.0, 1.0], [0.0 0.5; 0.5 0.0])

    # the seed of `exp` is `Inf`, but its partial does not depend on `x[2]`. ForwardDiff over
    # ReverseDiff needs `nansafe_mode`, since ForwardDiff differentiates `sqrt`'s partial.
    f(x) = x[2]^2 + sqrt(exp(x[1]) - 1)
    for H in (ReverseDiff.hessian(f, [0.0, 1.0]), ForwardDiff.jacobian(y -> ReverseDiff.gradient(f, y), [0.0, 1.0]))
        @test H[1, 2] == H[2, 1] == 0
        @test H[2, 2] == 2
    end
end
