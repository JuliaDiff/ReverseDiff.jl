using ReverseDiff: InstructionTape, GradientConfig, JacobianConfig, HessianConfig,
    value, deriv, tape, valtype,
    derivtype, track, track!

using Random

const COMPILED_TAPE_LIMIT = 5000

# These functions would require special arguments (e.g., integers)
const SKIPPED_BINARY_SCALAR_TESTS = Symbol[:polygamma, :ldexp, :rem2pi]

# make RNG deterministic, and thus make result inaccuracies
# deterministic so we don't have to retune EPS for arbitrary inputs
Random.seed!(1)

test_println(kind, f, pad = "  ") = println(pad, "testing $(kind): `$(f)`...")

@inline test_approx(A, B, _atol = 1.0e-5; nans::Bool = false) = @test isapprox(A, B; atol = _atol, nans = nans)

# finish recording onto `tp`, return the recorded instructions, and start recording again
function take_recorded!(tp::InstructionTape)
    instructions = copy(ReverseDiff.instructions(ReverseDiff.finish!(tp)))
    empty!(tp)
    return instructions
end

tracked_is(a, b) = value(a) === value(b) && deriv(a) === deriv(b) && tape(a) === tape(b)
tracked_is(a::AbstractArray, b::AbstractArray) = all(map(tracked_is, a, b))
tracked_is(a::Tuple, b::Tuple) = all(map(tracked_is, a, b))

# ensure that input is in domain of function
# here `x` is a scalar or array generated with `rand(dims...)`, i.e., values of `x`
# are between 0 and 1
function modify_input(f, x)
    return if in(f, (:asec, :acsc, :asecd, :acscd, :acosh, :acoth))
        x .+ one(eltype(x))
    elseif f in (:log1mexp, :log2mexp, :logitexp, :logit1mexp)
        x .- one(eltype(x))
    else
        x
    end
end

# zero seeds are strong zeros. The tapes are recorded at `x0`, where the partials should be
# finite, so that their replays have to recompute them.
function test_strong_zero_gradient(f, x, g; x0 = fill(2.0, length(x)))
    @test ReverseDiff.gradient(f, x) == g
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, x0))
    @test ReverseDiff.gradient!(tape, x) == g
    return nothing
end

function test_strong_zero_hessian(f, x, H; x0 = fill(2.0, length(x)))
    @test ReverseDiff.hessian(f, x) == H
    tape = ReverseDiff.compile(ReverseDiff.HessianTape(f, x0))
    @test ReverseDiff.hessian!(similar(H), tape, x) == H
    # ForwardDiff over ReverseDiff puts `Dual`s instead of `TrackedReal`s on the tape
    @test ForwardDiff.jacobian(y -> ReverseDiff.gradient(f, y), x) == H
    return nothing
end
