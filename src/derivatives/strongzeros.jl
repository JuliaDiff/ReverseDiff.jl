#=
A zero seed is a strong zero, as zero (co)tangents are in ChainRulesCore's `@scalar_rule`: its
product with a partial derivative is zero even if the partial is not finite.

Only the value is strong: in an enclosing differentiation, the derivative w.r.t. the seed is
still the partial. The derivative w.r.t. the partial multiplies the seed by another (co)tangent,
and a zero in either of them is strong.
=#

# `x`, or its zero if `seed` is zero
@inline function strong_zero(x, seed)
    if isbitstype(typeof(x))
        # branch-free, so loops over seeds stay vectorizable
        return ifelse(iszero(seed), zero(x), x)
    else
        # `zero(x)` allocates for, e.g., `BigFloat`
        return iszero(seed) ? zero(x) : x
    end
end

# `seed * partial`, zero if `seed` is
@inline strong_mul(seed::Real, partial::Real) = seed * strong_zero(partial, seed)

# `seed / y`, zero if `seed` is. `y` is an untracked argument, so it is no `TrackedReal`, but an
# enclosing `ForwardDiff` differentiation can make it a `Dual`.
@inline strong_div(seed::Real, y::Real) = strong_zero(seed / y, seed)

# the product of two (co)tangents, zero if either of them is
@inline strong_tangent_mul(a::Real, b::Real) = strong_zero(a, b) * strong_zero(b, a)

##########
# `Dual` #
##########

ForwardDiff.@define_binary_dual_op(
    strong_mul,
    Dual{Txy}(
        strong_mul(x.value, y.value),
        map(
            (dx, dy) -> strong_mul(dx, y.value) + strong_tangent_mul(x.value, dy),
            x.partials.values, y.partials.values
        ),
    ),
    Dual{Tx}(strong_mul(x.value, y), map(dx -> strong_mul(dx, y), x.partials.values)),
    Dual{Ty}(strong_mul(x, y.value), map(dy -> strong_tangent_mul(x, dy), y.partials.values)),
)

ForwardDiff.@define_binary_dual_op(
    strong_tangent_mul,
    Dual{Txy}(
        strong_tangent_mul(x.value, y.value),
        map(
            (dx, dy) -> strong_tangent_mul(dx, y.value) + strong_tangent_mul(x.value, dy),
            x.partials.values, y.partials.values
        ),
    ),
    Dual{Tx}(strong_tangent_mul(x.value, y), map(dx -> strong_tangent_mul(dx, y), x.partials.values)),
    Dual{Ty}(strong_tangent_mul(x, y.value), map(dy -> strong_tangent_mul(x, dy), y.partials.values)),
)

# the derivative of `x / y` w.r.t. `y` is `-(x / y) / y`, which is zero along with `x`
ForwardDiff.@define_binary_dual_op(
    strong_div,
    begin
        q = strong_div(x.value, y.value)
        dq = strong_div(q, y.value)
        Dual{Txy}(
            q,
            map(
                (dx, dy) -> strong_div(dx, y.value) - strong_tangent_mul(dq, dy),
                x.partials.values, y.partials.values
            ),
        )
    end,
    Dual{Tx}(strong_div(x.value, y), map(dx -> strong_div(dx, y), x.partials.values)),
    begin
        q = strong_div(x, y.value)
        dq = strong_div(q, y.value)
        Dual{Ty}(q, map(dy -> -strong_tangent_mul(dq, dy), y.partials.values))
    end,
)

#################
# `TrackedReal` #
#################

const StrongOp = Union{typeof(strong_mul), typeof(strong_tangent_mul), typeof(strong_div)}

# no partials are cached: the reverse pass forms strong products of the values instead
@inline function record_strong(f::StrongOp, a, b, ::Type{D}) where {D}
    tp = tape(a, b)
    out = track(f(value(a), value(b)), D, tp)
    record!(tp, ScalarInstruction, f, (a, b), out)
    return out
end

for f in (:strong_mul, :strong_tangent_mul)
    @eval begin
        @inline $f(a::TrackedReal{V1, D1}, b::TrackedReal{V2, D2}) where {V1, D1, V2, D2} =
            record_strong($f, a, b, promote_type(D1, D2))
        @inline $f(a::TrackedReal{V, D}, b::Real) where {V, D} = record_strong($f, a, b, D)
        @inline $f(a::Real, b::TrackedReal{V, D}) where {V, D} = record_strong($f, a, b, D)
        # as for `ForwardOptimize`, a `Dual` wraps a `TrackedReal`
        @inline $f(a::Dual{T}, b::TrackedReal{V, D}) where {T, V, D} =
            invoke($f, Tuple{Dual{T}, Real}, a, b)
        @inline $f(a::TrackedReal{V, D}, b::Dual{T}) where {V, D, T} =
            invoke($f, Tuple{Real, Dual{T}}, a, b)
    end
end

@inline strong_div(seed::TrackedReal{V, D}, y::Real) where {V, D} = record_strong(strong_div, seed, y, D)
@inline strong_div(seed::TrackedReal{V, D}, y::Dual{T}) where {V, D, T} =
    invoke(strong_div, Tuple{Real, Dual{T}}, seed, y)

@noinline function binary_scalar_forward_exec!(f::StrongOp, output, input, cache)
    a, b = input
    pull_value!(a)
    pull_value!(b)
    value!(output, f(value(a), value(b)))
    return nothing
end

@noinline function scalar_reverse_exec!(instruction::ScalarInstruction{<:StrongOp})
    a, b = instruction.input
    output = instruction.output
    strong_reverse!(instruction.func, a, b, deriv(output))
    unseed!(output)
    return nothing
end

# the same products as in the `Dual` rules, with the output's derivative `g` as (co)tangent
function strong_reverse!(::typeof(strong_mul), seed, partial, g)
    istracked(seed) && increment_deriv!(seed, strong_mul(g, value(partial)))
    istracked(partial) && increment_deriv!(partial, strong_tangent_mul(g, value(seed)))
    return nothing
end

function strong_reverse!(::typeof(strong_tangent_mul), a, b, g)
    istracked(a) && increment_deriv!(a, strong_tangent_mul(g, value(b)))
    istracked(b) && increment_deriv!(b, strong_tangent_mul(g, value(a)))
    return nothing
end

function strong_reverse!(::typeof(strong_div), seed, y, g)
    increment_deriv!(seed, strong_div(g, y))
    return nothing
end
