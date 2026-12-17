#=
A zero seed is a strong zero, as zero (co)tangents are in ChainRulesCore's `@scalar_rule`: its
product with a partial derivative is zero even if the partial is not finite. Only the value is
strong: in an enclosing differentiation, the product's derivative w.r.t. the seed is still the
partial, and every product in its derivatives is strong in turn.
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

# `partial * seed`
@inline strong_mul(partial::Real, seed::Real) = strong_zero(partial, seed) * seed

# `seed * y`, the known partial of `*` meeting a seed
@inline strong_lmul(seed, y) = strong_mul(y, seed)

# `seed / y`, the known partial of `/` meeting a seed. `y` is the value of an untracked argument,
# so only the seed carries derivatives.
@inline strong_div(seed::Real, y::Real) = strong_zero(seed / y, seed)

##########
# `Dual` #
##########

# the product rule, keeping the seed's factor in each product strong
ForwardDiff.@define_binary_dual_op(
    strong_mul,
    Dual{Txy}(
        strong_mul(x.value, y.value),
        map((dx, dy) -> strong_mul(dx, y.value) + strong_mul(x.value, dy), x.partials.values, y.partials.values),
    ),
    Dual{Tx}(strong_mul(x.value, y), map(dx -> strong_mul(dx, y), x.partials.values)),
    Dual{Ty}(strong_mul(x, y.value), map(dy -> strong_mul(x, dy), y.partials.values)),
)

@inline strong_div(seed::Dual{T}, y::Real) where {T} =
    Dual{T}(strong_div(seed.value, y), map(d -> strong_div(d, y), seed.partials.values))

#################
# `TrackedReal` #
#################

const StrongOp = Union{typeof(strong_mul), typeof(strong_div)}

# no partials are cached: the reverse pass forms strong products of the values instead
@inline function record_strong(f, a, b, ::Type{D}) where {D}
    tp = tape(a, b)
    out = track(f(value(a), value(b)), D, tp)
    record!(tp, ScalarInstruction, f, (a, b), out)
    return out
end

@inline strong_mul(a::TrackedReal{V1, D1}, b::TrackedReal{V2, D2}) where {V1, D1, V2, D2} =
    record_strong(strong_mul, a, b, promote_type(D1, D2))
@inline strong_mul(a::TrackedReal{V, D}, b::Real) where {V, D} = record_strong(strong_mul, a, b, D)
@inline strong_mul(a::Real, b::TrackedReal{V, D}) where {V, D} = record_strong(strong_mul, a, b, D)
# as for `ForwardOptimize`, a `Dual` wraps a `TrackedReal`
@inline strong_mul(a::Dual{T}, b::TrackedReal{V, D}) where {T, V, D} = invoke(strong_mul, Tuple{Dual{T}, Real}, a, b)
@inline strong_mul(a::TrackedReal{V, D}, b::Dual{T}) where {V, D, T} = invoke(strong_mul, Tuple{Real, Dual{T}}, a, b)

@inline strong_div(seed::TrackedReal{V, D}, y::Real) where {V, D} = record_strong(strong_div, seed, y, D)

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

# as in the `Dual` rule: the share of `partial` is zero along with `seed`, the product being
# constant in `partial` then, and the share of `seed` is zero along with `g`
function strong_reverse!(::typeof(strong_mul), partial, seed, g)
    if istracked(partial)
        increment_deriv!(partial, strong_mul(g, value(seed)))
    end
    if istracked(seed)
        increment_deriv!(seed, strong_mul(value(partial), g))
    end
    return nothing
end

# `g` is divided, not multiplied by `inv(y)`
function strong_reverse!(::typeof(strong_div), seed, y, g)
    increment_deriv!(seed, strong_div(g, value(y)))
    return nothing
end
