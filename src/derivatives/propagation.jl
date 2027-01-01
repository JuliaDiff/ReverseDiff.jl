#=
The code here is mainly deals with propagating derivative information between input and
output values. Usually, this means incrementing/decrementing the input's derivative(s) by an
amount scaled by the output's derivative(s). Sometimes, extra partial information (in the
form of normal scalars/arrays, or `Dual` numbers) needs to accounted for as well.

Often, a function's input and output values are not similarly shaped. To account for these
cases, the propagation functions take an index bound that clamps indices into the smaller array.
Accumulations into a scalar derivative go through `sum`, whose pairwise reduction is both more
accurate and faster than a sequential loop.

A lot of the code here is pretty repetitive, and only covers the use cases that actually
arise from the derivative definitions implemented elsewhere in ReverseDiff. At some point,
we should figure out a cleaner, more general implementation pattern that doesn't sacrifice
efficiency.
=#

#############
# utilities #
#############

index_bound(x::Any, ::AbstractArray{T, N}) where {T, N} = nothing

index_bound(x::AbstractArray, ::AbstractArray{T, N}) where {T, N} = CartesianIndex{N}(ntuple(i -> size(x, i), Val(N)))

convertderiv(::Type{D}, x::Real) where {D} = convert(D, x)
convertderiv(::Type{D}, x::TrackedReal) where {D <: TrackedReal} = convert(D, x)
# the number may depend on an enclosing differentiation even if it has no tape, so dropping the
# derivative could silently give a wrong result (#45)
function convertderiv(::Type{D}, ::TrackedReal) where {D}
    throw(ArgumentError(LazyString("a nested differentiation cannot propagate a tracked derivative to a tracked number with derivative type ", D, ". If the number is a constant, e.g. in an array created with `similar` from an argument of the enclosing differentiation, use an array of plain numbers instead (see https://github.com/JuliaDiff/ReverseDiff.jl/issues/45)")))
end

###################
# increment_deriv #
###################

@inline increment_deriv!(t::TrackedArray, x::AbstractArray, i) = (t.deriv[i] += x[i]; nothing)
@inline increment_deriv!(t::TrackedArray, x::Real, i) = (t.deriv[i] += x; nothing)

# `istracked(t)` only promises that an element *may* be tracked
@inline function increment_deriv!(t::AbstractArray, x::AbstractArray, i)
    ti = t[i]
    istracked(ti) && increment_deriv!(ti, x[i])
    return nothing
end

@inline function increment_deriv!(t::AbstractArray, x::Real, i)
    ti = t[i]
    istracked(ti) && increment_deriv!(ti, x)
    return nothing
end

function increment_deriv!(t::AbstractArray, x)
    for i in eachindex(t)
        increment_deriv!(t, x, i)
    end
    return nothing
end

function increment_deriv!(t::TrackedReal, x::Real)
    pull_deriv!(t)
    t.deriv += convertderiv(typeof(t.deriv), x)
    push_deriv!(t)
    return nothing
end

###################
# decrement_deriv #
###################

@inline decrement_deriv!(t::TrackedArray, x::AbstractArray, i) = (t.deriv[i] -= x[i]; nothing)
@inline decrement_deriv!(t::TrackedArray, x::Real, i) = (t.deriv[i] -= x; nothing)

# `istracked(t)` only promises that an element *may* be tracked
@inline function decrement_deriv!(t::AbstractArray, x::AbstractArray, i)
    ti = t[i]
    istracked(ti) && decrement_deriv!(ti, x[i])
    return nothing
end

@inline function decrement_deriv!(t::AbstractArray, x::Real, i)
    ti = t[i]
    istracked(ti) && decrement_deriv!(ti, x)
    return nothing
end

function decrement_deriv!(t::AbstractArray, x)
    for i in eachindex(t)
        decrement_deriv!(t, x, i)
    end
    return nothing
end

function decrement_deriv!(t::TrackedReal, x::Real)
    pull_deriv!(t)
    t.deriv -= convertderiv(typeof(t.deriv), x)
    push_deriv!(t)
    return nothing
end

###############################
# diffresult_increment_deriv! #
###############################

@inline getpartial(::Type, r::DiffResults.ImmutableDiffResult{1, V, Tuple{D}}, p) where {V, D <: AbstractArray} = DiffResults.derivative(r)[p]
@inline getpartial(::Type, r::DiffResults.ImmutableDiffResult{1, V, Tuple{D}}, p) where {V, D <: Number} = DiffResults.derivative(r)
@inline getpartial(::Type{T}, d::ForwardDiff.Dual, p) where {T} = ForwardDiff.partials(T, d, p)
@inline getpartial(::Type, x::Real, p) = zero(x)

# a partial known in closed form: the argument collects `op(seed, args...)` per element, with
# `args` naming broadcast arguments. `op` meets the seed, so `/` forms no reciprocal, and treats
# a zero seed as a strong zero.
struct Contract{Op, A <: Tuple}
    op::Op
    args::A
end

_elem(v::Real, i) = v
_elem(v::AbstractArray, i) = v[i]

# `vals` holds the values of the arguments `e` names
_contract(e::Contract, seed, i, vals) = e.op(seed, map(v -> _elem(v, i), vals)...)

function diffresult_increment_deriv!(
        ::Type{T}, input::AbstractArray, seed::AbstractArray,
        results::AbstractArray, p::Int
    ) where {T}
    for i in eachindex(seed, results)
        increment_deriv!(input, strong_mul(seed[i], getpartial(T, results[i], p)), i)
    end
    return nothing
end

function diffresult_increment_deriv!(
        ::Type{T}, input::AbstractArray, seed::AbstractArray,
        results::AbstractArray, p::Int,
        bound::CartesianIndex
    ) where {T}
    # `bound` and the indices it clamps are 1-based
    Base.require_one_based_indexing(input, seed)
    axes(seed) == axes(results) ||
        throw(DimensionMismatch("`seed` and `results` must have the same indices"))
    for (s, r, i) in zip(seed, results, CartesianIndices(seed))
        increment_deriv!(input, strong_mul(s, getpartial(T, r, p)), min(bound, i))
    end
    return nothing
end

function diffresult_increment_deriv!(
        ::Type{T}, input::TrackedReal, seed::AbstractArray,
        results::AbstractArray, p::Int, ::Nothing
    ) where {T}
    inds = eachindex(seed, results)
    isempty(inds) && return nothing
    pull_deriv!(input)
    input.deriv += sum(i -> strong_mul(seed[i], getpartial(T, results[i], p)), inds)
    push_deriv!(input)
    return nothing
end

#############################
# contract_increment_deriv! #
#############################

function contract_increment_deriv!(
        input::AbstractArray, seed::AbstractArray, e::Contract,
        args::Tuple
    )
    for i in eachindex(input, seed)
        increment_deriv!(input, _contract(e, seed[i], i, args), i)
    end
    return nothing
end

function contract_increment_deriv!(
        input::AbstractArray, seed::AbstractArray, e::Contract,
        args::Tuple, bound::CartesianIndex
    )
    # `bound` and the indices it clamps are 1-based
    Base.require_one_based_indexing(input, seed)
    for i in CartesianIndices(seed)
        increment_deriv!(input, _contract(e, seed[i], i, args), min(bound, i))
    end
    return nothing
end

function contract_increment_deriv!(
        input::TrackedReal, seed::AbstractArray, e::Contract,
        args::Tuple, ::Nothing
    )
    if !isempty(seed)
        pull_deriv!(input)
        input.deriv += sum(i -> _contract(e, seed[i], i, args), eachindex(seed))
        push_deriv!(input)
    end
    return nothing
end

##############################
# reduction_increment_deriv! #
##############################

function reduction_increment_deriv!(
        input::AbstractArray, x::AbstractArray,
        bound::CartesianIndex
    )
    for i in CartesianIndices(size(input))
        increment_deriv!(input, x[min(bound, i)], i)
    end
    return nothing
end
