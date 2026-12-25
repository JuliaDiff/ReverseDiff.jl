#########
# Types #
#########

const NULL_INDEX = typemin(Int)
const NULL_TAPE = finish!(InstructionTape())

# TrackedReal #
#-------------#

#=
A `TrackedReal` stores a value and a reference back to the original `TrackedArray` which
provided the value.

When performing a forward pass through a previously-recorded `InstructionTape`, any encountered
`TrackedReal` instances which are direct descendents of their origin array must re-validate
themselves by re-retrieving their value from their origin via the given index. A similar
strategy is taken during the reverse pass, when derivs are updated; they are always
re-validated with the origin before and after "local" updates to the TrackedReal. The big
benefit of this strategy is that scalar `getindex` operations don't need to be explicitly
recorded to the tape.

Note that we don't have to worry about the origin's values being invalidated during `InstructionTape`
execution, since the `TrackedArray` type is immutable.

Also note that it's possible to instantiate an origin-less `TrackedReal`. This will most
often happen as a result of conversion, or via a numerical constructor (e.g. `zero`).
In that case, we leave the `origin` field uninitialized, and set the `index` field to
`NULL_INDEX`.

There are two alternative approaches we could've taken for dealing with the potential
missing-ness of the origin, and it's worth explaining why we don't take these approaches.

The first alternative is to encode the lack of an origin as a parameter in the
`TrackedReal` type. Indeed, this is exactly what we do if the origin of a `TrackedReal` is a
constructor like `zero`, setting `O` to `Nothing`. However, this strategy is not a viable
solution for origin-less `TrackedReal`s that result from conversions. For example, take the
expression `y = convert(::Type{T<:TrackedReal}, x::Real)`. `y` will not have an origin, but
`isa(y, T)` MUST hold true regardless. This could break in a world where `T` forcibly
specifies an origin of type `O != Nothing`.

The second alternative is to use `Nullable` + `isnull`. This solution would work, but it
overcomplicates the API and would incur unneccesary pointer loads during re-validation,
making the below implementation preferable.
=#

mutable struct TrackedReal{V <: Real, D <: Real, O} <: Real
    value::V
    deriv::D
    tape::InstructionTape
    index::Int
    origin::O
    TrackedReal{V, D, O}(value, deriv, tape, index, origin) where {V, D, O} = new{V, D, O}(value, deriv, tape, index, origin)
    TrackedReal{V, D, O}(value, deriv, tape) where {V, D, O} = new{V, D, O}(value, deriv, tape, NULL_INDEX)
    TrackedReal{V, D, O}(value, deriv) where {V, D, O} = new{V, D, O}(value, deriv, NULL_TAPE, NULL_INDEX)
    TrackedReal{V, D, O}(value) where {V, D, O} = new{V, D, O}(value, zero(D), NULL_TAPE, NULL_INDEX)
end

TrackedReal(v::V, a::D, tp::InstructionTape, i::Int, o::O) where {V, D, O} = TrackedReal{V, D, O}(v, a, tp, i, o)

TrackedReal(v::V, a::D, tp::InstructionTape = NULL_TAPE) where {V, D} = TrackedReal{V, D, Nothing}(v, a, tp)

# we define these special cases so that the "constructor <--> convert" pun holds for `TrackedReal`
# this is Jarett's favorite piece of code. A true work of art.
@inline TrackedReal{V, D, O}(x::TrackedReal) where {V, D, O} = convert(TrackedReal{V, D, O}, x)

# TrackedArray #
#--------------#

struct TrackedArray{V, D, N, VA, DA} <: AbstractArray{TrackedReal{V, D, TrackedArray{V, D, N, VA, DA}}, N}
    value::VA
    deriv::DA
    tape::InstructionTape
    function TrackedArray{V, D, N, VA, DA}(
            value::AbstractArray{V, N},
            deriv::AbstractArray{D, N},
            tape::InstructionTape
        ) where {V, D, N, VA, DA}
        @assert IndexStyle(value) === IndexLinear()
        @assert size(value) === size(deriv)
        return new{V, D, N, VA, DA}(value, deriv, tape)
    end
end

function TrackedArray(
        value::AbstractArray{V, N},
        deriv::AbstractArray{D, N},
        tape::InstructionTape
    ) where {V, D, N}
    return TrackedArray{V, D, N, typeof(value), typeof(deriv)}(value, deriv, tape)
end

const TrackedVector{V, D} = TrackedArray{V, D, 1}
const TrackedMatrix{V, D} = TrackedArray{V, D, 2}
const TrackedVecOrMat{V, D} = Union{TrackedVector{V, D}, TrackedMatrix{V, D}}

###########
# getters #
###########

istracked(x) = false
istracked(::TrackedReal) = true
istracked(::TrackedArray) = true
function istracked(::AbstractArray{T}) where {T}
    # can any tracked type inhabit `T`?
    return typeintersect(T, TrackedReal) !== Union{} || typeintersect(T, TrackedArray) !== Union{}
end

@inline value(x) = x
@inline value(x::AbstractArray) = istracked(x) ? map(value, x) : x
@inline value(t::TrackedReal) = t.value
@inline value(t::TrackedArray) = t.value
value(A::Adjoint) = adjoint(value(parent(A)))
value(A::Transpose) = transpose(value(parent(A)))
value(D::Diagonal) = Diagonal(value(D.diag))

@inline deriv(t::TrackedArray) = t.deriv
@inline deriv(t::TrackedReal) = t.deriv

@inline valtype(::TrackedReal{V}) where {V} = V
@inline valtype(::Type{TrackedReal{V, D, O}}) where {V, D, O} = V
@inline valtype(::TrackedArray{V}) where {V} = V
@inline valtype(::Type{TrackedArray{V, D, N, VA, DA}}) where {V, D, VA, DA, N} = V

@inline derivtype(::TrackedReal{V, D}) where {V, D} = D
@inline derivtype(::Type{TrackedReal{V, D, O}}) where {V, D, O} = D
@inline derivtype(t::TrackedArray{V, D}) where {V, D} = D
@inline derivtype(::Type{TrackedArray{V, D, N, VA, DA}}) where {V, D, VA, DA, N} = D

@inline origintype(::TrackedReal{V, D, O}) where {V, D, O} = O
@inline origintype(::Type{TrackedReal{V, D, O}}) where {V, D, O} = O

@inline hasorigin(x::Real) = false
@inline hasorigin(t::TrackedReal) = t.index !== NULL_INDEX

@inline hastape(x) = false
@inline hastape(t::TrackedArray) = tape(t) !== NULL_TAPE
@inline hastape(t::TrackedReal) = tape(t) !== NULL_TAPE
@inline hastape(x::AbstractArray) = tape(x) !== NULL_TAPE

@inline tape(x) = NULL_TAPE
@inline tape(t::TrackedArray) = t.tape
@inline tape(t::TrackedReal) = t.tape

function tape(x::AbstractArray)
    if istracked(x)
        for i in x
            hastape(i) && return tape(i)
        end
    end
    return NULL_TAPE
end

function tape(ts...)
    for t in ts
        hastape(t) && return tape(t)
    end
    return NULL_TAPE
end

###########
# setters #
###########

@inline value!(t::TrackedReal, v::Real) = (t.value = v; nothing)
@inline value!(t::TrackedArray, v::AbstractArray) = (copyto!(value(t), v); nothing)

function value!(t::NTuple{N, Any}, v::NTuple{N, Any}) where {N}
    for i in eachindex(t)
        value!(t[i], v[i])
    end
    return nothing
end

@inline deriv!(t::TrackedReal, v::Real) = (t.deriv = v; nothing)
@inline deriv!(t::TrackedArray, v::AbstractArray) = (copyto!(deriv(t), v); nothing)

function deriv!(t::NTuple{N, Any}, v::NTuple{N, Any}) where {N}
    for i in eachindex(t)
        deriv!(t[i], v[i])
    end
    return nothing
end

# pulling values from origin #
#----------------------------#

pull_value!(x) = nothing
pull_value!(t::TrackedArray) = nothing
pull_value!(t::TrackedReal) = (hasorigin(t) && value!(t, value(t.origin)[t.index]); nothing)
pull_value!(x::AbstractArray) = (istracked(x) && foreach(pull_value!, x); nothing)

# pulling derivs from origin #
#----------------------------#

pull_deriv!(x) = nothing
pull_deriv!(t::TrackedArray) = nothing
pull_deriv!(t::TrackedReal) = (hasorigin(t) && deriv!(t, deriv(t.origin)[t.index]); nothing)
pull_deriv!(x::AbstractArray) = (istracked(x) && foreach(pull_deriv!, x); nothing)

# pushing derivs back to origin #
#-------------------------------#

push_deriv!(x) = nothing
push_deriv!(t::TrackedArray) = nothing
push_deriv!(t::TrackedReal) = (hasorigin(t) && (t.origin.deriv[t.index] = deriv(t)); nothing)
push_deriv!(x::AbstractArray) = (istracked(x) && foreach(push_deriv!, x); nothing)

# seed/unseed #
#-------------#

# a `Dual` of an enclosing differentiation buries a tracked value, whose derivative would
# silently be zero
checkoutput(x) = nothing
function checkoutput(::Dual{<:Any, <:TrackedReal})
    throw(ArgumentError("ForwardDiff cannot differentiate through ReverseDiff (see https://github.com/JuliaDiff/ReverseDiff.jl/issues/45)"))
end

function seed!(x)
    throw(ArgumentError(LazyString("an output must hold real numbers, but holds an element of type ", typeof(x))))
end
seed!(x::Real) = checkoutput(x)
seed!(t::TrackedReal) = (t.deriv = one(derivtype(t)); push_deriv!(t); nothing)
seed!(t::TrackedArray, i) = (t.deriv[i] = one(derivtype(t)); nothing)
seed!(x::AbstractArray, i) = seed!(x[i])

unseed!(x) = nothing
unseed!(t::TrackedReal) = (t.deriv = zero(derivtype(t)); push_deriv!(t); nothing)
unseed!(t::TrackedArray) = (fill!(deriv(t), zero(derivtype(t))); nothing)
unseed!(x::AbstractArray) = (istracked(x) && foreach(unseed!, x); nothing)
unseed!(t::Tuple) = foreach(unseed!, t)
unseed!(t::TrackedArray, i) = (t.deriv[i] = zero(derivtype(t)); nothing)
unseed!(x::AbstractArray, i) = unseed!(x[i])

#########################
# capture (see tape.jl) #
#########################

# This is type unstable, but that shouldn't be too much of a problem as it's only used below
# the function barrier of `record!`, which just pushes `t` to the tape and always returns
# `nothing`. It enables us to not waste time updating constants during
# `forward_pass!`/`reverse_pass!`.
# a nested constant is unwrapped completely, since its derivative has nowhere to go
capture(t::TrackedReal) = hastape(t) ? t : capture(value(t))
capture(t::TrackedArray) = t
# such an array cannot hold plain values, so elements without a tape are copied
capture(t::AbstractArray{<:TrackedReal}) =
    map!(x -> hastape(x) ? x : typeof(x)(value(x)), similar(t), t)
capture(t::AbstractArray) = istracked(t) ? map!(capture, similar(t), t) : copy(t)

########################
# Conversion/Promotion #
########################

# recording a instruction for this preserves the line of references back to the origin's deriv
function Base.convert(::Type{T1}, t::T2) where {T1 <: TrackedReal, T2 <: TrackedReal}
    V1, D1, O1 = valtype(T1), derivtype(T1), origintype(T1)
    tp = tape(t)
    out = TrackedReal{V1, D1, O1}(value(t), deriv(t), tp)
    record!(tp, SpecialInstruction, convert, t, out)
    return out
end

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(convert)})
    output = instruction.output
    increment_deriv!(instruction.input, deriv(output))
    unseed!(output)
    return nothing
end

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(convert)})
    input = instruction.input
    pull_value!(input)
    value!(instruction.output, value(input))
    return nothing
end

Base.convert(::Type{Real}, t::T) where {T <: TrackedReal} = t
function Base.convert(::Type{R}, t::T) where {R <: Real, T <: TrackedReal}
    throw(ArgumentError("Converting an instance of $T to $R is not defined. Please use `ReverseDiff.value` instead."))
end
function Base.convert(::Type{T}, x::R) where {T <: TrackedReal, R <: Real}
    return TrackedReal{valtype(T), derivtype(T), origintype(T)}(
        convert(valtype(T), value(x)),
    )
end

# wrapping cuts the tracked value off its tape
function Base.convert(::Type{<:TrackedReal}, ::Dual{<:Any, <:TrackedReal})
    throw(ArgumentError("this nesting of ForwardDiff and ReverseDiff is not supported: a `Dual` of tracked numbers cannot be converted to a tracked number (see https://github.com/JuliaDiff/ReverseDiff.jl/issues/45)"))
end

Base.convert(::Type{T}, t::T) where {T <: TrackedReal} = t
Base.convert(::Type{T}, t::T) where {T <: TrackedArray} = t

# a tracked number needs a concrete value type, so there is no common tracked type otherwise
promote_tracked(::Type{V}, ::Type{D}, ::Type{O}) where {V, D, O} = isconcretetype(V) ? TrackedReal{V, D, O} : Union{}

for R in REAL_TYPES
    R === :Dual && continue # ForwardDiff.Dual is handled below
    @eval begin
        if isconcretetype($R) # issue ForwardDiff#322
            Base.promote_rule(::Type{TrackedReal{V, D, O}}, ::Type{$R}) where {V, D, O} = promote_tracked(promote_type(V, $R), D, O)
            Base.promote_rule(::Type{$R}, ::Type{TrackedReal{V, D, O}}) where {V, D, O} = promote_tracked(promote_type($R, V), D, O)
        else
            Base.promote_rule(::Type{TrackedReal{V, D, O}}, ::Type{R}) where {V, D, O, R <: $R} = promote_tracked(promote_type(V, R), D, O)
            Base.promote_rule(::Type{R}, ::Type{TrackedReal{V, D, O}}) where {R <: $R, V, D, O} = promote_tracked(promote_type(R, V), D, O)
        end
    end
end

# Avoid method ambiguities for ForwardDiff.Dual
Base.promote_rule(::Type{TrackedReal{V1, D, O}}, ::Type{Dual{T, V2, N}}) where {V1, D, O, T, V2, N} = TrackedReal{promote_type(V1, Dual{T, V2, N}), D, O}
Base.promote_rule(::Type{Dual{T, V1, N}}, ::Type{TrackedReal{V2, D, O}}) where {T, V1, N, V2, D, O} = TrackedReal{promote_type(Dual{T, V1, N}, V2), D, O}
# a `Dual` around a tracked value would be cut off its tape, so there is no common type
Base.promote_rule(::Type{TrackedReal{V1, D, O}}, ::Type{Dual{T, V2, N}}) where {V1, D, O, T, V2 <: TrackedReal, N} = Union{}
Base.promote_rule(::Type{Dual{T, V1, N}}, ::Type{TrackedReal{V2, D, O}}) where {T, V1 <: TrackedReal, N, V2, D, O} = Union{}

Base.promote_rule(::Type{TrackedReal{V1, D1, O1}}, ::Type{TrackedReal{V2, D2, O2}}) where {V1, V2, D1, D2, O1, O2} = promote_tracked(promote_type(V1, V2), promote_type(D1, D2), Nothing)
# the element type of an array of tracked numbers with different origins leaves the origin open
Base.promote_rule(::Type{TrackedReal{V1, D1, O1}}, ::Type{TrackedReal{V2, D2}}) where {V1, V2, D1, D2, O1} = promote_tracked(promote_type(V1, V2), promote_type(D1, D2), Nothing)
Base.promote_rule(::Type{TrackedReal{V1, D1}}, ::Type{TrackedReal{V2, D2}}) where {V1, V2, D1, D2} = promote_tracked(promote_type(V1, V2), promote_type(D1, D2), Nothing)

###########################
# AbstractArray Interface #
###########################

colon2range(s, i) = i
colon2range(s, ::Colon) = s

function index_iterable(shape::NTuple{N, Any}, i::NTuple{M, Any}) where {N, M}
    if N < M
        return index_iterable(shape, ntuple(n -> i[n], Val(N)))
    elseif M < N && isa(last(i), Colon)
        return index_iterable(shape, ntuple(n -> (n > M ? Colon() : i[n]), Val(N)))
    else
        return Base.Iterators.product(map(colon2range, shape[1:M], i)...)
    end
end

for T in (:AbstractRange, :Colon, :(Union{Colon, AbstractRange}))
    @eval Base.@propagate_inbounds function Base.getindex(t::TrackedArray, i1::$(T), is::$(T)...)
        tp = tape(t)
        out = TrackedArray(value(t)[i1, is...], deriv(t)[i1, is...], tp)
        idx = index_iterable(axes(t), (i1, is...))
        record!(tp, SpecialInstruction, getindex, (t, idx), out)
        return out
    end
end

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(getindex)})
    input, indices = instruction.input
    output = instruction.output
    input_deriv = deriv(input)
    output_deriv = deriv(output)
    i = 0
    for idx in indices
        input_deriv[CartesianIndex(idx)] += output_deriv[i += 1]
    end
    unseed!(output)
    return nothing
end

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(getindex)})
    input, indices = instruction.input
    input_value = value(input)
    output_value = value(instruction.output)
    i = 0
    for idx in indices
        output_value[i += 1] = input_value[CartesianIndex(idx)]
    end
    return nothing
end

Base.@propagate_inbounds function Base.getindex(t::TrackedArray, inds::AbstractArray{<:CartesianIndex})
    tp = tape(t)
    out = TrackedArray(value(t)[inds], deriv(t)[inds], tp)
    record!(tp, SpecialInstruction, getindex, (t, inds), out)
    return out
end
Base.@propagate_inbounds function Base.getindex(t::TrackedArray, i1::Integer, is::Integer...)
    ind = LinearIndices(t)[i1, is...]
    return TrackedReal(value(t)[i1, is...], deriv(t)[i1, is...], tape(t), ind, t)
end
# the instruction below indexes into `inds[d]` position-wise, so `Colon`s and logical
# masks have to be normalized to concrete indices
_indexvector(i) = i
_indexvector(i::Base.LogicalIndex) = collect(i)

Base.@propagate_inbounds function Base.getindex(t::TrackedArray, _inds1::Union{Integer, Colon, AbstractArray{<:Integer}}, _inds2::Union{Integer, Colon, AbstractArray{<:Integer}}...)
    inds = map(_indexvector, Base.to_indices(t, (_inds1, _inds2...)))
    tp = tape(t)
    out = TrackedArray(value(t)[inds...], deriv(t)[inds...], tp)
    record!(tp, SpecialInstruction, (getindex, Val(:generic)), (t, inds), out)
    return out
end
@noinline function special_reverse_exec!(instruction::SpecialInstruction{<:Tuple{typeof(getindex), Val{:generic}}})
    input, inds = instruction.input
    output = instruction.output
    cinds = CartesianIndices(map(i -> 1:length(i), inds))
    input_deriv = deriv(input)
    output_deriv = deriv(output)
    i = 0
    for _idx in cinds
        idx = CartesianIndex(map(getindex, inds, Tuple(_idx)))
        input_deriv[idx] += output_deriv[i += 1]
    end
    unseed!(output)
    return nothing
end
@noinline function special_forward_exec!(instruction::SpecialInstruction{<:Tuple{typeof(getindex), Val{:generic}}})
    input, inds = instruction.input
    input_value = value(input)
    output_value = value(instruction.output)
    cinds = CartesianIndices(map(i -> 1:length(i), inds))
    i = 0
    for cind in cinds
        idx = CartesianIndex(map(getindex, inds, Tuple(cind)))
        output_value[i += 1] = input_value[idx]
    end
    return nothing
end

# a `TrackedArray` backed by views of the parent's buffers shares its deriv array with the
# parent, so derivatives accumulate into the parent and nothing has to be recorded (#281)
const ViewIndex = Union{Integer, Colon, AbstractRange, AbstractArray{<:Integer}, AbstractArray{<:CartesianIndex}}

Base.@propagate_inbounds function Base.view(t::TrackedArray, inds::ViewIndex...)
    v = view(value(t), inds...)
    # `TrackedArray` requires linearly indexable buffers, so materialize anything else
    IndexStyle(v) === IndexLinear() || return t[inds...]
    return TrackedArray(v, view(deriv(t), inds...), tape(t))
end

Base.setindex!(t::TrackedArray, args...) = throw(ArgumentError("`TrackedArray`s do not support `setindex!`, so they cannot be assigned to or used as a broadcast destination. Use `y = f.(x)` instead."))

Base.IndexStyle(::TrackedArray) = IndexLinear()

Base.size(t::TrackedArray) = size(value(t))

Base.copy(t::TrackedArray) = t

# while recording, tracked values are numbers on the tape: copying them would detach them;
# afterwards they are copied together with their tape
function Base.deepcopy_internal(t::Union{TrackedReal, TrackedArray}, dict::IdDict)
    if isrecording(tape(t))
        return t
    else
        return invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, t, dict)
    end
end

Base.similar(t::TrackedArray, args::Union{Integer, AbstractUnitRange}...) = similar(value(t), eltype(t), args...)

Base.similar(t::TrackedArray, T::Type, args::Union{Integer, AbstractUnitRange}...) = similar(value(t), T, args...)

reshape_body = :(TrackedArray(reshape(value(t), dims), reshape(deriv(t), dims), tape(t)))
@eval Base.reshape(t::TrackedArray, dims::Val{N}) where {N} = $reshape_body
@eval Base.reshape(t::TrackedArray, dims::Tuple{Vararg{Int, N}}) where {N} = $reshape_body
@eval Base.reshape(t::TrackedArray, dims::Int64...) = $reshape_body
@eval Base.reshape(t::TrackedArray, dims::AbstractUnitRange...) = $reshape_body
@eval Base.reshape(t::TrackedArray, dims::Colon...) = $reshape_body
@eval Base.reshape(t::TrackedArray, dims::Union{AbstractUnitRange, Int64, Colon}...) = $reshape_body

####################
# `Real` Interface #
####################

Base.hash(t::TrackedReal, hsh::UInt64) = hash(value(t), hsh)

Base.copy(t::T) where {T <: TrackedReal} = t

Base.float(t::TrackedReal) = _float(t, float(value(t)))
Base.float(t::TrackedReal{V}) where {V <: AbstractFloat} = t

Base.float(t::TrackedArray) = _float(t, float(value(t)))
Base.float(t::TrackedArray{V}) where {V <: AbstractFloat} = t

# `float` left the value type alone, so there is nothing to record
_float(t::TrackedReal{V}, ::V) where {V <: Real} = t
_float(t::TrackedArray{V}, ::AbstractArray{V}) where {V} = t

function _float(t::TrackedReal{V, D}, v::Real) where {V, D}
    tp = tape(t)
    out = track(v, D, tp)
    record!(tp, SpecialInstruction, float, t, out)
    return out
end

function _float(t::TrackedArray{V, D}, v::AbstractArray) where {V, D}
    tp = tape(t)
    out = track(v, D, tp)
    record!(tp, SpecialInstruction, float, t, out)
    return out
end

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(float)})
    output = instruction.output
    increment_deriv!(instruction.input, deriv(output))
    unseed!(output)
    return nothing
end

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(float)})
    input = instruction.input
    pull_value!(input)
    value!(instruction.output, value(input))
    return nothing
end

Base.one(::Type{TrackedReal{V, D, O}}) where {V, D, O} = TrackedReal{V, D, O}(one(V))
Base.zero(::Type{TrackedReal{V, D, O}}) where {V, D, O} = TrackedReal{V, D, O}(zero(V))

# neither identity depends on the origin (#172)
Base.one(::Type{TrackedReal{V, D}}) where {V, D} = TrackedReal{V, D, Nothing}(one(V))
Base.zero(::Type{TrackedReal{V, D}}) where {V, D} = TrackedReal{V, D, Nothing}(zero(V))

Base.rand(::Type{TrackedReal{V, D, O}}) where {V, D, O} = TrackedReal{V, D, O}(rand(V))
Base.rand(rng::Random.AbstractRNG, ::Type{TrackedReal{V, D, O}}) where {V, D, O} = TrackedReal{V, D, O}(rand(rng, V))

Base.eps(t::TrackedReal) = eps(value(t))
Base.eps(::Type{T}) where {T <: TrackedReal} = eps(valtype(T))

Base.floatmax(::Type{T}) where {T <: TrackedReal} = floatmax(valtype(T))
Base.floatmin(::Type{T}) where {T <: TrackedReal} = floatmin(valtype(T))

Base.floor(t::TrackedReal) = floor(value(t))
Base.floor(::Type{R}, t::TrackedReal) where {R <: Real} = floor(R, value(t))

Base.ceil(t::TrackedReal) = ceil(value(t))
Base.ceil(::Type{R}, t::TrackedReal) where {R <: Real} = ceil(R, value(t))

Base.fld(a::TrackedReal, b::TrackedReal) = fld(value(a), value(b))

Base.cld(a::TrackedReal, b::TrackedReal) = cld(value(a), value(b))

Base.div(x::TrackedReal, y::TrackedReal, r::RoundingMode) = div(value(x), value(y), r)

Base.trunc(t::TrackedReal) = trunc(value(t))
Base.trunc(::Type{R}, t::TrackedReal) where {R <: Real} = trunc(R, value(t))

Base.round(t::TrackedReal) = round(value(t))
Base.round(::Type{R}, t::TrackedReal) where {R <: Real} = round(R, value(t))

Base.oneunit(t::TrackedReal) = one(t)
Base.oneunit(::Type{T}) where {T <: TrackedReal} = one(T)

Base.rtoldefault(::Type{T}) where {T <: TrackedReal} = sqrt(eps(T))

################
# track/track! #
################

track(x::Real, tp::InstructionTape = InstructionTape()) = track(x, typeof(x), tp)

track(x::AbstractArray, tp::InstructionTape = InstructionTape()) = track(x, eltype(x), tp)

track(x::Real, ::Type{D}, tp::InstructionTape = InstructionTape()) where {D} = TrackedReal(x, zero(D), tp)

function track(x::AbstractArray, ::Type{D}, tp::InstructionTape = InstructionTape()) where {D}
    v = writable(x)
    return TrackedArray(v, fill!(similar(v, D), zero(D)), tp)
end

# the tape recomputes values in place
writable(x::AbstractArray) = x
writable(x::SArray) = copyto!(similar(x), x)
writable(x::Adjoint) = adjoint(writable(parent(x)))
writable(x::Transpose) = transpose(writable(parent(x)))

# every forward pass writes into the value buffer, which a `TrackedArray` rejects
# TODO: self-nesting, and the `value`/`track` unwrapping elsewhere, risk perturbation confusion (#45)
track(x::TrackedArray, ::Type{D}, tp::InstructionTape = InstructionTape()) where {D} = track(collect(x), D, tp)

track!(t::TrackedArray, x::AbstractArray) = (value!(t, x); unseed!(t); t)

track!(t::TrackedReal, x::Real) = (value!(t, x); unseed!(t); t)

function track!(t::AbstractArray{TrackedReal{D, D, Nothing}}, x::AbstractArray, tp::InstructionTape) where {D}
    for i in eachindex(t)
        # converted first, which keeps the conversion off the tape
        t[i] = track(convert(D, x[i]), D, tp)
    end
    return t
end

###################
# Pretty Printing #
###################

idstr(x) = string(objectid(x), base = 62)[1:3]

function Base.show(io::IO, t::TrackedReal)
    print(io, "TrackedReal<", idstr(t), ">(", value(t), ", ", deriv(t), ", ")
    if hastape(t)
        print(io, idstr(t.tape))
    else
        print(io, "---")
    end
    print(io, ", ")
    if hasorigin(t)
        print(io, t.index, ", ", idstr(t.origin))
    else
        print(io, "---")
    end
    print(io, ")")
    return nothing
end
