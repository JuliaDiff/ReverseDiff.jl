################
# addition (+) #
################

# in-place version (necessary for nested differentiation to work)

function plus!(out, x, y)
    for i in eachindex(out)
        out[i] = x[i] + y[i]
    end
    return out
end

# Base allocating version

@inline Base.:+(x::TrackedArray{X, D}, y::TrackedArray{Y, D}) where {X, Y, D} = record_plus(x, y, D)

@inline Base.:+(x::TrackedArray{V, D}, y::AbstractArray) where {V, D} = record_plus(x, y, D)
@inline Base.:+(x::AbstractArray, y::TrackedArray{V, D}) where {V, D} = record_plus(x, y, D)

# avoid ambiguities with StaticArrays
@inline Base.:+(x::TrackedArray{V, D}, y::StaticArray) where {V, D} = record_plus(x, y, D)
@inline Base.:+(x::StaticArray, y::TrackedArray{V, D}) where {V, D} = record_plus(x, y, D)

function record_plus(x, y, ::Type{D}) where {D}
    tp = tape(x, y)
    out = track(value(x) + value(y), D, tp)
    record!(tp, SpecialInstruction, +, (x, y), out)
    return out
end

# reverse/forward passes

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(+)})
    a, b = instruction.input
    output = instruction.output
    output_deriv = deriv(output)
    istracked(a) && increment_deriv!(a, output_deriv)
    istracked(b) && increment_deriv!(b, output_deriv)
    unseed!(output)
    return nothing
end

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(+)})
    a, b = instruction.input
    pull_value!(a)
    pull_value!(b)
    plus!(value(instruction.output), value(a), value(b))
    return nothing
end

###################
# subtraction (-) #
###################

# in-place version (necessary for nested differentiation to work)

function minus!(out, x)
    for i in eachindex(out)
        out[i] = -(x[i])
    end
    return
end

function minus!(out, x, y)
    for i in eachindex(out)
        out[i] = x[i] - y[i]
    end
    return
end

# Base allocating version

@inline Base.:-(x::TrackedArray{X, D}, y::TrackedArray{Y, D}) where {X, Y, D} = record_minus(x, y, D)

@inline Base.:-(x::TrackedArray{V, D}, y::AbstractArray) where {V, D} = record_minus(x, y, D)
@inline Base.:-(x::AbstractArray, y::TrackedArray{V, D}) where {V, D} = record_minus(x, y, D)

# avoid ambiguities with StaticArrays
@inline Base.:-(x::TrackedArray{V, D}, y::StaticArray) where {V, D} = record_minus(x, y, D)
@inline Base.:-(x::StaticArray, y::TrackedArray{V, D}) where {V, D} = record_minus(x, y, D)

function Base.:-(x::TrackedArray{V, D}) where {V, D}
    tp = tape(x)
    out = track(-(value(x)), D, tp)
    record!(tp, SpecialInstruction, -, x, out)
    return out
end

function record_minus(x, y, ::Type{D}) where {D}
    tp = tape(x, y)
    out = track(value(x) - value(y), D, tp)
    record!(tp, SpecialInstruction, -, (x, y), out)
    return out
end

# reverse/forward passes

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(-)})
    input = instruction.input
    output = instruction.output
    output_deriv = deriv(output)
    if istracked(input)
        decrement_deriv!(input, output_deriv)
    else
        a, b = input
        istracked(a) && increment_deriv!(a, output_deriv)
        istracked(b) && decrement_deriv!(b, output_deriv)
    end
    unseed!(output)
    return nothing
end

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(-)})
    input = instruction.input
    output = instruction.output
    if istracked(input)
        minus!(value(output), value(input))
    else
        a, b = input
        pull_value!(a)
        pull_value!(b)
        minus!(value(output), value(a), value(b))
    end
    return nothing
end

######################
# multiplication (*) #
######################

mulargpullvalue!(x) = pull_value!(x)
mulargpullvalue!(x::Adjoint) = pull_value!(adjoint(x))
mulargpullvalue!(x::Transpose) = pull_value!(transpose(x))

const TriangularMatrix =
    Union{UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular}

# derivatives w.r.t. structured matrices retain their structure
function structured_mul!(
        C::AbstractVecOrMat,
        A::Union{Number, AbstractVecOrMat},
        B::Union{Number, AbstractVecOrMat},
    )
    return mul!(C, A, B)
end
function structured_mul!(C::Diagonal, A::AbstractVecOrMat, B::AbstractVecOrMat)
    map!(dot, C.diag, eachcol(adjoint(A)), eachcol(B))
    return C
end
function structured_mul!(C::TriangularMatrix, A::AbstractVecOrMat, B::AbstractVecOrMat)
    mul!(parent(C), A, B)
    return C
end

# `structured_mul!` of a seed `S` and partials `P`, with zero seed entries as strong zeros
seed_mul!(C, S, P) = strong_structured_mul!((i, j) -> strong_entry(S, P, i, j), C, S, P)
mul_seed!(C, P, S) =
    strong_structured_mul!((i, j) -> strong_entry(transpose(S), transpose(P), j, i), C, P, S)

# `entry(i, j)` is entry `(i, j)` of `A * B` with strong zeros
function strong_structured_mul!(entry::F, C, A, B) where {F}
    # the entries of `C` index `A` and `B`, too
    Base.require_one_based_indexing(C, A, B)
    if isempty(A) || isempty(B)
        return structured_mul!(C, A, B)
    end
    if !holdstracked(eltype(C))
        structured_mul!(C, A, B)
    end
    strong_entries!(entry, C)
    return C
end

holdstracked(::Type) = false
holdstracked(::Type{<:TrackedReal}) = true
holdstracked(::Type{<:Dual{<:Any, V}}) where {V} = holdstracked(V)

# `isfinite` of a `Dual` checks only its value
allfinite(x::Real) = isfinite(x)
allfinite(d::Dual) = allfinite(d.value) && all(allfinite, d.partials.values)

# entry `(i, j)` of `S * P`
strong_entry(S::Number, P, i, j) = strong_mul(S, P[i, j])
strong_entry(S::AbstractVector, P, i, j) = strong_mul(S[i], P[1, j])
function strong_entry(S::AbstractMatrix, P, i, j)
    s, p = view(S, i, :), view(P, :, j)
    return sum(k -> strong_mul(s[k], p[k]), eachindex(s, p))
end

# Replace the stored entries of `C` that may hold a weak product. `0 * Inf` and `0 * NaN` leave
# an entry that is not finite. An enclosing reverse pass differentiates and replays the products
# that `TrackedReal`s record, so there every entry is set, and `C` may still be uninitialized.
strong_entries!(entry::F, C::AbstractVector) where {F} = strong_entries!(entry, reshape(C, :, 1))
strong_entries!(entry::F, C::Diagonal) where {F} = strong_entries!((i, _) -> entry(i, i), C.diag)
strong_entries!(entry::F, C::TriangularMatrix) where {F} = strong_entries!(entry, parent(C))
function strong_entries!(entry::F, C::AbstractMatrix) where {F}
    for j in axes(C, 2), i in axes(C, 1)
        if holdstracked(eltype(C)) || !allfinite(C[i, j])
            C[i, j] = entry(i, j)
        end
    end
    return nothing
end

# recording pass #
#----------------#

@inline function record_mul(x, y, ::Type{D}) where {D}
    tp = tape(x, y)
    out = track(*(value(x), value(y)), D, tp)
    cache = (similar(x, D), similar(y, D))
    record!(tp, SpecialInstruction, *, (x, y), out, cache)
    return out
end

@inline function record_mul!(out::TrackedArray{V, D}, x, y) where {V, D}
    copyto!(value(out), *(value(x), value(y)))
    cache = (similar(x, D), similar(y, D))
    record!(tape(x, y), SpecialInstruction, *, (x, y), out, cache)
    return out
end

for S1 in (:TrackedArray, :TrackedVector, :TrackedMatrix)
    for S2 in (:TrackedArray, :TrackedVector, :TrackedMatrix)
        @eval begin
            LinearAlgebra.:*(x::$(S1){X, D}, y::$(S2){Y, D}) where {X, Y, D} = record_mul(x, y, D)

            LinearAlgebra.:*(x::Transpose{<:TrackedReal, <:$(S1){X, D}}, y::Transpose{<:TrackedReal, <:$(S2){Y, D}}) where {X, Y, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::Adjoint{<:TrackedReal, <:$(S1){X, D}}, y::Adjoint{<:TrackedReal, <:$(S2){Y, D}}) where {X, Y, D} = record_mul(x, y, D)

            LinearAlgebra.:*(x::Transpose{<:TrackedReal, <:$(S1){X, D}}, y::$(S2){Y, D}) where {X, Y, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(S1){X, D}, y::Transpose{<:TrackedReal, <:$(S2){Y, D}}) where {X, Y, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::Adjoint{<:TrackedReal, <:$(S1){X, D}}, y::$(S2){Y, D}) where {X, Y, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(S1){X, D}, y::Adjoint{<:TrackedReal, <:$(S2){Y, D}}) where {X, Y, D} = record_mul(x, y, D)

            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::$(S1){X, D}, y::$(S2){Y, D}) where {V, X, Y, D} = record_mul!(out, x, y)

            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::Transpose{<:TrackedReal, <:$(S1){X, D}}, y::Transpose{<:TrackedReal, <:$(S2){Y, D}}) where {V, X, Y, D} = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::Adjoint{<:TrackedReal, <:$(S1){X, D}}, y::Adjoint{<:Number, <:$(S2){Y, D}}) where {V, X, Y, D} = record_mul!(out, x, y)

            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::Transpose{<:TrackedReal, <:$(S1){X, D}}, y::$(S2){Y, D}) where {V, X, Y, D} = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::$(S1){X, D}, y::Transpose{<:TrackedReal, <:$(S2){Y, D}}) where {V, X, Y, D} = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::Adjoint{<:TrackedReal, <:$(S1){X, D}}, y::$(S2){Y, D}) where {V, X, Y, D} = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray{V, D}, x::$(S1){X, D}, y::Adjoint{<:TrackedReal, <:$(S2){Y, D}}) where {V, X, Y, D} = record_mul!(out, x, y)
        end
    end

    for T in ARRAY_TYPES
        @eval begin
            LinearAlgebra.:*(x::$(S1){V, D}, y::$(T)) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(T), y::$(S1){V, D}) where {V, D} = record_mul(x, y, D)

            LinearAlgebra.:*(x::Transpose{<:Number, <:$(T)}, y::$(S1){V, D}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(S1){V, D}, y::Transpose{<:Number, <:$(T)}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::Adjoint{<:Number, <:$(T)}, y::$(S1){V, D}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(S1){V, D}, y::Adjoint{<:Number, <:$(T)}) where {V, D} = record_mul(x, y, D)

            LinearAlgebra.:*(x::Transpose{<:Number, <:$(S1){V, D}}, y::$(T)) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(T), y::Transpose{<:Number, <:$(S1){V, D}}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::Adjoint{<:Number, <:$(S1){V, D}}, y::$(T)) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$(T), y::Adjoint{<:Number, <:$(S1){V, D}}) where {V, D} = record_mul(x, y, D)

            LinearAlgebra.mul!(out::TrackedArray, x::$(S1), y::$(T)) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::$(T), y::$(S1)) = record_mul!(out, x, y)

            LinearAlgebra.mul!(out::TrackedArray, x::$(S1), y::Transpose{<:Number, <:$(T)}) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::Transpose{<:Number, <:$(T)}, y::$(S1)) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::$(S1), y::Adjoint{<:Number, <:$(T)}) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::Adjoint{<:Number, <:$(T)}, y::$(S1)) = record_mul!(out, x, y)

            LinearAlgebra.mul!(out::TrackedArray, x::Transpose{<:Number, <:$(S1)}, y::$(T)) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::$(T), y::Transpose{<:Number, <:$(S1)}) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::Adjoint{<:Number, <:$(S1)}, y::$(T)) = record_mul!(out, x, y)
            LinearAlgebra.mul!(out::TrackedArray, x::$(T), y::Adjoint{<:Number, <:$(S1)}) = record_mul!(out, x, y)
        end
    end
end

# avoid ambiguities with LinearAlgebra's methods for structured matrices
@static if VERSION < v"1.11"
    for W in (:Diagonal, :(LinearAlgebra.AbstractTriangular))
        @eval begin
            LinearAlgebra.:*(x::$W, y::TrackedVector{V, D}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::$W, y::TrackedMatrix{V, D}) where {V, D} = record_mul(x, y, D)
            LinearAlgebra.:*(x::TrackedMatrix{V, D}, y::$W) where {V, D} = record_mul(x, y, D)
        end
    end
else
    LinearAlgebra.:*(x::Diagonal, y::TrackedVector{V, D}) where {V, D} = record_mul(x, y, D)
end

# avoid ambiguities with StaticArrays
LinearAlgebra.:*(x::StaticMatrix, y::TrackedVector{V, D}) where {V, D} = record_mul(x, y, D)

# forward pass #
#--------------#

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(*)})
    a, b = instruction.input
    mulargpullvalue!(a)
    mulargpullvalue!(b)
    if instruction.output isa Number
        value!(instruction.output, value(a) * value(b))
    else
        mul!(value(instruction.output), value(a), value(b))
    end
    return nothing
end

# reverse pass #
#--------------#

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(*)})
    a, b = instruction.input
    a_tmp, b_tmp = instruction.cache
    output = instruction.output
    output_deriv = deriv(output)
    reverse_mul!(output, output_deriv, a, b, a_tmp, b_tmp)
    unseed!(output)
    return nothing
end

# a * b

function reverse_mul!(output, output_deriv, a, b, a_tmp, b_tmp)
    if istracked(a)
        if a_tmp isa AbstractVector && b isa AbstractMatrix
            # this branch is required for scalar-valued functions that
            # involve outer-products of vectors, for such functions, the target
            # a_temp is a vector, but when b is a matrix, we cannot multiply into a vector,
            # so need to reshape memory to look like matrix (see PositiveFactorizations.jl)
            increment_deriv!(a, seed_mul!(reshape(a_tmp, :, 1), output_deriv, transpose(value(b))))
        else
            increment_deriv!(a, seed_mul!(a_tmp, output_deriv, transpose(value(b))))
        end
    end
    istracked(b) && increment_deriv!(b, mul_seed!(b_tmp, transpose(value(a)), output_deriv))
    return nothing
end

## zero

Base.zero(x::TrackedArray) = track(zero(x.value))
