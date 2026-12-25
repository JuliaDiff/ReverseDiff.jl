using ReverseDiff, Test
using ReverseDiff: TrackedReal, TrackedArray

import ForwardDiff
import IrrationalConstants: log2π

include(joinpath(dirname(@__FILE__), "utils.jl"))

samefields(a, b) = a === b

function samefields(a::TrackedReal, b::TrackedReal)
    same_origin = false
    if isdefined(a, :origin) === isdefined(b, :origin)
        if isdefined(a, :origin)
            same_origin = a.origin === b.origin
        else
            same_origin = true
        end
    end
    return (
        ReverseDiff.value(a) == ReverseDiff.value(b) &&
            ReverseDiff.deriv(a) == ReverseDiff.deriv(b) &&
            ReverseDiff.tape(a) === ReverseDiff.tape(b) &&
            a.index === b.index && same_origin
    )
end

function samefields(a::TrackedArray, b::TrackedArray)
    return (
        ReverseDiff.value(a) == ReverseDiff.value(b) &&
            ReverseDiff.deriv(a) == ReverseDiff.deriv(b) &&
            ReverseDiff.tape(a) === ReverseDiff.tape(b)
    )
end

################
# Constructors #
################

# TrackedReal #
#-------------#

v = rand()
d = rand(Int)
o = [v]
tp = InstructionTape()
t = TrackedReal(v, d, tp, 1, o)

@test t.value === v
@test t.deriv === d
@test t.tape === tp
@test t.index === 1
@test t.origin === o
@test isa(t, TrackedReal{Float64, Int, Vector{Float64}})

t = TrackedReal(v, d, tp)

@test t.value === v
@test t.deriv === d
@test t.tape === tp
@test t.index === ReverseDiff.NULL_INDEX
@test t.origin === nothing
@test isa(t, TrackedReal{Float64, Int, Nothing})

t = TrackedReal(v, d)

@test t.value === v
@test t.deriv === d
@test t.tape === ReverseDiff.NULL_TAPE
# copies keep `NULL_TAPE`
@test deepcopy(t).tape === ReverseDiff.NULL_TAPE
@test t.index === ReverseDiff.NULL_INDEX
@test t.origin === nothing
@test isa(t, TrackedReal{Float64, Int, Nothing})

# TrackedArray #
#--------------#

v = rand(3, 2, 1)
d = rand(Int, 3, 2, 1)
tp = InstructionTape()

t = TrackedArray(v, d, tp)

@test t.value === v
@test t.deriv === d
@test t.tape === tp
@test isa(t, TrackedArray{Float64, Int, 3, Array{Float64, 3}, Array{Int, 3}})

###########
# getters #
###########

# istracked #
#-----------#

@test !(ReverseDiff.istracked(nothing))
@test !(ReverseDiff.istracked(rand()))
@test !(ReverseDiff.istracked([1]))
@test ReverseDiff.istracked(TrackedArray(rand(1), rand(1), InstructionTape()))
@test ReverseDiff.istracked(TrackedReal(1, 1))
@test ReverseDiff.istracked(Any[1])
@test ReverseDiff.istracked([TrackedReal(1, 1)])

# eltypes that cannot hold a tracked value (`TrackedReal <: Real`, but not `<: AbstractFloat`)
@test !(ReverseDiff.istracked(AbstractString["a"]))
@test !(ReverseDiff.istracked(Integer[1]))
@test !(ReverseDiff.istracked(AbstractFloat[1.0]))
# eltypes that can
@test ReverseDiff.istracked(Real[1.0])
@test ReverseDiff.istracked(Number[1.0])
@test ReverseDiff.istracked(AbstractVector[[1.0]])
@test ReverseDiff.istracked(Union{Float64, TrackedReal{Float64, Float64, Nothing}}[1.0])

# a vector of `TrackedArray`s is tracked, and `value` and `tape` see through it
let ta = TrackedArray(rand(2), rand(2), InstructionTape()), v = [ta, ta]
    @test ReverseDiff.istracked(v)
    @test ReverseDiff.value(v) == [ReverseDiff.value(ta), ReverseDiff.value(ta)]
    @test eltype(ReverseDiff.value(v)) === Vector{Float64}
    @test ReverseDiff.tape(v) === ReverseDiff.tape(ta)
end

# value #
#-------#

v, d = rand(), rand()
varr, darr = [v], [d]
any_varr = Any[v]

@test ReverseDiff.value(nothing) === nothing
@test ReverseDiff.value(v) === v
@test ReverseDiff.value(TrackedArray(varr, darr, InstructionTape())) === varr
@test ReverseDiff.value(TrackedReal(v, d)) === v
@test ReverseDiff.value(varr) === varr
@test ReverseDiff.value(any_varr) !== any_varr
@test ReverseDiff.value(any_varr) == any_varr
@test ReverseDiff.value([TrackedReal(v, d)]) == varr

# deriv #
#-------#

v, d = rand(), rand()
varr, darr = [v], [d]
any_varr = Any[v]

@test ReverseDiff.deriv(TrackedArray(varr, darr, InstructionTape())) === darr
@test ReverseDiff.deriv(TrackedReal(v, d)) === d

# valtype #
#---------#

@test ReverseDiff.valtype(TrackedReal(1, 0)) === Int
@test ReverseDiff.valtype(TrackedReal(1.0, 0)) === Float64
@test ReverseDiff.valtype(typeof(TrackedReal(1, 0))) === Int
@test ReverseDiff.valtype(typeof(TrackedReal(1.0, 0))) === Float64
@test ReverseDiff.valtype(TrackedArray([1], [0], InstructionTape())) === Int
@test ReverseDiff.valtype(TrackedArray([1.0], [0], InstructionTape())) === Float64
@test ReverseDiff.valtype(typeof(TrackedArray([1], [0], InstructionTape()))) === Int
@test ReverseDiff.valtype(typeof(TrackedArray([1.0], [0], InstructionTape()))) === Float64

# derivtype #
#-----------#

@test ReverseDiff.derivtype(TrackedReal(1, 0)) === Int
@test ReverseDiff.derivtype(TrackedReal(1, 0.0)) === Float64
@test ReverseDiff.derivtype(typeof(TrackedReal(1, 0))) === Int
@test ReverseDiff.derivtype(typeof(TrackedReal(1, 0.0))) === Float64
@test ReverseDiff.derivtype(TrackedArray([1], [0], InstructionTape())) === Int
@test ReverseDiff.derivtype(TrackedArray([1], [0.0], InstructionTape())) === Float64
@test ReverseDiff.derivtype(typeof(TrackedArray([1], [0], InstructionTape()))) === Int
@test ReverseDiff.derivtype(typeof(TrackedArray([1], [0.0], InstructionTape()))) === Float64

# hasorigin #
#-----------#

@test !(ReverseDiff.hasorigin(rand()))
@test !(ReverseDiff.hasorigin(TrackedReal(rand(), rand())))
@test ReverseDiff.hasorigin(TrackedReal(rand(), rand(), InstructionTape(), 1, [rand()]))

# tape/hastape #
#--------------#

tp = InstructionTape()

null_tape_items = (
    nothing, rand(), [1], Any[1], [TrackedReal(1, 1)], TrackedReal(1, 1),
    TrackedArray(rand(1), rand(1), ReverseDiff.NULL_TAPE),
)
tape_items = (
    [3, TrackedReal(1, 1, tp)], TrackedReal(1, 1, tp),
    TrackedArray(rand(1), rand(1), tp),
)

for i in null_tape_items
    @test ReverseDiff.tape(i) === ReverseDiff.NULL_TAPE
    @test !(ReverseDiff.hastape(i))
end

for i in tape_items
    @test ReverseDiff.tape(i) === tp
    @test ReverseDiff.hastape(i)
    for j in null_tape_items
        @test ReverseDiff.tape(i, j) === tp
        @test ReverseDiff.tape(j, i) === tp
        @test ReverseDiff.tape(i, j, i) === tp
        @test ReverseDiff.tape(j, i, i) === tp
        @test ReverseDiff.tape(i, i, j) === tp
    end
    for j in tape_items
        @test ReverseDiff.tape(i, j) === tp
        @test ReverseDiff.tape(i, j, i) === tp
    end
end

###########
# setters #
###########

v, d = rand(), rand()
v2, d2 = rand(), rand()
varr, darr = rand(3), rand(3)
varr2, darr2 = rand(3), rand(3)

tr = TrackedReal(v, d)
ta = TrackedArray(varr, darr, InstructionTape())

# value! #
#--------#

ReverseDiff.value!(tr, v2)
@test ReverseDiff.value(tr) === v2

ReverseDiff.value!(ta, varr2)
@test ReverseDiff.value(ta) == varr2
@test ReverseDiff.value(ta) === varr

ReverseDiff.value!(tr, v2)
@test ReverseDiff.value(tr) === v2

varr_copy = copy(varr)
ReverseDiff.value!((ta, tr), (varr, v))
@test ReverseDiff.value(tr) === v
@test ReverseDiff.value(ta) == varr_copy
@test ReverseDiff.value(ta) === varr

# deriv! #
#--------#

ReverseDiff.deriv!(tr, d2)
@test ReverseDiff.deriv(tr) === d2

ReverseDiff.deriv!(ta, darr2)
@test ReverseDiff.deriv(ta) == darr2
@test ReverseDiff.deriv(ta) === darr

ReverseDiff.deriv!(tr, d2)
@test ReverseDiff.deriv(tr) === d2

darr_copy = copy(darr)
ReverseDiff.deriv!((ta, tr), (darr, d))
@test ReverseDiff.deriv(tr) === d
@test ReverseDiff.deriv(ta) == darr_copy
@test ReverseDiff.deriv(ta) === darr

# pulling values from origin #
#----------------------------#

ta = TrackedArray(rand(3), rand(3), InstructionTape())
ta1 = ta[1]
v_old = ReverseDiff.value(ta)[1]
v_new = rand()
tr = TrackedReal(v_old, v_old)
varr_copy = copy(ReverseDiff.value(ta))
trs = Any[tr, ta[1], ta[2]]

@test ReverseDiff.pull_value!(nothing) === nothing
@test ReverseDiff.pull_value!([1, 2, 3]) === nothing
@test ReverseDiff.pull_value!(1.0) === nothing

ReverseDiff.value(ta)[1] = v_new
@test ReverseDiff.value(ta1) === v_old
ReverseDiff.pull_value!(ta1)
@test ReverseDiff.value(ta1) === v_new
ReverseDiff.value(ta)[1] = v_old
ReverseDiff.pull_value!(ta1)

@test ReverseDiff.value(tr) === v_old
ReverseDiff.pull_value!(tr)
@test ReverseDiff.value(tr) === v_old

ReverseDiff.pull_value!(ta)
@test ReverseDiff.value(ta) == varr_copy

ReverseDiff.value(ta)[1] = v_new + 1
ReverseDiff.value(ta)[2] = v_new + 2

@test ReverseDiff.value(trs[1]) === ReverseDiff.value(tr)
@test ReverseDiff.value(trs[2]) === varr_copy[1]
@test ReverseDiff.value(trs[3]) === varr_copy[2]

ReverseDiff.pull_value!(trs)

@test ReverseDiff.value(trs[1]) === ReverseDiff.value(tr)
@test ReverseDiff.value(trs[2]) === ReverseDiff.value(ta)[1]
@test ReverseDiff.value(trs[3]) === ReverseDiff.value(ta)[2]

# pulling derivs from origin #
#----------------------------#

ta = TrackedArray(rand(3), rand(3), InstructionTape())
ta1 = ta[1]
d_old = ReverseDiff.deriv(ta)[1]
d_new = rand()
tr = TrackedReal(d_old, d_old)
darr_copy = copy(ReverseDiff.deriv(ta))
trs = Any[tr, ta[1], ta[2]]

@test ReverseDiff.pull_deriv!(nothing) === nothing
@test ReverseDiff.pull_deriv!([1, 2, 3]) === nothing
@test ReverseDiff.pull_deriv!(1.0) === nothing

ReverseDiff.deriv(ta)[1] = d_new
@test ReverseDiff.deriv(ta1) === d_old
ReverseDiff.pull_deriv!(ta1)
@test ReverseDiff.deriv(ta1) === d_new
ReverseDiff.deriv(ta)[1] = d_old
ReverseDiff.pull_deriv!(ta1)

@test ReverseDiff.deriv(tr) === d_old
ReverseDiff.pull_deriv!(tr)
@test ReverseDiff.deriv(tr) === d_old

ReverseDiff.pull_deriv!(ta)
@test ReverseDiff.deriv(ta) == darr_copy

ReverseDiff.deriv(ta)[1] = d_new + 1
ReverseDiff.deriv(ta)[2] = d_new + 2

@test ReverseDiff.deriv(trs[1]) === ReverseDiff.deriv(tr)
@test ReverseDiff.deriv(trs[2]) === darr_copy[1]
@test ReverseDiff.deriv(trs[3]) === darr_copy[2]

ReverseDiff.pull_deriv!(trs)

@test ReverseDiff.deriv(trs[1]) === ReverseDiff.deriv(tr)
@test ReverseDiff.deriv(trs[2]) === ReverseDiff.deriv(ta)[1]
@test ReverseDiff.deriv(trs[3]) === ReverseDiff.deriv(ta)[2]

# push derivs from origin #
#-------------------------#

ta = TrackedArray(rand(3), rand(3), InstructionTape())
ta1 = ta[1]
d_old = ReverseDiff.deriv(ta)[1]
d_new = rand()
tr = TrackedReal(d_old, d_old)
darr_copy = copy(ReverseDiff.deriv(ta))
trs = Any[tr, ta[1], ta[2]]

@test ReverseDiff.push_deriv!(nothing) === nothing
@test ReverseDiff.push_deriv!([1, 2, 3]) === nothing
@test ReverseDiff.push_deriv!(1.0) === nothing

ReverseDiff.deriv!(ta1, d_new)
@test ReverseDiff.deriv(ta)[1] === d_old
ReverseDiff.push_deriv!(ta1)
@test ReverseDiff.deriv(ta)[1] === d_new
ReverseDiff.deriv(ta)[1] = d_old
ReverseDiff.pull_deriv!(ta1)

@test ReverseDiff.deriv(tr) === d_old
ReverseDiff.push_deriv!(tr)
@test ReverseDiff.deriv(tr) === d_old

ReverseDiff.push_deriv!(ta)
@test ReverseDiff.deriv(ta) == darr_copy
@test ReverseDiff.deriv(ta1) === d_old

ReverseDiff.deriv!(trs[2], d_new + 1)
ReverseDiff.deriv!(trs[3], d_new + 2)

@test ReverseDiff.deriv(ta)[1] === darr_copy[1]
@test ReverseDiff.deriv(ta)[2] === darr_copy[2]

ReverseDiff.push_deriv!(trs)

@test ReverseDiff.deriv(ta)[1] === ReverseDiff.deriv(trs[2])
@test ReverseDiff.deriv(ta)[2] === ReverseDiff.deriv(trs[3])

# seed!/unseed! #
#---------------#

v, d = rand(), rand()
varr, darr = rand(3), rand(3)
varr_copy, darr_copy = copy(varr), copy(darr)
ta = TrackedArray(varr, darr, InstructionTape())
tr = TrackedReal(v, d)
trs = Any[tr, ta[1], ta[2]]

@test ReverseDiff.seed!(1.0) === nothing
@test ReverseDiff.unseed!(nothing) === nothing
@test ReverseDiff.unseed!([1, 2, 3]) === nothing
@test ReverseDiff.unseed!(1.0) === nothing

ReverseDiff.unseed!(ta)
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == fill!(similar(darr), 0)
ReverseDiff.deriv!(ta, darr_copy)
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == darr_copy

ReverseDiff.seed!(tr)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === 1.0
ReverseDiff.unseed!(tr)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === 0.0
ReverseDiff.deriv!(tr, d)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d

ReverseDiff.unseed!(trs)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === 0.0
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == [0.0, 0.0, darr_copy[3]]
@test ReverseDiff.value(trs[2]) === varr[1]
@test ReverseDiff.deriv(trs[2]) === 0.0
@test ReverseDiff.value(trs[3]) === varr[2]
@test ReverseDiff.deriv(trs[3]) === 0.0

ReverseDiff.deriv!(ta, darr_copy)
ReverseDiff.deriv!(tr, d)
ReverseDiff.pull_deriv!(trs)
@test trs[1] === tr
@test ReverseDiff.deriv(tr) === d
@test ReverseDiff.deriv(ta) === darr == darr_copy
@test ReverseDiff.deriv(trs[2]) === darr[1]
@test ReverseDiff.deriv(trs[3]) === darr[2]

ReverseDiff.unseed!((tr, ta, trs))
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === 0.0
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == fill!(similar(darr), 0)
@test ReverseDiff.value(trs[2]) === varr[1]
@test ReverseDiff.deriv(trs[2]) === 0.0
@test ReverseDiff.value(trs[3]) === varr[2]
@test ReverseDiff.deriv(trs[3]) === 0.0

# increment deriv #
#-----------------#

x = rand(3)
v, d = rand(), rand()
varr, darr = rand(3), rand(3)
varr_copy, darr_copy = copy(varr), copy(darr)
ta = TrackedArray(varr, darr, InstructionTape())
tr = TrackedReal(v, d)
trs = Any[tr, ta[1], ta[2]]

ReverseDiff.increment_deriv!(tr, x[1])
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d + x[1]
ReverseDiff.deriv!(tr, d)

ta1 = ta[1]
ReverseDiff.deriv!(ta, x)
ReverseDiff.increment_deriv!(ta1, d)
@test ReverseDiff.value(ta1) === ReverseDiff.value(ta)[1] === varr_copy[1]
@test ReverseDiff.deriv(ta1) === ReverseDiff.deriv(ta)[1] === x[1] + d
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.increment_deriv!(ta, x)
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == darr_copy + x
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.increment_deriv!(ta, x[1])
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == darr_copy .+ x[1]
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.increment_deriv!(trs, x)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d + x[1]
@test ReverseDiff.value(trs[2]) === varr[1] === varr_copy[1]
@test ReverseDiff.deriv(trs[2]) === darr[1] === darr_copy[1] + x[2]
@test ReverseDiff.value(trs[3]) === varr[2] === varr_copy[2]
@test ReverseDiff.deriv(trs[3]) === darr[2] === darr_copy[2] + x[3]
ReverseDiff.deriv!(tr, d)
ReverseDiff.deriv!(ta, darr_copy)
ReverseDiff.pull_deriv!(trs)

ReverseDiff.increment_deriv!(trs, x[1])
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d + x[1]
@test ReverseDiff.value(trs[2]) === varr[1] === varr_copy[1]
@test ReverseDiff.deriv(trs[2]) === darr[1] === darr_copy[1] + x[1]
@test ReverseDiff.value(trs[3]) === varr[2] === varr_copy[2]
@test ReverseDiff.deriv(trs[3]) === darr[2] === darr_copy[2] + x[1]
ReverseDiff.deriv!(tr, d)
ReverseDiff.deriv!(ta, darr_copy)
ReverseDiff.pull_deriv!(trs)

# decrement deriv #
#-----------------#

x = rand(3)
v, d = rand(), rand()
varr, darr = rand(3), rand(3)
varr_copy, darr_copy = copy(varr), copy(darr)
ta = TrackedArray(varr, darr, InstructionTape())
tr = TrackedReal(v, d)
trs = Any[tr, ta[1], ta[2]]

ReverseDiff.decrement_deriv!(tr, x[1])
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d - x[1]
ReverseDiff.deriv!(tr, d)

ta1 = ta[1]
ReverseDiff.deriv!(ta, x)
ReverseDiff.decrement_deriv!(ta1, d)
@test ReverseDiff.value(ta1) === ReverseDiff.value(ta)[1] === varr_copy[1]
@test ReverseDiff.deriv(ta1) === ReverseDiff.deriv(ta)[1] === x[1] - d
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.decrement_deriv!(ta, x)
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == darr_copy - x
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.decrement_deriv!(ta, x[1])
@test ReverseDiff.value(ta) === varr == varr_copy
@test ReverseDiff.deriv(ta) === darr == darr_copy .- x[1]
ReverseDiff.deriv!(ta, darr_copy)

ReverseDiff.decrement_deriv!(trs, x)
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d - x[1]
@test ReverseDiff.value(trs[2]) === varr[1] === varr_copy[1]
@test ReverseDiff.deriv(trs[2]) === darr[1] === darr_copy[1] - x[2]
@test ReverseDiff.value(trs[3]) === varr[2] === varr_copy[2]
@test ReverseDiff.deriv(trs[3]) === darr[2] === darr_copy[2] - x[3]
ReverseDiff.deriv!(tr, d)
ReverseDiff.deriv!(ta, darr_copy)
ReverseDiff.pull_deriv!(trs)

ReverseDiff.decrement_deriv!(trs, x[1])
@test ReverseDiff.value(tr) === v
@test ReverseDiff.deriv(tr) === d - x[1]
@test ReverseDiff.value(trs[2]) === varr[1] === varr_copy[1]
@test ReverseDiff.deriv(trs[2]) === darr[1] === darr_copy[1] - x[1]
@test ReverseDiff.value(trs[3]) === varr[2] === varr_copy[2]
@test ReverseDiff.deriv(trs[3]) === darr[2] === darr_copy[2] - x[1]
ReverseDiff.deriv!(tr, d)
ReverseDiff.deriv!(ta, darr_copy)
ReverseDiff.pull_deriv!(trs)

###########
# capture #
###########

v, d = rand(), rand()
varr, darr = rand(3), rand(3)
ta = TrackedArray(varr, darr, InstructionTape())
tr = TrackedReal(v, d)
trs = Any[tr, ta[1], ta[2]]

@test ReverseDiff.capture(ta) === ta
@test ReverseDiff.capture(tr) === v
@test ReverseDiff.capture(TrackedReal(tr, tr)) === v
@test ReverseDiff.capture(TrackedReal(ta[1], tr)) isa eltype(ta)
@test samefields(ReverseDiff.capture(ta[1]), ta[1])
@test all(map(samefields, ReverseDiff.capture(trs), Any[v, ta[1], ta[2]]))

# an array that only holds `TrackedReal`s keeps its eltype, and elements without a tape are copied
for T in (TrackedReal, TrackedReal{<:Real, Float64}, TrackedReal{Float64, Float64})
    local xs, captured
    xs = T[tr, ta[1]]
    captured = ReverseDiff.capture(xs)
    @test captured isa Vector{T}
    @test captured[1] !== tr
    @test samefields(captured[1], TrackedReal(v, zero(d)))
    @test captured[2] === xs[2]
end

########################
# Conversion/Promotion #
########################

v, d = rand(), rand()
varr, darr = rand(3), rand(3)
tp = InstructionTape()
ta = TrackedArray(varr, darr, tp)
tr = TrackedReal(v, d)
ta1 = ta[1]
A = TrackedArray{BigInt, Float64, 1, Array{BigInt, 1}, Array{Float64, 1}}
T = TrackedReal{BigInt, Float64, A}

t2 = convert(TrackedReal{BigFloat, BigFloat, Nothing}, ta1)
recorded = take_recorded!(tp)
@test length(recorded) == 1
instr = first(recorded)
@test instr.func === convert
@test instr.input === ta1
@test samefields(instr.output, TrackedReal(big(varr[1]), big(darr[1]), tp))
@test instr.cache === nothing

@test_throws ArgumentError convert(Float64, tr)
@test_throws ArgumentError convert(BigFloat, tr)

@test samefields(convert(T, 1), T(big(1), 0.0))
@test samefields(convert(TrackedReal{BigInt, Float64, Nothing}, 1), TrackedReal(big(1), 0.0))

@test convert(typeof(tr), tr) === tr
@test convert(typeof(ta), ta) === ta
@test convert(typeof(ta1), ta1) === ta1

# an untracked field cannot hold a tracked number without dropping its tape
@test_throws ArgumentError convert(typeof(tr), TrackedReal(ta1, 0.0))
@test_throws ArgumentError convert(typeof(tr), TrackedReal(1.0, ta1))
@test_throws ArgumentError ReverseDiff.increment_deriv!(TrackedReal(1.0, 0.0), ta1)
@test_throws ArgumentError ReverseDiff.decrement_deriv!(TrackedReal(1.0, 0.0), ta1)

@test promote_type(T, Bool) === T
@test promote_type(T, Int32) === T
@test promote_type(T, Int64) === T
@test promote_type(T, Integer) === TrackedReal{BigInt, Float64, A}
@test promote_type(T, typeof(ℯ)) === TrackedReal{BigFloat, Float64, A}
@test promote_type(T, typeof(π)) === TrackedReal{BigFloat, Float64, A}
@test promote_type(T, typeof(log2π)) === TrackedReal{BigFloat, Float64, A}
@test promote_type(TrackedReal{Float32, Float64, A}, typeof(π)) === TrackedReal{Float32, Float64, A}
@test promote_type(T, Rational{Int}) === TrackedReal{Rational{BigInt}, Float64, A}
@test promote_type(T, BigFloat) === TrackedReal{BigFloat, Float64, A}
@test promote_type(T, BigInt) === T
@test promote_type(T, Float64) === TrackedReal{BigFloat, Float64, A}
@test promote_type(T, AbstractFloat) === TrackedReal{BigFloat, Float64, A}
@test promote_type(T, Real) === Real
@test promote_type(T, ForwardDiff.Dual{:tag, Float64, 1}) === TrackedReal{ForwardDiff.Dual{:tag, BigFloat, 1}, Float64, A}
@test promote_type(T, TrackedReal{BigFloat, BigFloat, Nothing}) === TrackedReal{BigFloat, BigFloat, Nothing}
@test promote_type(T, T) === T

# no common tracked type with an abstract value type
let abstract_value = TrackedReal{Real, Float64, A}
    @test promote_type(abstract_value, BigInt) === Real
    @test promote_type(BigInt, abstract_value) === Real
    @test promote_type(abstract_value, T) === typejoin(abstract_value, T)
end

# the element type of an array of tracked numbers with different origins (#345)
@testset "promotion with an open origin" begin
    open_origin = TrackedReal{Float64, Float64}
    closed = TrackedReal{Float64, Float64, Nothing}
    for S in (closed, TrackedReal{Float64, Float64, A}, TrackedReal{Float32, Float64})
        @test promote_type(open_origin, S) === closed
        @test promote_type(S, open_origin) === closed
    end
    big_value = TrackedReal{BigFloat, Float64, A}
    @test promote_type(open_origin, big_value) === promote_type(big_value, open_origin) === TrackedReal{BigFloat, Float64, Nothing}
    @test promote_type(open_origin, Real) === Real

    function f(x)
        # `x[1]` and `x[1] * x[2]` have different origins, so the comprehension leaves the origin open
        xs = [i == 1 ? x[1] : x[1] * x[2] for i in 1:2]
        S = promote_type(eltype(xs), typeof(x[1] * 1.0))
        return sum(log, S[xs...])
    end
    x1, x2 = [0.3, 0.4], [0.7, 0.9]
    @test ReverseDiff.gradient(f, x1) ≈ ForwardDiff.gradient(f, x1)
    tp = ReverseDiff.compile(ReverseDiff.GradientTape(f, x2))
    @test ReverseDiff.gradient!(tp, x1) ≈ ForwardDiff.gradient(f, x1)
end

###########################
# AbstractArray Interface #
###########################

varr, darr = rand(3, 3), rand(3, 3)
tp = InstructionTape()
ta = TrackedArray(varr, darr, tp)

@test isa(similar(ta), Matrix{eltype(ta)})

for T in (UInt, Int)
    @test samefields(ta[T(2)], TrackedReal(varr[2], darr[2], tp, 2, ta))
    @test samefields(ta[T(2), T(3)], TrackedReal(varr[2, 3], darr[2, 3], tp, 8, ta))
    S = T === UInt ? Int : UInt
    @test samefields(ta[S(2), T(3)], TrackedReal(varr[2, 3], darr[2, 3], tp, 8, ta))
end

ta_sub = ta[:, :]
idx = ReverseDiff.index_iterable(axes(ta), (:, :))
@test collect(idx) == [(i, j) for i in 1:3, j in 1:3]
@test samefields(ta_sub, ta)
recorded = take_recorded!(tp)
@test length(recorded) == 1
instr = first(recorded)
@test instr.func === getindex
@test instr.input === (ta, idx)
@test samefields(instr.output, ta)
@test instr.cache === nothing

for T in (UInt, Int)
    local ta_sub, idx, recorded, instr
    ta_sub = ta[:, T(1):T(2)]
    idx = ReverseDiff.index_iterable(axes(ta), (:, T(1):T(2)))
    @test collect(idx) == [(i, j) for i in 1:3, j in 1:2]
    @test samefields(ta_sub, TrackedArray(varr[:, 1:2], darr[:, 1:2], tp))
    recorded = take_recorded!(tp)
    @test length(recorded) == 1
    instr = first(recorded)
    @test instr.func === getindex
    @test instr.input === (ta, idx)
    @test samefields(instr.output, TrackedArray(varr[:, 1:2], darr[:, 1:2], tp))
    @test instr.cache === nothing

    ta_sub = ta[T(2):T(3), :]
    idx = ReverseDiff.index_iterable(axes(ta), (T(2):T(3), :))
    @test collect(idx) == [(i, j) for i in 2:3, j in 1:3]
    @test samefields(ta_sub, TrackedArray(varr[2:3, :], darr[2:3, :], tp))
    recorded = take_recorded!(tp)
    @test length(recorded) == 1
    instr = first(recorded)
    @test instr.func === getindex
    @test instr.input === (ta, idx)
    @test samefields(instr.output, TrackedArray(varr[2:3, :], darr[2:3, :], tp))
    @test instr.cache === nothing

    S = T === UInt ? Int : UInt
    for U in (S, T)
        ta_sub = ta[S(1):S(2), T(2):T(3)]
        idx = ReverseDiff.index_iterable(axes(ta), (S(1):S(2), T(2):T(3)))
        @test collect(idx) == [(i, j) for i in 1:2, j in 2:3]
        @test samefields(ta_sub, TrackedArray(varr[1:2, 2:3], darr[1:2, 2:3], tp))
        recorded = take_recorded!(tp)
        @test length(recorded) == 1
        instr = first(recorded)
        @test instr.func === getindex
        @test instr.input === (ta, idx)
        @test samefields(instr.output, TrackedArray(varr[1:2, 2:3], darr[1:2, 2:3], tp))
        @test instr.cache === nothing
    end

    ta_sub = ta[T(2):T(6)]
    idx = ReverseDiff.index_iterable(axes(ta), (T(2):T(6),))
    @test collect(idx) == [(i,) for i in 2:6]
    @test samefields(ta_sub, TrackedArray(varr[2:6], darr[2:6], tp))
    recorded = take_recorded!(tp)
    @test length(recorded) == 1
    instr = first(recorded)
    @test instr.func === getindex
    @test instr.input === (ta, idx)
    @test samefields(instr.output, TrackedArray(varr[2:6], darr[2:6], tp))
    @test instr.cache === nothing
end

ta_sub = ta[:]
idx = ReverseDiff.index_iterable(axes(ta), (:,))
@test collect(idx) == [(i, j) for i in 1:3, j in 1:3]
@test samefields(ta_sub, TrackedArray(varr[:], darr[:], tp))
recorded = take_recorded!(tp)
@test length(recorded) == 1
instr = first(recorded)
@test instr.func === getindex
@test instr.input === (ta, idx)
@test samefields(instr.output, TrackedArray(varr[:], darr[:], tp))
@test instr.cache === nothing

# logical indices (`Bool <: Integer`, so they reach the generic `getindex`)
rowmask, colmask = [true, false, true], BitVector([false, true, true])
mask = [true false true; false true false; true false true]

for inds in ((rowmask, :), (:, colmask), (rowmask, 2:3), (mask,), (vec(mask),))
    @test samefields(@inferred(ta[inds...]), TrackedArray(varr[inds...], darr[inds...], tp))
    @test length(take_recorded!(tp)) == 1
end

# a 0-d array has no index to dispatch on (#126)
tp0 = InstructionTape()
ta0 = TrackedArray(fill(varr[1]), fill(darr[1]), tp0)
@test samefields(ta0[], ta0[1])
@test samefields(ta0[], ta0[CartesianIndex()])
@test ta0[].origin === ta0
@test isempty(take_recorded!(tp0))

# `view` aliases the parent's buffers, so nothing needs to be recorded
ta_view = @inferred view(ta, :, 2)
@test samefields(ta_view, TrackedArray(varr[:, 2], darr[:, 2], tp))
@test isempty(take_recorded!(tp))
@test parent(ReverseDiff.value(ta_view)) === varr
@test parent(ReverseDiff.deriv(ta_view)) === darr

# views that aren't `IndexLinear` are materialized through `getindex` instead
@test samefields(@inferred(view(ta, 1:2, :)), TrackedArray(varr[1:2, :], darr[1:2, :], tp))
@test length(take_recorded!(tp)) == 1

# recording a view must not scale with its length
function view_allocs(d)
    t = TrackedArray(rand(d), zeros(d), InstructionTape())
    return @allocated sum(view(t, 2:d))
end
view_allocs(10)
@test view_allocs(10) == view_allocs(100)

for inds in ((:, 2), (2, :), (1:2, 2:3), (:, 1:2), (1:2, :), ([1, 3], :), (:, :), (1:2, 3), (1, 2))
    @test size(@inferred(view(ta, inds...))) === size(view(varr, inds...))
    empty!(tp)
end

@test IndexStyle(ta) === IndexLinear()

@test Base.size(ta) === size(varr)

@test Base.copy(ta) === ta

@test float(ta) === ta

# as built for the inner tape of a Hessian
ta_nested = ReverseDiff.track(collect(ta), eltype(ta), tp)
@test float(ta_nested) === ta_nested

# mapped, not broadcast: `samefields` compares tracked fields, which `Dual`s do not carry
@test all(map(samefields, ta, copyto!(similar(ta), ta)))

####################
# `Real` Interface #
####################

v_int, v_float, d = rand(Int), rand(), rand()
v_float2, d2 = rand(), rand()
tp = InstructionTape()
tr_int = TrackedReal(v_int, d, tp)
tr_float = TrackedReal(v_float, d, tp)
tr_float2 = TrackedReal(v_float2, d2, tp)
tr_float32 = TrackedReal(Float32(v_float), Float32(d), tp)

@test hash(tr_float) === hash(v_float)
@test hash(tr_float, hash(1)) === hash(v_float, hash(1))

@test deepcopy(tr_float) === tr_float
@test copy(tr_float) === tr_float

@test samefields(float(tr_int), TrackedReal{Float64, Float64, Nothing}(float(v_int), zero(d), tp))
@test float(tr_float) === tr_float
@test float(tr_float32) === tr_float32

@test samefields(one(tr_float), typeof(tr_float)(one(v_float)))

@test samefields(zero(tr_float), typeof(tr_float)(zero(v_float)))

# an eltype whose origin is free still has both identities (#172)
@test samefields(one(TrackedReal{Float64, Float64}), TrackedReal{Float64, Float64, Nothing}(1.0))
@test samefields(zero(TrackedReal{Float64, Float64}), TrackedReal{Float64, Float64, Nothing}(0.0))

tr_rand = rand(TrackedReal{Int, Float64, Nothing})
@test samefields(tr_rand, TrackedReal{Int, Float64, Nothing}(ReverseDiff.value(tr_rand)))

tr_rand = rand(MersenneTwister(1), TrackedReal{Int, Float64, Nothing})
@test samefields(tr_rand, TrackedReal{Int, Float64, Nothing}(ReverseDiff.value(tr_rand)))

@test eps(tr_float) === eps(v_float)
@test eps(typeof(tr_float)) === eps(Float64)

@test floatmin(typeof(tr_float)) === floatmin(Float64)
@test floatmin(typeof(tr_float32)) === floatmin(Float32)
@test floatmax(typeof(tr_float)) === floatmax(Float64)
@test floatmax(typeof(tr_float32)) === floatmax(Float32)

@test floor(tr_float) === floor(v_float)
@test floor(Int, tr_float) === floor(Int, v_float)

@test ceil(tr_float) === ceil(v_float)
@test ceil(Int, tr_float) === ceil(Int, v_float)

@test fld(tr_float, tr_float2) === fld(v_float, v_float2)
@test fld(tr_float, v_float2) === fld(v_float, v_float2)
@test fld(v_float, tr_float2) === fld(v_float, v_float2)

@test cld(tr_float, tr_float2) === cld(v_float, v_float2)
@test cld(tr_float, v_float2) === cld(v_float, v_float2)
@test cld(v_float, tr_float2) === cld(v_float, v_float2)

@test div(tr_float, tr_float2) === div(v_float, v_float2)
@test div(v_float, tr_float2) === div(v_float, v_float2)
@test div(tr_float, v_float2) === div(v_float, v_float2)

for r in (RoundUp, RoundDown)
    @test div(tr_float, tr_float2, r) === div(v_float, v_float2, r)
    @test div(v_float, tr_float2, r) === div(v_float, v_float2, r)
    @test div(tr_float, v_float2, r) === div(v_float, v_float2, r)
end

@test trunc(tr_float) === trunc(v_float)
@test trunc(Int, tr_float) === trunc(Int, v_float)

@test round(tr_float) === round(v_float)
@test round(Int, tr_float) === round(Int, v_float)

f = rand()
tr1 = ReverseDiff.TrackedReal(f, rand(), tp)
tr2 = ReverseDiff.TrackedReal(2 * f, rand(), tp)
tr3 = ReverseDiff.TrackedReal(f + eps(f), rand(), tp)

@test isapprox(tr1, tr2) == false
@test isapprox(tr1, tr3) == true

################
# track/track! #
################

v, d = rand(), rand()
varr, darr = rand(3), rand(3)
tp = InstructionTape()

@test samefields(ReverseDiff.track(v, tp), TrackedReal(v, zero(v), tp))
@test samefields(ReverseDiff.track(v, Int, tp), TrackedReal(v, zero(Int), tp))

@test samefields(ReverseDiff.track(varr, tp), TrackedArray(varr, fill!(similar(varr), 0), tp))
@test samefields(ReverseDiff.track(varr, Int, tp), TrackedArray(varr, fill(0, size(varr)), tp))

tr = TrackedReal(v, d, tp)
x = rand()
ReverseDiff.track!(tr, x)

@test samefields(tr, TrackedReal(x, zero(x), tp))

ta = TrackedArray(varr, darr, tp)
x = rand(3)
ReverseDiff.track!(ta, x)

@test samefields(ta, TrackedArray(x, fill!(similar(x), 0), tp))

ta = TrackedArray(varr, darr, tp)
trs = similar(ta)
tp2 = InstructionTape()
@test isa(trs, Vector{eltype(ta)})
trs = similar(ta, TrackedReal{Float64, Float64, Nothing})
track!(trs, varr, tp2)
for i in eachindex(trs)
    @test samefields(trs[i], track(varr[i], tp2))
end
track!(trs, [1, 2, 3], tp2)
@test all(i -> samefields(trs[i], track(Float64(i), tp2)), 1:3)
@test isempty(take_recorded!(tp2))
# the tape of a tracked output must not be dropped
@test_throws ArgumentError track!(trs, ta, tp2)

###################
# Pretty Printing #
###################

@test occursin(r"^TrackedReal<\w{3}>\(1\.0, 0\.0, ---, ---\)$", repr(TrackedReal(1.0, 0.0)))
ta = TrackedArray([1.0, 2.0], [0.0, 3.0], InstructionTape())
@test occursin(r"^TrackedReal<\w{3}>\(2\.0, 3\.0, \w{3}, 2, \w{3}\)$", repr(ta[2]))
