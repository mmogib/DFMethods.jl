# nonmonotone_armijo.jl — Custom line search: non-monotone Armijo.
#
# Pattern demonstrated: the line-search contract via `CommonSolve.init` /
# `CommonSolve.solve!`, with a mutable cache that carries state ACROSS
# `solve!` calls (the residual-norm history window). All other extension
# contracts in DFMethods are stateless or use `init_state`; line searches
# are unique in that the cache itself is the state container.
#
# Reference: Grippo, L., Lampariello, F., & Lucidi, S. (1986). A
# nonmonotone line search technique for Newton's method. SIAM Journal on
# Numerical Analysis 23(4): 707–716.
# https://doi.org/10.1137/0723046
#
# Acceptance rule: accept step α if both
#     ‖F(z)‖² ≤ max_{j ∈ window} ‖F(z_j)‖² − σ α² ‖d‖²
#     −F(z)' d ≥ σ α ‖d‖²
# where the window is the M most recent accepted residuals. Standard
# (monotone) Armijo is recovered with M = 1. The second condition gives
# F(z)' (w − z) > 0, which the default `SolodovSvaiterProjection` update
# needs: without it the update can move away from the solution.
#
# Run:
#   cd DFMethods.jl/
#   julia --project=. examples/nonmonotone_armijo.jl

using DFMethods
using LinearAlgebra
using SciMLBase
using CommonSolve
using LineSearch

# ── The custom subtype ─────────────────────────────────────────────────
Base.@kwdef struct NonmonotoneArmijo <: LineSearch.AbstractLineSearchAlgorithm
    σ::Float64    = 1e-4
    ρ::Float64    = 0.6
    memory::Int   = 5       # M, sliding-window size
    maxbt::Int    = 50
end

# ── Cache: mutable, holds the residual history across solve! calls ────
mutable struct NonmonotoneCache{T<:AbstractFloat, F} <: LineSearch.AbstractLineSearchCache
    F::F
    alg::NonmonotoneArmijo
    z_cache::Vector{T}
    fu_cache::Vector{T}
    history::Vector{T}         # recent ‖F(z)‖² values (oldest first)
    n_evals::Int
end

# Adapter to call the user's F uniformly (handles both in-place and out-of-place).
function _wrap_F(prob::SciMLBase.NonlinearProblem)
    f, p = prob.f, prob.p
    if SciMLBase.isinplace(f)
        return (out, x) -> (f(out, x, p); nothing)
    else
        return (out, x) -> (val = f(x, p); copyto!(out, val); nothing)
    end
end

# ── `init` returns the cache. Called once per solve, at init_cache time. ──
function CommonSolve.init(prob::SciMLBase.NonlinearProblem,
                          alg::NonmonotoneArmijo, fu, u; kwargs...)
    T = eltype(u)
    return NonmonotoneCache(_wrap_F(prob), alg,
                            Vector{T}(undef, length(u)),
                            Vector{T}(undef, length(u)),
                            T[],         # empty history at solve start
                            0)
end

# ── `solve!` performs the backtracking search; updates history on accept. ──
function CommonSolve.solve!(cache::NonmonotoneCache,
                            u::AbstractVector, du::AbstractVector)
    T = eltype(u)
    # σ, ρ are Float64 hyperparameters (Approach A); coerce to T at boundary.
    σ     = T(cache.alg.σ)
    ρ     = T(cache.alg.ρ)
    M     = cache.alg.memory
    maxbt = cache.alg.maxbt
    cache.n_evals = 0

    d_norm_sq = zero(T)
    @inbounds for j in eachindex(du)
        d_norm_sq += du[j] * du[j]
    end

    # Non-monotone reference: max of recent ‖F‖². It is +Inf on the first
    # iteration, where only the separation condition decides.
    Fmax_sq = isempty(cache.history) ? T(Inf) : maximum(cache.history)

    α = one(T)
    for _ in 0:maxbt
        @inbounds @simd for j in eachindex(u)
            cache.z_cache[j] = u[j] + α * du[j]
        end
        cache.F(cache.fu_cache, cache.z_cache)
        cache.n_evals += 1

        Fz_sq     = sum(abs2, cache.fu_cache)
        separated = -dot(cache.fu_cache, du) >= σ * α * d_norm_sq

        if separated && Fz_sq <= Fmax_sq - σ * α^2 * d_norm_sq
            push!(cache.history, Fz_sq)
            length(cache.history) > M && popfirst!(cache.history)
            return LineSearch.LineSearchSolution(α, SciMLBase.ReturnCode.Success)
        end
        α *= ρ
    end
    return LineSearch.LineSearchSolution(α, SciMLBase.ReturnCode.Failure)
end

# ── Demo: F(u) = c .* u - sin(u) with 2 ≤ cᵢ ≤ 5, solution u* = 0 ──────
#
# Strongly monotone. With c = 1 the Jacobian vanishes at u* and the solve
# is much slower.
c = range(2, 5; length = 100)
F(u, p) = c .* u .- sin.(u)
prob    = NonlinearProblem(F, ones(100))
alg     = DFProjection(; linesearch = NonmonotoneArmijo(memory = 5),
                         abstol     = 1e-6,
                         maxiters   = 1000)

sol = solve(prob, alg)
println("NonmonotoneArmijo line search on F(u) = c .* u - sin(u) (n = 100):")
println("  retcode = ", sol.retcode)
println("  ‖u‖     = ", round(norm(sol.u); digits = 10))
println("  iters   = ", sol.stats.nsteps)
println("  F evals = ", sol.stats.nf)
