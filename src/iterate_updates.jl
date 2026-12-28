# iterate_updates.jl — Pluggable iterate-update strategies (Section A).
#
# Steps 6–7 of the algorithm (hyperplane construction + projection in the
# default case) factor out into an `AbstractIterateUpdate` strategy. Each
# strategy implements
#
#     update_iterate!(x_new, rule, ctx)
#
# where `ctx` is a NamedTuple carrying the inputs needed to produce
# `x_{k+1}` from the post-line-search state `(w, d, α, z, Fw, Fz)`.
#
# Four concrete strategies ship:
#   SolodovSvaiterProjection  — default; hyperplane projection (Solodov & Svaiter 1999)
#   DirectUpdate              — x_{k+1} = project(z, set); simplest baseline
#   ProjectedUpdate(γ)        — x_{k+1} = P_X(w - γ·λ·F(z)); every iterate is in X
#   HalpernUpdate(β)          — x_{k+1} = β·x_0 + (1-β)·z; averaging variant (Halpern 1967)

# Default: strategies are stateless (see init_state contract in types.jl).
init_state(::AbstractIterateUpdate, prob, x0, alg) = nothing

# ============================================================================
# SolodovSvaiterProjection — hyperplane projection (Solodov & Svaiter 1999)
# ============================================================================

"""
    SolodovSvaiterProjection(; γ = 1.0)

Default iterate-update strategy. Implements the hyperplane projection
scheme of Solodov & Svaiter (1999): given the trial point `z` with
residual `F(z)`, construct the separating hyperplane
`H_k = {x : F(z)' (x − z) ≤ 0}` and project the target
`w − γ·λ_k F(z)` onto `X ∩ H_k` to tolerance
`ε_k = (ζ²/2) ‖γ·λ_k F(z)‖² = (ζ²/2) γ² λ_k² ‖F(z)‖²`.

The 1999 scheme assumes exact projection onto `X ∩ H_k`. DFMethods
realizes it through the inexact-projection refinement standard in the
broader Solodov–Svaiter inexact-projection lineage: a Dykstra inner
loop terminated at the tolerance `ε_k` above (driven by `approx_project_X_halfspace!`).
For `X = RealSpace` the inner solver collapses to a single exact
halfspace projection regardless of `ε_k`.

The inner loop is followed by one projection onto `X`, so `x_{k+1} ∈ X`
to the accuracy of `project!`. This holds even when `X ∩ H_k` is empty,
which can happen if `z_k ∉ X` and `F` is monotone only on `X`.

The relaxation factor `γ ∈ (0, 2)` controls the step length past the
separating hyperplane. The convergence bound for this family carries a
factor of `γ(2 − γ)` (maximized at `γ = 1`); some derivative-free
projection methods set `γ` larger (e.g. `1.6`–`1.8`) to trade theoretical
contraction for empirical speed on test problems.

# Parameters
- `γ::Float64 = 1.0`: relaxation factor; must lie in `(0, 2)`.

# Caveat on under-relaxation (γ < 1)
For `X = RealSpace` the target `w − γ·λ·F(z)` with `γ < 1` lies on the
strict-violation side of `H_k`; the exact halfspace projection then
brings it back to the boundary, recovering the `γ = 1` iterate. In
short, **`γ ≤ 1` cancels in `RealSpace`**. The relaxation has effect for
`γ > 1` (target sits inside `H_k`, projection no-op) and for non-trivial
`X` (joint projection onto `X ∩ H_k` is shaped by both constraints). The
`ε_k` tolerance is scaled by `γ²` so Dykstra stops to a constant
fractional accuracy of the projection step regardless of `γ`.
"""
Base.@kwdef struct SolodovSvaiterProjection <: AbstractIterateUpdate
    γ::Float64 = 1.0
end

"""
    SolodovSvaiterState

Per-solve state for `SolodovSvaiterProjection`. Holds the projection
target buffer and Dykstra's four inner buffers.
"""
struct SolodovSvaiterState{T<:AbstractFloat}
    proj_target::Vector{T}
    proj_p::Vector{T}
    proj_q::Vector{T}
    proj_scratch::Vector{T}
    proj_out_prev::Vector{T}
end

function SolodovSvaiterState{T}(n::Int) where T<:AbstractFloat
    SolodovSvaiterState{T}(
        Vector{T}(undef, n),
        zeros(T, n), zeros(T, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
    )
end

init_state(::SolodovSvaiterProjection, prob, x, alg) =
    SolodovSvaiterState{eltype(x)}(length(x))

function update_iterate!(x_new::AbstractVector,
                          rule::SolodovSvaiterProjection, ctx)
    w, d, z      = ctx.w, ctx.d, ctx.z
    Fz           = ctx.Fz
    set          = ctx.set
    ζ            = ctx.ζ
    inner_maxiter = ctx.inner_maxiter
    state        = ctx.state
    T            = eltype(w)
    γ            = T(rule.γ)

    # Compute λ_k = F(z)' (w − z) / ‖F(z)‖² and ‖F(z)‖²
    inner_wz   = zero(T)
    inner_Fz_z = zero(T)
    Fz_norm_sq = zero(T)
    @inbounds for i in eachindex(w)
        inner_wz   += Fz[i] * (w[i] - z[i])
        inner_Fz_z += Fz[i] * z[i]
        Fz_norm_sq += Fz[i] * Fz[i]
    end
    λ = inner_wz / Fz_norm_sq

    # target = w - γ·λ·F(z)
    @inbounds @simd for i in eachindex(w)
        state.proj_target[i] = w[i] - γ * λ * Fz[i]
    end

    # ε_k = (ζ²/2) ‖γ·λ F(z)‖² = (ζ²/2) γ² λ² ‖F(z)‖²
    # — scales with the actual projection-step magnitude so Dykstra
    # stops to a constant fractional accuracy across γ.
    ε_k = T(0.5) * γ * γ * T(ζ)^2 * λ * λ * Fz_norm_sq

    # Project onto X ∩ H_k
    approx_project_X_halfspace!(x_new, state.proj_target,
                                 set, Fz, inner_Fz_z, ε_k,
                                 state.proj_p, state.proj_q,
                                 state.proj_scratch, state.proj_out_prev;
                                 maxiter = inner_maxiter)
    return x_new
end

# ============================================================================
# DirectUpdate (x_{k+1} = project(z, set))
# ============================================================================

"""
    DirectUpdate()

Stateless update: `x_{k+1} = project(z, set)`. Simplest possible scheme —
take the trial point and project it onto the feasible set. Useful as a
baseline for comparison and as a building block in higher-level methods.
"""
struct DirectUpdate <: AbstractIterateUpdate end

# init_state inherits the AbstractIterateUpdate default — `nothing`.

function update_iterate!(x_new::AbstractVector, ::DirectUpdate, ctx)
    project!(x_new, ctx.z, ctx.set)
    return x_new
end

# ============================================================================
# ProjectedUpdate (x_{k+1} = P_X(w - γ·λ·F(z)))
# ============================================================================

"""
    ProjectedUpdate(; γ = 1.0)

Relaxed projection step that keeps every iterate feasible:

```
x_{k+1} = P_X(w_k − γ·λ_k F(z_k)),    λ_k = F(z_k)' (w_k − z_k) / ‖F(z_k)‖²
```

The step moves from `w_k` towards the separating hyperplane
`H_k = {x : F(z_k)' (x − z_k) = 0}` (reaching it at `γ = 1`), and the
result is projected onto `X`. The last operation is `project!`, so
`x_{k+1} ∈ X` to the accuracy of that projection. The cost is one
projection onto `X` per iteration, with no inner loop over `X ∩ H_k`;
the `DFProjection` options `ζ` and `inner_maxiter` have no effect.

[`SolodovSvaiterProjection`](@ref) differs in that it first projects onto
`X ∩ H_k`, approximately, with an inner loop. For `X = RealSpace` the two
rules agree at `γ = 1`.

# Parameters
- `γ::Float64 = 1.0`: relaxation factor; must lie in `(0, 2)`, otherwise
  an `ArgumentError` is thrown.

# Convergence
Let `x*` be a solution with `F(z_k)' (z_k − x*) ≥ 0`. Since `P_X` is
nonexpansive and `x* ∈ X`,

```
‖x_{k+1} − x*‖² ≤ ‖w_k − x*‖² − γ(2 − γ) (F(z_k)' (w_k − z_k))² / ‖F(z_k)‖²
```

which is why `γ` must lie in `(0, 2)`. As for the default rule, the line
search must ensure `λ_k > 0`. The assumption can fail when `z_k ∉ X` and
`F` is monotone only on `X`; the iterates are still feasible then, but this
estimate does not apply.

# References
- Jin, Wang & Deng (2026), JOTA **208**(1), 37, eq. (6).
- Jiang, Luo & Jian (2026), JOTA **210**(3), 64, eqs. (21)–(22).
- Hamiss, Alshahrani & Uddin (2027), Appl. Numer. Math. **233**, 217–244,
  Algorithm 1.
"""
Base.@kwdef struct ProjectedUpdate <: AbstractIterateUpdate
    γ::Float64 = 1.0
    function ProjectedUpdate(γ::Real)
        0 < γ < 2 ||
            throw(ArgumentError("ProjectedUpdate: need 0 < γ < 2, got γ = $γ"))
        return new(Float64(γ))
    end
end

# Per-solve state: one buffer for the point that is projected onto X.
init_state(::ProjectedUpdate, prob, x, alg) = similar(x)

function update_iterate!(x_new::AbstractVector, rule::ProjectedUpdate, ctx)
    w, z, Fz = ctx.w, ctx.z, ctx.Fz
    target   = ctx.state
    T        = eltype(w)

    inner_wz   = zero(T)   # F(z)' (w − z)
    Fz_norm_sq = zero(T)   # ‖F(z)‖²  (step! guarantees F(z) ≠ 0)
    @inbounds for i in eachindex(w)
        inner_wz   += Fz[i] * (w[i] - z[i])
        Fz_norm_sq += Fz[i] * Fz[i]
    end
    step = T(rule.γ) * inner_wz / Fz_norm_sq

    @inbounds @simd for i in eachindex(w)
        target[i] = w[i] - step * Fz[i]
    end
    project!(x_new, target, ctx.set)
    return x_new
end

# ============================================================================
# HalpernUpdate (averaging with the initial iterate)
# ============================================================================

"""
    HalpernUpdate(β)

Halpern-style averaging with feasibility maintenance:

```
x_{k+1} = P_X(β · x_0 + (1 − β) · z_k)
```

where `P_X` is projection onto the problem's feasibility set `X`. The
trial point `z_k = w_k + α_k d_k` is generally infeasible, so the final
projection is required to maintain the framework invariant `x_k ∈ X`.

The parameter `β` is either a scalar (constant across iterations) or a
callable `β(k) -> Float64` (per-iteration schedule, e.g.
`k -> 1 / (k + 2)` for the classical schedule with strong convergence
to the nearest fixed point).

# Reference

Halpern, B. (1967). *Fixed Points of Nonexpanding Maps.* Bulletin of the
AMS **73**(6): 957–961.
[doi:10.1090/S0002-9904-1967-11864-0](https://doi.org/10.1090/S0002-9904-1967-11864-0).
"""
struct HalpernUpdate{B} <: AbstractIterateUpdate
    β::B
end

"""
    HalpernState

Per-solve state for `HalpernUpdate`: holds a copy of the initial
feasible iterate `x_0` and a scratch buffer for the pre-projection
combination `β·x_0 + (1-β)·z_k`.
"""
struct HalpernState{T<:AbstractFloat}
    x0::Vector{T}
    combination_buf::Vector{T}
end

function init_state(rule::HalpernUpdate, prob, x, alg)
    # x is already projected onto the resolved set by init_cache; copy
    # here, preserving its element type T (closes a v0.1.0 latent bug
    # where x was force-coerced to Float64).
    T = eltype(x)
    return HalpernState{T}(copy(x), Vector{T}(undef, length(x)))
end

@inline _halpern_β(β::Number, k) = Float64(β)
@inline _halpern_β(β,        k) = Float64(β(k))

function update_iterate!(x_new::AbstractVector, rule::HalpernUpdate, ctx)
    state = ctx.state
    buf   = state.combination_buf
    T     = eltype(buf)
    # _halpern_β returns Float64 (Approach A boundary, same pattern as
    # inertial_coef); coerce to T here for type-stable inner loop.
    β     = T(_halpern_β(rule.β, ctx.k))
    @inbounds @simd for i in eachindex(buf)
        buf[i] = β * state.x0[i] + (one(T) - β) * ctx.z[i]
    end
    project!(x_new, buf, ctx.set)
    return x_new
end
