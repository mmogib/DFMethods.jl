# anderson_update.jl — Custom iterate update: Anderson acceleration.
#
# Pattern demonstrated: an iterate update that WRAPS another one. The inner
# update produces the ordinary next point v_k; the wrapper keeps a short
# history in its own state and may replace v_k by a better combination of
# recent points.
#
# With r_j = v_j − x_j over the last m + 1 iterations, for k ≥ 1:
#   1. weights a minimize ‖Σ a_j r_j‖ subject to Σ a_j = 1, a_j ≥ 0;
#   2. x^a = Σ a_j x_j,  r^a = Σ a_j r_j;
#   3. if ‖x^a − v_k‖ ≤ c / k^(1+ε), take x_{k+1} = x^a + b_k r^a with
#      b_k = min(b, 1 / (k^(1+ε) ‖r^a‖)); otherwise x_{k+1} = v_k.
#
# The result is a convex combination of points of X, so it stays in X. The
# test in step 3 is what the convergence proof rests on. The proof assumes
# no inertia, so use `inertial = NoInertial()`.
#
# Averaging can also move away from a v_k that is already a solution. The
# paper therefore stops if ‖F(v_k)‖ is small enough. An update does not
# receive F, so pass it as `F` (a function of x only) together with `tol`:
# then v_k is kept if ‖F(v_k)‖ ≤ tol, and the solver stops at its next check.
# This costs one evaluation of F each time v_k is about to be replaced. The
# solver does not see these, so they are missing from `sol.stats.nf`.
#
# Reference: Jin, J., Wang, H., & Deng, K. (2026). Anderson Acceleration of
# Derivative-Free Projection Methods for Constrained Monotone Nonlinear
# Equations. Journal of Optimization Theory and Applications 208(1): 37.
# https://doi.org/10.1007/s10957-025-02841-y
#
# Run:
#   cd DFMethods.jl/
#   julia --project=. examples/anderson_update.jl

using DFMethods
using LinearAlgebra
using SciMLBase
using CommonSolve

# ── The custom subtype ─────────────────────────────────────────────────
#
# Defaults for m, c, b and ε are the values used in the paper. `tol` should
# match the solver's `abstol`.
struct AndersonUpdate{U<:AbstractIterateUpdate, TF} <: AbstractIterateUpdate
    inner::U
    m::Int
    c::Float64
    b::Float64
    ε::Float64
    F::TF                # x -> F(x), or nothing for no check of v_k
    tol::Float64
    function AndersonUpdate(inner::U = ProjectedUpdate();
                            m::Int = 3, c::Real = 10.0, b::Real = 0.1,
                            ε::Real = 1e-10, F::TF = nothing,
                            tol::Real = 1e-6) where {U<:AbstractIterateUpdate, TF}
        1 <= m <= 10 || throw(ArgumentError("AndersonUpdate: need 1 ≤ m ≤ 10"))
        c > 0        || throw(ArgumentError("AndersonUpdate: need c > 0"))
        0 < b <= 1   || throw(ArgumentError("AndersonUpdate: need 0 < b ≤ 1"))
        ε > 0        || throw(ArgumentError("AndersonUpdate: need ε > 0"))
        tol >= 0     || throw(ArgumentError("AndersonUpdate: need tol ≥ 0"))
        return new{U,TF}(inner, m, c, b, ε, F, tol)
    end
end

# ── Per-solve state ────────────────────────────────────────────────────
mutable struct AndersonState{T<:AbstractFloat, S}
    inner_state::S
    xk::Vector{T}        # current iterate (ctx does not expose it)
    X::Matrix{T}         # recent x_j, one per column
    R::Matrix{T}         # recent r_j = v_j − x_j
    G::Matrix{T}         # Gram matrix R'R
    xa::Vector{T}
    ra::Vector{T}
    n_accepted::Int      # iterations that used the combination
end

function DFMethods.init_state(rule::AndersonUpdate, prob, x, alg)
    if alg isa DFProjection && !(alg.inertial isa NoInertial)
        @warn "AndersonUpdate: the convergence proof assumes no inertia. " *
              "Use `inertial = NoInertial()`."
    end
    T, n, p = eltype(x), length(x), rule.m + 1
    return AndersonState(DFMethods.init_state(rule.inner, prob, x, alg),
                         copy(x), zeros(T, n, p), zeros(T, n, p),
                         zeros(T, p, p), zeros(T, n), zeros(T, n), 0)
end

# ── Weights: minimize a'Ga subject to Σ a = 1, a ≥ 0 ───────────────────
#
# The minimizer lies in the interior of some face of the simplex, where
# a = H⁻¹1 / (1'H⁻¹1) for the matching submatrix H. There are few points,
# so we try every face. The small multiple of I keeps H positive definite.
function simplex_weights(G::AbstractMatrix{T}) where {T}
    p = size(G, 1)
    H = G + max(T(1e-10), eps(T)) * tr(G) * I
    a, best = zeros(T, p), T(Inf)
    for mask in 1:(2^p - 1)
        S = [j for j in 1:p if isodd(mask >> (j - 1))]
        C = cholesky(Symmetric(H[S, S]); check = false)
        issuccess(C) || continue
        y   = C \ ones(T, length(S))
        val = 1 / sum(y)                 # a'Ha on this face
        if all(>=(0), y) && val < best
            best = val
            fill!(a, 0)
            a[S] .= val .* y
        end
    end
    return a                             # all zero if G is zero or not finite
end

# ── Is the ordinary step v already a solution? ─────────────────────────
is_solution(rule::AndersonUpdate, v) =
    rule.F !== nothing && norm(rule.F(v)) <= rule.tol

# ── Contract method ────────────────────────────────────────────────────
function DFMethods.update_iterate!(x_new::AbstractVector,
                                   rule::AndersonUpdate, ctx)
    st, k = ctx.state, ctx.k
    T     = eltype(x_new)

    # Ordinary step: x_new = v_k.
    DFMethods.update_iterate!(x_new, rule.inner, merge(ctx, (; state = st.inner_state)))

    # Store the pair (x_k, r_k), overwriting the oldest one.
    s = mod(k, rule.m + 1) + 1
    p = min(k, rule.m) + 1               # pairs stored so far
    @views begin
        st.X[:, s] .= st.xk
        st.R[:, s] .= x_new .- st.xk
        for j in 1:p
            st.G[s, j] = st.G[j, s] = dot(st.R[:, s], st.R[:, j])
        end
    end

    if k >= 1
        a = simplex_weights(st.G[1:p, 1:p])
        if sum(a) > 0
            @views mul!(st.xa, st.X[:, 1:p], a)
            @views mul!(st.ra, st.R[:, 1:p], a)
            bound = T(k)^(-(1 + T(rule.ε)))
            dist  = sqrt(sum(abs2(st.xa[i] - x_new[i]) for i in eachindex(x_new)))
            if dist <= T(rule.c) * bound && !is_solution(rule, x_new)
                bk = min(T(rule.b), bound / norm(st.ra))
                @. x_new = st.xa + bk * st.ra
                st.n_accepted += 1
            end
        end
    end

    copyto!(st.xk, x_new)
    return x_new
end

# ── Demo: a constrained problem with some bounds active at the solution ─
#
# F(u) = A(u − u*) + (u − u*)³ on [0, 1]ⁿ, with A tridiagonal and positive
# definite. Half of the components of u* are at the lower bound.
#
# This shows how to use the update, not that it is faster. It can also be
# unreliable: with 4.0 instead of 10.0 on the diagonal (worse conditioning),
# rounding differences between CPUs decide whether it converges within 1000
# iterations. With 2.5 it does not, while the plain update needs 133.
# Compare both on your own problem.
n       = 100
A       = SymTridiagonal(fill(10.0, n), fill(-1.0, n - 1))
u_star  = [isodd(i) ? 0.0 : 0.5 for i in 1:n]
F(u, p) = A * (u .- u_star) .+ (u .- u_star) .^ 3
prob    = NonlinearProblem(F, ones(n); lb = zeros(n), ub = ones(n))

accelerated(; kw...) = DFProjection(; inertial = NoInertial(),
                                      iterate_update = AndersonUpdate(;
                                          F = u -> F(u, nothing), tol = 1e-6, kw...),
                                      abstol = 1e-6, maxiters = 1000)
alg       = accelerated()
alg_plain = DFProjection(; inertial = NoInertial(), iterate_update = ProjectedUpdate(),
                           abstol = 1e-6, maxiters = 1000)

sol       = solve(prob, alg)
sol_plain = solve(prob, alg_plain)
println("Constrained tridiagonal problem (n = 100):")
for (name, s) in ("ProjectedUpdate" => sol_plain, "AndersonUpdate" => sol)
    println("  ", name)
    println("    retcode  = ", s.retcode)
    println("    ‖u − u*‖ = ", round(norm(s.u - u_star); digits = 10))
    println("    iters    = ", s.stats.nsteps)
    println("    F evals  = ", s.stats.nf, " (without the checks of v_k)")
end
