# examples.jl — Runs every file in examples/ and checks its result.
#
# Included from runtests.jl. Each example is loaded into its own module, so
# their global names (F, prob, alg, sol) do not clash. A new file in
# examples/ is picked up automatically; it must define `F`, `prob`, `alg`
# and `sol`. The statements below stay at top level so that each one sees
# the methods and globals defined by the examples loaded before it.

function _load_example(path)
    mod = Module(Symbol("Example_", first(splitext(basename(path)))))
    redirect_stdout(devnull) do
        Base.include(mod, path)
    end
    return mod
end

const _EXAMPLE_DIR   = joinpath(pkgdir(DFMethods), "examples")
const _EXAMPLE_FILES = filter(endswith(".jl"), readdir(_EXAMPLE_DIR))
const _EXAMPLES      = Dict{String, Module}()

@testset "$file runs" for file in _EXAMPLE_FILES
    _EXAMPLES[file] = _load_example(joinpath(_EXAMPLE_DIR, file))
    @test haskey(_EXAMPLES, file)
end

@testset "$file converges" for file in _EXAMPLE_FILES
    ex = _EXAMPLES[file]
    @test ex.sol.retcode == SciMLBase.ReturnCode.Success
    @test norm(ex.F(ex.sol.u, nothing)) <= ex.alg.abstol
    @test ex.sol.stats.nsteps < ex.alg.maxiters
end

# ── Each example's component does what its comments say ───────────────────

@testset "MPRPL: formula and descent" begin
    ex = _EXAMPLES["mprpl_direction.jl"]
    @test ex.alg.direction isa ex.MPRPL
    Fw, Fw_prev, d_prev = [1.0, 2.0], [2.0, 1.0], [-2.0, -1.0]
    d = zeros(2)
    DFMethods.direction!(d, ex.MPRPL(), (; Fw, Fw_prev, d_prev, k = 0))
    @test d == -Fw
    # y = [-1, 1], β = F'y/‖F_prev‖² = 1/5, F'd_prev = -4, ‖F‖² = 5
    DFMethods.direction!(d, ex.MPRPL(), (; Fw, Fw_prev, d_prev, k = 1))
    @test d ≈ -(1 - 0.2 * 4 / 5) .* Fw .+ 0.2 .* d_prev
    @test dot(Fw, d) ≈ -dot(Fw, Fw)
end

@testset "NonmonotoneArmijo: window of past residuals" begin
    ex = _EXAMPLES["nonmonotone_armijo.jl"]
    @test ex.alg.linesearch isa ex.NonmonotoneArmijo
    function search(f, u, d; memory, history)
        ls    = ex.NonmonotoneArmijo(; memory, maxbt = 3)
        prob  = SciMLBase.NonlinearProblem((x, p) -> f(x), u)
        cache = CommonSolve.init(prob, ls, f(u), u)
        append!(cache.history, history)
        return CommonSolve.solve!(cache, u, d), cache
    end

    # Rotation: ‖F(u)‖ = ‖u‖. Along d = (1, 1) from (1, 0) the separation
    # condition holds, while ‖F‖² rises from 1 to 5.
    rot(u) = [u[2], -u[1]]
    # Reference max(9, 1) = 9: the increase is accepted at once.
    sol, cache = search(rot, [1.0, 0.0], [1.0, 1.0]; memory = 2, history = [9.0, 1.0])
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.step_size == 1
    @test cache.history == [1.0, 5.0]           # oldest value dropped
    # Reference 1 (monotone): every increase is rejected.
    sol, cache = search(rot, [1.0, 0.0], [1.0, 1.0]; memory = 1, history = [1.0])
    @test sol.retcode == SciMLBase.ReturnCode.Failure
    @test cache.n_evals == 4                    # maxbt + 1 trial points
    @test cache.history == [1.0]

    # First iteration, F(u) = u from 1 along -3: steps that overshoot the
    # root (α = 1, 0.6, 0.36) break separation and must be rejected.
    sol, cache = search(copy, [1.0], [-3.0]; memory = 5, history = Float64[])
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.step_size ≈ 0.6^3
end

@testset "MannIteration: averages x_k and P_X(z_k)" begin
    ex = _EXAMPLES["mann_iteration.jl"]
    @test ex.alg.iterate_update isa ex.MannIteration
    set  = BoxSet([0.0, 0.0], [1.0, 1.0])
    rule = ex.MannIteration(k -> 1 / (k + 2))
    state = DFMethods.init_state(rule, nothing, [1.0, 0.0], nothing)
    x = zeros(2)
    # k = 0: ½·[1, 0] + ½·P_X([3, 0.5])
    DFMethods.update_iterate!(x, rule, (; z = [3.0, 0.5], set, k = 0, state))
    @test x ≈ [1.0, 0.25]
    # k = 1: ⅓·x₁ + ⅔·P_X([-1, 1]); the anchor is x₁, not x₀
    DFMethods.update_iterate!(x, rule, (; z = [-1.0, 1.0], set, k = 1, state))
    @test x ≈ [1 / 3, 0.75]
end

@testset "AndersonUpdate" begin
    ex = _EXAMPLES["anderson_update.jl"]
    @test ex.alg.iterate_update isa ex.AndersonUpdate
    @test_throws ArgumentError ex.AndersonUpdate(; m = 0)
    @test_throws ArgumentError ex.AndersonUpdate(; b = 0)
    @test_throws ArgumentError ex.AndersonUpdate(; c = -1)

    @testset "weights" begin
        w = ex.simplex_weights
        @test w([1.0 0.0; 0.0 4.0]) ≈ [0.8, 0.2]                  # r = (1,0), (0,2)
        @test w([1.0 2.0; 2.0 4.0]) ≈ [1.0, 0.0]                  # r = 1, 2: a₂ ≥ 0 binds
        @test w([1.0 -1.0; -1.0 1.0]) ≈ [0.5, 0.5] atol = 1e-6    # r = 1, -1
        @test w(zeros(2, 2)) == [0.0, 0.0]
        # Optimality on random data: Ga ≥ a'Ga in every component.
        rng = Random.MersenneTwister(1)
        for _ in 1:20
            R = randn(rng, 6, 4) .+ 1
            G = R' * R
            a = w(G)
            @test all(>=(0), a) && sum(a) ≈ 1
            @test minimum(G * a) >= dot(a, G, a) - 1e-6
        end
    end

    @testset "one step, accepted and rejected" begin
        # v₀ = (1, 0) from x₀ = 0, then v₁ = (1, 2): r₀ = (1, 0), r₁ = (0, 2),
        # a = (0.8, 0.2), x^a = (0.2, 0), r^a = (0.8, 0.4), ‖x^a − v₁‖ ≈ 2.15.
        for (c, x2) in (10.0 => [0.28, 0.04], 1.0 => [1.0, 2.0])
            rule  = ex.AndersonUpdate(DirectUpdate(); c)
            state = DFMethods.init_state(rule, nothing, zeros(2), nothing)
            x     = zeros(2)
            DFMethods.update_iterate!(x, rule, (; z = [1.0, 0.0], set = RealSpace(), k = 0, state))
            @test x == [1.0, 0.0]
            DFMethods.update_iterate!(x, rule, (; z = [1.0, 2.0], set = RealSpace(), k = 1, state))
            @test x ≈ x2 atol = 1e-8
            @test state.n_accepted == (c == 10.0)
        end
    end

    @testset "v_k kept if it is a solution" begin
        # Same steps as above. The combination is accepted unless F(v₁) ≈ 0.
        for (root, tol, x2, accepted, calls) in (
                ([1.0, 2.0],        1e-6, [1.0, 2.0],   0, 1),
                ([1.0, 2.0 + 1e-3], 1e-2, [1.0, 2.0],   0, 1),
                ([1.0, 2.0 + 1e-3], 1e-6, [0.28, 0.04], 1, 1))
            n_calls = Ref(0)
            G(x)    = (n_calls[] += 1; x .- root)
            rule    = ex.AndersonUpdate(DirectUpdate(); F = G, tol)
            state   = DFMethods.init_state(rule, nothing, zeros(2), nothing)
            x       = zeros(2)
            DFMethods.update_iterate!(x, rule, (; z = [1.0, 0.0], set = RealSpace(), k = 0, state))
            @test n_calls[] == 0                     # nothing to replace at k = 0
            DFMethods.update_iterate!(x, rule, (; z = [1.0, 2.0], set = RealSpace(), k = 1, state))
            @test x ≈ x2 atol = 1e-8
            @test state.xk == x
            @test state.n_accepted == accepted
            @test n_calls[] == calls
        end
        # No evaluation if the safeguard already rejects the combination.
        rule  = ex.AndersonUpdate(DirectUpdate(); c = 1.0, F = x -> error("not needed"))
        state = DFMethods.init_state(rule, nothing, zeros(2), nothing)
        x     = zeros(2)
        for (k, z) in enumerate(([1.0, 0.0], [1.0, 2.0]))
            DFMethods.update_iterate!(x, rule, (; z, set = RealSpace(), k = k - 1, state))
        end
        @test x == [1.0, 2.0]
        @test_throws ArgumentError ex.AndersonUpdate(; tol = -1)
    end

    @testset "feasible iterates, solution, inertia warning" begin
        @test_logs CommonSolve.init(ex.prob, ex.alg)
        @test_logs (:warn, r"assumes no inertia") CommonSolve.init(
            ex.prob, DFProjection(; iterate_update = ex.AndersonUpdate()))
        cache = CommonSolve.init(ex.prob, ex.alg; verbose = false)
        viol  = 0.0
        while !cache.inner.done
            CommonSolve.step!(cache)
            x    = cache.inner.x
            viol = max(viol, norm(x - clamp.(x, 0, 1)))
        end
        @test viol <= 1e-10
        @test cache.inner.iterate_update_state.n_accepted > 0
        @test ex.sol.u ≈ ex.u_star atol = 1e-5
    end

    @testset "Float32" begin
        G    = u -> u .+ u .^ 3 .- 0.5f0
        prob = SciMLBase.NonlinearProblem((u, p) -> G(u), ones(Float32, 5))
        sol  = solve(prob, DFProjection(; inertial = NoInertial(), abstol = 1e-4,
                                          iterate_update = ex.AndersonUpdate(; F = G, tol = 1e-4)))
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test eltype(sol.u) === Float32
    end

    # No claim about speed: the acceleration does not help on every problem.
    @test ex.sol_plain.retcode == SciMLBase.ReturnCode.Success
end

@testset "NesterovInertia: schedule" begin
    ex = _EXAMPLES["mainge_inertia.jl"]
    @test ex.alg.inertial isa ex.NesterovInertia
    θ(k) = inertial_coef(ex.NesterovInertia(α = 3.0), k, [0.0], [0.0])
    @test θ(0) == 0
    @test θ(1) == 0
    @test θ(2) ≈ 1 / 5
    @test θ(9) ≈ 8 / 12
end

@testset "L1Ball: projection and feasible iterates" begin
    ex   = _EXAMPLES["l1_ball.jl"]
    @test ex.prob.set isa ex.L1Ball
    ball = ex.L1Ball(3.0)
    @test project([3.0, -2.0, 1.0, 0.5], ball) ≈ [2.0, -1.0, 0.0, 0.0]
    @test project([1.0, -1.0, 0.5], ball) == [1.0, -1.0, 0.5]    # inside
    @test_throws ArgumentError ex.L1Ball(0.0)

    # The demo's ball is never active. Here x* = c lies on the boundary and
    # x₀ lies outside, so the constraint matters.
    c     = [2.0, -1.0, 0.0, 0.0]
    s     = [1.0, 2.0, 3.0, 4.0]
    inner = SciMLBase.NonlinearProblem((u, p) -> s .* (u .- c), [5.0, 5.0, 5.0, 5.0])
    cache = CommonSolve.init(ConstrainedNonlinearProblem(inner, ball),
                             DFProjection(); verbose = false)
    viol  = norm(cache.inner.x, 1) - 3
    while !cache.inner.done
        CommonSolve.step!(cache)
        viol = max(viol, norm(cache.inner.x, 1) - 3)
    end
    @test cache.inner.retcode === :Success
    @test cache.inner.k > 0
    @test viol <= 1e-9          # step! accepts z within 1e-10 of X
    @test cache.inner.x ≈ c atol = 1e-5
end
