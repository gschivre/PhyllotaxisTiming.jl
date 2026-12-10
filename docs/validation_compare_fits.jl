# Manual §6.10: comparing two groups. Is each test calibrated (uniform p-values when two groups share one truth), and
# does it see a real change?
# - `compare_fits`, on the two groups' separate fits (Laplace and sandwich covariances);
# - `compare_profiles`, on the same two fits: its permutation tests (the whole profile, and each lag) and the coverage of
#   the intervals of the difference; for reference, the same statistic against its χ² law, and the Wald test on the
#   profiles read with each group's own fit;
# - the profiles of the fitted delay laws (`delay_law_inference`), robust (sandwich) and model-based covariances.
#
# Stems as in §6.1 (45 organs, internodes ≈ 9 → 3 mm, κ ≈ 6.4, 95 % golden spirals, twist 1.0 ± 0.7 °/mm), in groups of
# 20 stems, the size of a mutant experiment. Each group is simulated, fitted on its own (fit_map, twist integrated) and
# given 200 posterior order samples, as in the worked analysis.
#   null   30 pairs of independent groups, both with the light-tailed law of §6.1
#   power  10 pairs: a light-tailed group against a heavy-tailed one (the mutant-like law of §6.1)
# Every group is simulated once (the data sets are in compare_fits_sims.jls, made by `cf_simulate()`), and every pair is
# disjoint, so the p-values are independent.
#
# Run in the docs environment with threads (results cached in compare_fits.jls; a run can be stopped and resumed):
#   include("docs/validation_compare_fits.jl"); CF = run_compare_fits(); cf_table(CF)

using PhyllotaxisTiming, Random, Statistics, Serialization, LinearAlgebra
using ForwardDiff: ForwardDiff
using Distributions: Chisq, ccdf
import PhyllotaxisTiming: _stem_terms, _derived, _NQ

const CF_SIMS = joinpath(@__DIR__, "compare_fits_sims.jls")
const CF_FILE = joinpath(@__DIR__, "compare_fits.jls")
const CF_NSTEMS, CF_NORGANS = 20, 45
const CF_NNULL, CF_NPOWER = 30, 10
const CF_TPRIOR = TorsionPrior(mt = 0.0, st = 2.0, νt = 4.0, τt = 1.0) # °/mm, as §6.1
const CF_LAWS = Dict(
    :light => GaussianExpTails(0.42; πL = 0.05, mL = 1.5, πE = 0.054, mE = 1.04),
    :heavy => GaussianExpTails(0.39; πL = 0.196, mL = 1.09, πE = 0.269, mE = 1.01),
)

# the groups: (:null, i, :a / :b) light-tailed; (:power, i, :a) light-tailed, (:power, i, :b) heavy-tailed
cf_groups() = vcat(
    [(:null, i, g) for i in 1:CF_NNULL for g in (:a, :b)],
    [(:power, i, g) for i in 1:CF_NPOWER for g in (:a, :b)],
)
cf_law(key) = key[1] === :power && key[3] === :b ? :heavy : :light
cf_seed(key) = 10_000 * (key[1] === :null ? 1 : 2) + 10 * key[2] + (key[3] === :a ? 1 : 2)

function cf_coordinates(rng)
    return map(1:CF_NSTEMS) do _
        ℓ = [exp(log(9.0 - 6.0 * (p - 1) / (CF_NORGANS - 2)) + 0.35 * randn(rng)) for p in 1:(CF_NORGANS - 1)]
        [0.0; cumsum(ℓ)]
    end
end

"simulate every group once (fast) and keep the data sets"
function cf_simulate()
    isfile(CF_SIMS) && return deserialize(CF_SIMS)
    sims = Dict{Any, Any}()
    for key in cf_groups()
        rng = Xoshiro(cf_seed(key))
        x = cf_coordinates(rng)
        sim = simulate_stems(
            CF_LAWS[cf_law(key)]; plants = CF_NSTEMS, organs = CF_NORGANS, x, logμκ = 1.85, σκ = 0.15, α = 0.95,
            torsion_mean = 1.0, torsion_sd = 0.7, rng
        )
        sims[key] = (; law = cf_law(key), sim.angles, x, sim.orders)
    end
    serialize(CF_SIMS, sims)
    return sims
end

# the profile of a fitted delay law with its model-based covariance (−H⁻¹ of the summed stem terms, then the delta
# method), next to the robust one of `delay_law_inference`
function model_profile_cov(smp, dfit)
    init, grid, v = dfit.init, dfit.grid, dfit.v
    H = ForwardDiff.hessian(w -> sum(_stem_terms(smp, with_free_parameters(init, w), grid)), v)
    Hi = pinv(-(H + H') / 2; rtol = 1.0e-8)
    J = ForwardDiff.jacobian(w -> _derived(with_free_parameters(init, w), grid), v)
    qi = (size(J, 1) - _NQ + 1):size(J, 1)
    return (J * Hi * J')[qi, qi]
end

# one group: its own fit (kept in memory for the pair), the posterior orders and the delay law
function cf_group(d, seed)
    fit = fit_map(PhyllotaxisModel(d.angles; torsion = CF_TPRIOR, torsion_x = d.x))
    post = order_posterior(fit; nsamples = 200, rng = Xoshiro(seed + 1))
    smp = order_samples(post, fit.θ.η)
    dfit = fit_delay_law(smp, GaussianExpTails(:both))
    inf = delay_law_inference(smp, dfit)
    return (;
        fit, law = (; inf.profile.q, V_robust = inf.profile.V, V_model = model_profile_cov(smp, dfit)),
        summary = (; fit.u, fit.H, fit.θ, fit.converged, law_converged = dfit.converged),
    )
end

_wald_p(Δ, V) = (C = cholesky(Symmetric(V); check = false); issuccess(C) ? ccdf(Chisq(length(Δ)), Δ' * (C \ Δ)) : NaN)

# the tests of the overtaking profiles of two fits, and the intervals of the difference next to the true difference of
# the laws' own profiles
function cf_profiles(a, b, truth, seed; d = 1:3, pooled = nothing)
    c = compare_profiles(a, b; d, seed, pooled)
    Va, Vb = (overtaking_profile(f; d, seed).V for f in (a, b))
    tests = Dict{Symbol, Any}(
        :profile_perm => c.p, :q1_perm => c.p_d[1], :q2_perm => c.p_d[2], :q3_perm => c.p_d[3],
        :profile_wald => ccdf(Chisq(c.df), c.chi2), # the same statistic against its large-sample χ² law
        :profile_own => _wald_p(c.diff, Va .+ Vb), # each group read with its own fit
    )
    z = 1.959963984540054
    se_test = sqrt.(max.(diag(c.V_test), 0.0))
    profile = (;
        truth, c.diff, c.lower, c.upper, c.diff_test, lower_test = c.diff_test .- z .* se_test,
        upper_test = c.diff_test .+ z .* se_test,
    )
    return (; tests, profile, pooled = (; c.pooled.u, c.pooled.θ, c.pooled.converged))
end

# the tests of the fits' parameters and of the profiles of the delay laws
function cf_fit_tests(A, B; d = 1:3)
    tests = Dict{Symbol, Any}()
    for p in (:η, :κ, :twist, :all)
        tests[p] = PhyllotaxisTiming.compare_fits(A.fit, B.fit; parameters = p) # qualified: safe in a session with other compare_fits
    end
    tests[:η_sandwich] = PhyllotaxisTiming.compare_fits(A.fit, B.fit; covariance = :sandwich)
    Δ = B.law.q[d] .- A.law.q[d]
    tests[:law_robust] = _wald_p(Δ, A.law.V_robust[d, d] .+ B.law.V_robust[d, d])
    tests[:law_model] = _wald_p(Δ, A.law.V_model[d, d] .+ B.law.V_model[d, d])
    return tests
end

cf_truth(da, db) = overtaking(CF_LAWS[db.law]; d = 1:3) .- overtaking(CF_LAWS[da.law]; d = 1:3)

"run one pair and store its tests in `res` (a pair already in `res` is skipped); returns the minutes it took"
function cf_run_pair!(res, sims, kind, i)
    haskey(res, (kind, i)) && return 0.0
    t = @elapsed begin
        da, db = sims[(kind, i, :a)], sims[(kind, i, :b)]
        A = cf_group(da, cf_seed((kind, i, :a)))
        B = cf_group(db, cf_seed((kind, i, :b)))
        P = cf_profiles(A.fit, B.fit, cf_truth(da, db), cf_seed((kind, i, :a)) + 5)
    end
    res[(kind, i)] = (; tests = merge(cf_fit_tests(A, B), P.tests), P.profile, a = A.summary, b = B.summary, P.pooled)
    return t / 60
end

"one line of p-values for a pair"
function cf_summary(r)
    t = r.tests
    p(x) = round(_p(x); digits = 3)
    return "p(η) $(p(t[:η])), p(all) $(p(t[:all])), profile perm $(p(t[:profile_perm])), " *
        "wald $(p(t[:profile_wald])), own $(p(t[:profile_own])), law robust $(p(t[:law_robust])), law model $(p(t[:law_model]))"
end

cf_pairs() = [(kind, i) for kind in (:null, :power) for i in 1:(kind === :null ? CF_NNULL : CF_NPOWER)]

"run every pair, saving the results after each one (a stopped run resumes where it stopped)"
function run_compare_fits()
    sims = cf_simulate()
    res = isfile(CF_FILE) ? deserialize(CF_FILE) : Dict{Any, Any}()
    for (kind, i) in cf_pairs()
        haskey(res, (kind, i)) && continue
        cf_run_pair!(res, sims, kind, i)
        serialize(CF_FILE, res)
        @info "$(kind) pair $(i): $(cf_summary(res[(kind, i)]))"
    end
    return res
end

_p(t) = t isa Real ? t : t.p
"rejection rates at 5 % and 10 %, and the median p, per test, for the null and the power pairs; coverage of the 95 % intervals of the profile difference per lag (own and pooled decoding)"
function cf_table(res)
    names = (:η, :η_sandwich, :κ, :twist, :all, :profile_perm, :q1_perm, :q2_perm, :q3_perm, :profile_wald, :profile_own, :law_robust, :law_model)
    return map((:null, :power)) do kind
        rows = [v for (k, v) in res if k[1] === kind]
        cover(lo, hi) = mean(reduce(hcat, [lo(r.profile) .≤ r.profile.truth .≤ hi(r.profile) for r in rows]); dims = 2) |> vec
        kind => (;
            n = length(rows), (
                t => (
                    let p = [_p(r.tests[t]) for r in rows]
                        (r05 = mean(p .< 0.05), r10 = mean(p .< 0.1), median = median(p))
                    end
                ) for t in names
            )...,
            coverage_own = cover(p -> p.lower, p -> p.upper), coverage_pooled = cover(p -> p.lower_test, p -> p.upper_test),
        )
    end |> Dict
end
