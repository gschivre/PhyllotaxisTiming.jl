# Fitting
#
# The MAP fit of the propensity model and its result: `fit_map` (the fitting schedule, with or without a twist),
# `newton_map` (Newton trust region on a value / gradient / Hessian function from `AngleLikelihood.jl`), the placement
# of the twist quadrature nodes between the fits (`Torsion.jl`), the result `PhyllotaxisFit`, and its accessors,
# diagnostics and display. The objective and its derivatives are in `AngleLikelihood.jl`; the model in
# `PropensityModel.jl`.

#################################################################################################################
# the MAP: Newton and the fitting schedule
#################################################################################################################

"one Newton fit of the schedule of `fit_map`: its stage, number of iterations, and whether it converged"
const FitStage = @NamedTuple{stage::Symbol, iterations::Int, converged::Bool}
_stage(name::Symbol, nf) = FitStage((name, Optim.iterations(nf.result), Optim.converged(nf.result)))

"""
    PhyllotaxisFit

The result of `fit_map`: the MAP of a `PhyllotaxisModel` and what is needed to use and check it.

- `model`: the fitted model; `u`: the MAP in the unconstrained space (`[model parameters; m_ω; log s_ω]` with a twist);
  `θ`: the same as a NamedTuple of natural parameters (`constrained_parameters`).
- `H`: Hessian of the log posterior in u at the MAP (`-inv(H)`: the Laplace covariance of u);
  `logposterior`, `loglik` (the log-likelihood, priors excluded, twist rates integrated out) and `stem_loglik` (its
  terms, one per stem), `gradient` (of the log posterior in u at the MAP).
- `stages`: the Newton fits of the schedule, in order, each (; stage, iterations, converged): `:fit` without twist;
  with a twist `:no_twist`, `:fixed_rates`, then `:integrated` (once, plus once per recentring). `iterations`: their
  total; `converged`: whether every one converged; `result`: the Optim result of the last.
- `twist`: `nothing` without twist; otherwise per stem the most probable rate `ω` (the centre of its heaviest mode),
  the posterior mean and sd of the rate (`ω_mean`, `ω_sd`, aliases included), the posterior mass of the heaviest
  mode (`mode_mass`), and the quadrature `nodes`.

Use it with `decode_orders`, `order_posterior`, `spiral_posterior`, `stem_loglik`, `corrected_angles`, and the
StatsBase accessors `coef`, `coefnames`, `vcov`, `stderror`, `coeftable`, `loglikelihood`, `dof`, `nobs`.
`show` prints the convergence checks and the parameter table.
"""
struct PhyllotaxisFit{M, Θ <: NamedTuple, W, R}
    model::M
    u::Vector{Float64}
    θ::Θ
    H::Matrix{Float64}
    logposterior::Float64
    loglik::Float64
    stem_loglik::Vector{Float64}
    gradient::Vector{Float64}
    converged::Bool
    iterations::Int
    stages::Vector{FitStage}
    twist::W
    result::R
end
function PhyllotaxisFit(m, nf, stem_ll::Vector{Float64}, twist, stages::Vector{FitStage})
    return PhyllotaxisFit(
        m, nf.v, constrained_parameters(m, nf.v), nf.H, nf.l, sum(stem_ll), stem_ll, nf.g, all(st -> st.converged, stages),
        sum(st -> st.iterations, stages), stages, twist, nf.result
    )
end

# Default convergence of the Newton fits (`fit_map(model; g_tol, iterations)`). The fit stops when no component of
# the gradient of the log posterior in u exceeds g_tol. The u left is then off the maximum by about H⁻¹ g, i.e. by
# g_tol × the posterior variance of u, and the log posterior by about ½ gᵀ H⁻¹ g: on usual data the posterior variances
# are small (sds of 0.01–1 in u), so stopping there is inconsequential, and Newton's quadratic convergence usually
# overshoots it anyway (final gradients of 1e-8 and below). The fits take 1–15 Newton steps: `iterations` is a safety
# cap, and a fit that reaches it is reported as not converged.
const MAP_G_TOL = 1.0e-5
const MAP_ITERATIONS = 100
map_options(; g_tol::Real = MAP_G_TOL, iterations::Integer = MAP_ITERATIONS) = Optim.Options(; g_tol, iterations)

"""
    newton_map(vgh, v0; options)

Maximise f by Newton trust region, `vgh(v, order)` returning (f, ∇f or nothing, ∇²f or nothing) up to `order`. A
non-finite evaluation is a rejected step. Returns (; v, l, g, H, result): the maximiser, and f, ∇f and ∇²f there (the
last Hessian evaluation, re-evaluated if it was not at the maximiser). Throws an error if f or its derivatives are
not finite at the point reached (at `v0`, with no finite point to move to).
"""
function newton_map(vgh, v0::AbstractVector; options = map_options())
    P = length(v0)
    last_v, last_l, last_g, last_H = fill(NaN, P), NaN, zeros(P), zeros(P, P)
    fgh! = (F, G, H, v) -> begin
        order = (H !== nothing ? 2 : G !== nothing ? 1 : 0)
        l, g, h = vgh(v, order)
        ok = isfinite(l) && (order < 1 || all(isfinite, g)) && (order < 2 || all(isfinite, h))
        if order ≥ 2
            H .= (ok ? .-(h .+ h') ./ 2 : 0.0)
            if ok
                last_v .= v
                last_l = l
                last_g .= g
                last_H .= (h .+ h') ./ 2
            end
        end
        (G !== nothing) && (G .= (ok ? .-g : 0.0))
        return ok ? -l : Inf
    end
    res = optimize(NLSolversBase.only_fgh!(fgh!), collect(Float64, v0), NewtonTrustRegion(), options)
    v = Optim.minimizer(res)
    if v != last_v
        l, g, h = vgh(v, 2)
        # (a non-finite point is given a zero gradient above, which the optimiser would report as converged)
        (isfinite(l) && all(isfinite, g) && all(isfinite, h)) ||
            error("newton_map: the objective or its derivatives are not finite at the point reached, v = $(v)")
        last_l, last_g, last_H = l, collect(Float64, g), (h .+ h') ./ 2
    end
    return (; v, l = last_l, g = last_g, H = last_H, result = res)
end

function _fixed_fit(m, ωs, u0, options)
    cache = GradientCache()
    return newton_map((u, order) -> angle_vgh(m, u, ωs, order; cache), u0; options)
end

# quadrature nodes of every stem's twist rate at v: the model parameters u, or [u; m_ω; log s_ω] (a fit's `u`), whose
# population law then ranks the modes of each stem (with u alone, the likelihood alone ranks them: the first placement
# of a fit). Returns the nodes and, per stem, the modes not kept.
function _place_nodes(m, v::AbstractVector; kw...)
    G = nmodel(m)
    length(v) ∈ (G, G + 2) || throw(DimensionMismatch("_place_nodes: $(G) model parameters, or $(G + 2) with the twist hyperparameters"))
    law = (length(v) == G + 2 ? _law(v, G) : nothing)
    p = stem_params(m, map(Float64, v[1:G]))
    R = Tuple{Vector{Float64}, Vector{Float64}, Vector{NTuple{3, Float64}}, Vector{NTuple{3, Float64}}}
    res = _per_stem(m, Float64, R) do s, fws
        stem_nodes(ω -> _stem_ll!(m, p, s, ω, fws), torsion_step(m.torsion_x[s]); law, kw...)
    end
    return TorsionNodes([r[1] for r in res], [r[2] for r in res], [r[3] for r in res]), [r[4] for r in res]
end
_law(v, G) = (v[G + 1], exp(v[G + 2]))

# the MAP of a model without twist
function _fit_no_twist(m, u0, options)
    nf = _fixed_fit(m, nothing, u0, options)
    return PhyllotaxisFit(m, nf, _stem_values(m, nf.v, nothing), nothing, [_stage(:fit, nf)])
end

# the MAP with the twist rates integrated out: fit without twist; nodes (modes ranked by the likelihood alone); fit with
# each rate at its best mode; nodes (modes ranked under the law of these rates); integrated fit (Newton on `twist_vgh`);
# `recenter` times: nodes at the new fit (modes ranked under its population law) and refit. The nodes of the fit are
# kept in the fit (`fit.twist.nodes`), with the share of each stem's rate posterior that they leave out at the fitted
# law (`fit.twist.left_out`, from the modes not kept at the last placement).
function _fit_twist(m, u0, options, recenter::Int, nodes_kw)
    G = nmodel(m)
    nf = _fixed_fit(m, nothing, u0[1:G], options)
    stages = [_stage(:no_twist, nf)]
    nodes, _ = _place_nodes(m, nf.v; nodes_kw...) # (no law yet: the likelihood ranks the modes)
    ωs = [first(md)[1] for md in nodes.modes] # best mode of each stem
    nf = _fixed_fit(m, ωs, nf.v, options)
    push!(stages, _stage(:fixed_rates, nf))
    u = nf.v
    v0 = (length(u0) == G + 2 ? vcat(u, u0[(G + 1):end]) : vcat(u, mean(ωs), log(length(ωs) > 1 ? max(std(ωs), 0.1) : 0.1)))
    nodes, others = _place_nodes(m, v0; nodes_kw...)
    nf = nothing
    for r in 0:recenter
        cache = GradientCache() # (one per fit: it belongs to the nodes)
        nf = let nodes = nodes # (not the variable the loop reassigns: no box in the closure)
            newton_map((v, order) -> twist_vgh(m, nodes, v, order; cache), v0; options)
        end
        push!(stages, _stage(:integrated, nf))
        v0 = nf.v
        r < recenter && ((nodes, others) = _place_nodes(m, nf.v; nodes_kw...))
    end
    v = nf.v
    p = stem_params(m, v[1:G])
    terms = _per_stem((s, fws) -> _node_terms(m, p, v, s, nodes, fws), m, Float64, Vector{Float64})
    post = [node_posterior(nodes.ω[s], a, nodes.modes[s]) for (s, a) in enumerate(terms)]
    mω, sω = _law(v, G)
    twist = (;
        ω = getindex.(post, 3), ω_mean = getindex.(post, 1), ω_sd = getindex.(post, 2), mode_mass = getindex.(post, 4),
        nodes, left_out = [left_out_mass(nodes.modes[s], others[s], mω, sω) for s in eachindex(others)],
    )
    return PhyllotaxisFit(m, nf, map(logsumexp, terms), twist, stages)
end

#################################################################################################################
# fit_map
#################################################################################################################

"""
    fit_map(model; u0, g_tol = 1e-5, iterations = 100, recenter = 1, nodes_kw = (;), options)

MAP of the propensity model by Newton trust region in the unconstrained space, with the analytic gradient and the
Hessian from one dual pass over it. Dispatches on the model: with or without outlier angles, with or without a twist
(`PhyllotaxisModel(...; torsion)`). Returns a `PhyllotaxisFit`.

Without twist: one Newton fit from `u0` (the prior mean by default). With a twist, each stem's rate is integrated out
by adaptive quadrature (nodes on the modes of the stem's own likelihood): 1. fit without twist; 2. nodes at that fit,
rates set to each stem's best mode; 3. fit with these rates fixed; 4. nodes at that fit; 5. Newton on the integrated
objective in `[u; m_ω; log s_ω]`; then `recenter` times: nodes at the new fit and refit. From step 4, the modes of each
stem are ranked by their posterior mass under the current population law (that of the best modes at step 4, then the
fitted one), and the heaviest kept until the others hold less than 1 % of it (`stem_nodes`). `nodes_kw` are passed to
the node placement (e.g. `(; nnodes = 9)`, nodes per mode; `tol`; `scan`). `u0` has the model parameters only, or the
twist hyperparameters too (a previous fit's `u`), which then start step 5; by default step 5 starts from the spread of
the best modes. The nodes are kept in the fit (`fit.twist.nodes`): the functions that integrate the rates at other
parameters take the fit (e.g. `TransformedLogDensityProblem(fit)`, `stem_loglik(fit, u, s)`). `fit.twist.left_out`
estimates, per stem, the share of its rate posterior at the fitted law that the nodes leave out (see `fit_diagnostics`).

Convergence: each Newton fit stops when no component of the gradient of the log posterior (in the unconstrained
space) exceeds `g_tol`, or after `iterations` steps (the fit is then reported as not converged). The default `g_tol`
leaves the parameters off the maximum by about `g_tol` × their posterior variance, far below their uncertainty on
usual data; lower it for data that determine the parameters very precisely. `options` (an `Optim.Options`) replaces
both, for full control of the optimiser.
"""
function fit_map(
        model::PhyllotaxisModel; u0 = nothing, g_tol::Real = MAP_G_TOL, iterations::Integer = MAP_ITERATIONS,
        options = map_options(; g_tol, iterations), recenter::Int = 1, nodes_kw = (;)
    )
    G, D = nmodel(model), LogDensityProblems.dimension(model)
    u = collect(Float64, (u0 === nothing ? prior_mean_parameters(model)[1:G] : u0))
    length(u) ∈ (G, D) || throw(DimensionMismatch("u0: $(G) model parameters, or $(D) with the twist hyperparameters"))
    return _fit(model, u, options, recenter, nodes_kw)
end
fit_map(prob::TransformedLogDensityProblem; kw...) = fit_map(prob.model; kw...)
TransformedLogDensityProblem(fit::PhyllotaxisFit) = TransformedLogDensityProblem(fit.model, _nodes(fit))

_fit(m::PhyllotaxisModel{T, N, O, Nothing}, u0, options, recenter, nodes_kw) where {T, N, O} = _fit_no_twist(m, u0, options)
_fit(m::PhyllotaxisModel{T, N, O, TorsionPrior}, u0, options, recenter, nodes_kw) where {T, N, O} =
    _fit_twist(m, u0, options, recenter, nodes_kw)

#################################################################################################################
# the fit: accessors, diagnostics, show
#################################################################################################################

const _AnyFit = PhyllotaxisFit{<:PhyllotaxisModel}

function _parnames(m::PhyllotaxisModel)
    return vcat(
        ["η_$d" for d in 1:(m.k)], ["log μκ", "σκ"], (_nalpha(m) == 1 ? ["α"] : ["α_$i" for i in 1:_nalpha(m)]), (_has_outlier(m) ? ["π_o"] : String[]),
        (_has_twist(m) ? ["m_ω", "s_ω"] : String[])
    )
end

"the MAP as the flat constrained vector θ (the order of `coefnames`)"
coef(fit::_AnyFit) = _constrained(fit.model, fit.u)
coefnames(fit::_AnyFit) = _parnames(fit.model)
loglikelihood(fit::_AnyFit) = fit.loglik
dof(fit::_AnyFit) = length(fit.u)
"the number of organs"
nobs(fit::_AnyFit) = sum(length, fit.model.data)

_negH_posdef(fit) = isposdef(Symmetric(-fit.H))
"Laplace covariance of the unconstrained parameters, −H⁻¹ (NaN if −H is not positive definite)"
_vcov_u(fit) = (_negH_posdef(fit) ? Matrix(inv(Symmetric(-fit.H))) : fill(NaN, size(fit.H)))

"""
    vcov(fit)

Laplace covariance of the constrained parameters θ (`coef`): `J (−H)⁻¹ Jᵀ`, J the Jacobian of θ in u at the MAP (delta
method). NaN if the Hessian is not negative definite (the fit is not at a maximum).
"""
function vcov(fit::_AnyFit)
    J = ForwardDiff.jacobian(u -> _constrained(fit.model, u), fit.u)
    return J * _vcov_u(fit) * J'
end
stderror(fit::_AnyFit) = sqrt.(max.(diag(vcov(fit)), 0.0))

# Laplace intervals: quantiles of θ(u) for u ~ N(û, −H⁻¹) (exact under the bijection, unlike θ̂ ± z sd)
function _laplace_intervals(fit, level; ndraws = 4000)
    V = _vcov_u(fit)
    all(isfinite, V) || return fill(NaN, length(fit.u), 2)
    L = cholesky(Symmetric(V)).L
    rng = Xoshiro(0)
    draws = reduce(hcat, [_constrained(fit.model, fit.u .+ L * randn(rng, length(fit.u))) for _ in 1:ndraws])
    a = (1 - level) / 2
    return reduce(vcat, [quantile(r, [a, 1 - a])' for r in eachrow(draws)])
end

"""
    coeftable(fit; level = 0.95)

The parameters at the MAP: estimate, Laplace standard deviation (`stderror`), Laplace interval at `level` (the normal
approximation in the unconstrained space, mapped back), and the ratio of the posterior sd to the prior sd: near 1, the
data say little about the parameter beyond its prior.
"""
function coeftable(fit::_AnyFit; level::Real = 0.95)
    ci = _laplace_intervals(fit, level)
    sd = stderror(fit)
    p = round(Int, 100 * level)
    return CoefTable(
        [coef(fit), sd, ci[:, 1], ci[:, 2], sd ./ _prior_sds(fit.model)],
        ["MAP", "Std. dev.", "Lower $(p)%", "Upper $(p)%", "sd / prior sd"], coefnames(fit)
    )
end

#################################################################################################################
# comparing two independent fits
#################################################################################################################

# the parameters compared, one per unconstrained coordinate: the gaps Δ_d = η_{d−1} − η_d (η_0 = 0) for η, then as
# `coefnames`; their natural values at u
function _gapnames(m::PhyllotaxisModel)
    names = _parnames(m)
    return vcat(["Δ_$d" for d in 1:(m.k)], names[(m.k + 1):end])
end
_gapvalues(m::PhyllotaxisModel, u::AbstractVector) = (θ = _constrained(m, u); vcat(softplus.(u[1:(m.k)]), θ[(m.k + 1):end]))

function _check_same_model(ma, mb)
    (_gapnames(ma) == _gapnames(mb) && ma.grid.angles == mb.grid.angles) ||
        throw(ArgumentError("the fits are of different models (band, angles, outliers or twist): $(_gapnames(ma)) vs $(_gapnames(mb))"))
    return nothing
end

const _COMPARE_BLOCKS = (:η, :κ, :angles, :outlier, :twist, :all)
function _compare_indices(m::PhyllotaxisModel, parameters)
    names = _gapnames(m)
    k, M = m.k, _nalpha(m)
    blk(r) = collect(r)
    block(b::Symbol) =
        b === :η ? blk(1:k) :
        b === :κ ? blk((k + 1):(k + 2)) :
        b === :angles ? blk((k + 3):(k + 2 + M)) :
        b === :outlier ? (_has_outlier(m) ? [k + 3 + M] : throw(ArgumentError("the model has no outlier rate"))) :
        b === :twist ? (_has_twist(m) ? blk((nmodel(m) + 1):(nmodel(m) + 2)) : throw(ArgumentError("the model has no twist"))) :
        b === :all ? blk(eachindex(names)) :
        throw(ArgumentError("parameters: one of $(join(_COMPARE_BLOCKS, ", ")), or parameter names"))
    function one(p)
        p isa Symbol && return block(p)
        i = findfirst(==(string(p)), names)
        i === nothing || return [i]
        startswith(string(p), "η_") &&
            throw(ArgumentError("$(p): the η are compared through their gaps Δ_d = η_{d−1} − η_d (the unconstrained coordinates): give \"Δ_d\" or :η"))
        throw(ArgumentError("$(p) is not a parameter of the fits (they have $(join(names, ", ")))"))
    end
    ix = parameters isa Union{Symbol, AbstractString} ? one(parameters) : reduce(vcat, [one(p) for p in parameters])
    isempty(ix) && throw(ArgumentError("no parameter to compare"))
    return unique(ix)
end

# the score of each stem at the fit: the gradient in u of its log-likelihood (the twist rate integrated over the fit's
# nodes, nodes below e^-30 of the best left out as in the fit), S × length(u); with clusters (one label per stem), the
# scores summed within each cluster
function _stem_scores(fit::_AnyFit, clusters = nothing)
    m, v = fit.model, fit.u
    G = nmodel(m)
    u = v[1:G]
    p = stem_params(m, u)
    Jt = params_jacobian(m, u)'
    nodes = _nodes(fit)
    rows = _per_stem(m, Float64, Vector{Float64}) do s, fws
        if nodes === nothing
            gθ = zeros(G)
            _stem_ll!(m, p, s, 0.0, fws, gθ)
            return Jt * gθ
        end
        J = length(nodes.ω[s])
        gs = [zeros(G) for _ in 1:J]
        ℓ = _node_pass!(zeros(J), nothing, m, p, s, nodes, fws, gs)
        a = node_logterms(nodes.ω[s], nodes.logw[s], ℓ, v[G + 1], exp(v[G + 2]))
        keep = a .≥ maximum(a) - 30
        _, gθ, gt = _combine_nodes(m, v, s, nodes, keep, ℓ[keep], gs[keep])
        return vcat(Jt * gθ, gt)
    end
    Sc = permutedims(reduce(hcat, rows))
    clusters === nothing && return Sc
    length(clusters) == size(Sc, 1) || throw(ArgumentError("clusters: one label per stem ($(size(Sc, 1)))"))
    labels = unique(clusters)
    return permutedims(reduce(hcat, [vec(sum(Sc[clusters .== c, :]; dims = 1)) for c in labels]))
end

# covariance of the MAP in u: the Laplace one, H⁻¹, or the sandwich H⁻¹ M H⁻¹ with M the empirical covariance of the
# stem (or cluster) scores, × S/(S − 1); and the number of independent units S
function _fit_cov(fit::_AnyFit, covariance::Symbol, clusters)
    V = _vcov_u(fit)
    all(isfinite, V) || throw(ArgumentError("a fit's Hessian is not negative definite (not at a maximum): no Laplace covariance"))
    covariance === :laplace && return V, length(fit.model.data)
    covariance === :sandwich || throw(ArgumentError("covariance: :laplace or :sandwich"))
    Sc = _stem_scores(fit, clusters)
    S = size(Sc, 1)
    S > 1 || throw(ArgumentError("the sandwich needs at least two stems (or clusters)"))
    Sc = Sc .- mean(Sc; dims = 1)
    return Symmetric(V * (S / (S - 1) * (Sc' * Sc)) * V) |> Matrix, S
end

"""
    FitComparison

The result of `compare_fits`: the Wald test of the chosen parameters between two independent fits (`chi2`, `df`, `p`),
and per parameter (`names`) the MAP of each fit (`estimate_a`, `estimate_b`, natural scale), their difference b − a
with its Laplace interval (`difference`, `lower`, `upper`, at `level`), the z score of the difference on the
unconstrained scale (`z`, `p_z`), and the larger ratio of posterior to prior sd of the two fits (`prior_ratio`). `Δu`
and `V`: the difference of the unconstrained parameters and its covariance; `covariance`: `:laplace` or `:sandwich`;
`units`: the independent units of each fit (stems, or clusters). `coeftable` gives the per-parameter table.
"""
struct FitComparison
    names::Vector{String}
    estimate_a::Vector{Float64}
    estimate_b::Vector{Float64}
    difference::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    z::Vector{Float64}
    p_z::Vector{Float64}
    prior_ratio::Vector{Float64}
    Δu::Vector{Float64}
    V::Matrix{Float64}
    chi2::Float64
    df::Int
    p::Float64
    level::Float64
    covariance::Symbol
    units::Tuple{Int, Int}
end

"""
    compare_fits(a, b; parameters = :η, covariance = :laplace, clusters = nothing, level = 0.95, ndraws = 4000)

Compare two `PhyllotaxisFit`s of independent groups of stems `a` and `b` (e.g. a control and a treatment), each fitted on
its own, from their Laplace posteriors. The difference of the unconstrained parameters û_b − û_a is approximately normal
with covariance V_a + V_b (each `−H⁻¹`, the Laplace covariance, Gaussian in the unconstrained space), so
`χ² = Δᵀ (V_a + V_b)⁻¹ Δ` on `df` = the number of parameters compared tests that the two groups share them. This is
the posterior-based Wald statistic of Liu, Li, Yu & Zeng (2022, J. Econometrics 230: 83–113) for two independent
groups, with the posterior covariance taken from the Laplace approximation instead of posterior draws (their statistic
T is this χ² plus `df`); `covariance = :sandwich` is their version for a misspecified model. Each group needs only
its own fit, no fit of the two groups together.

`parameters`: a block, `:η` (the k gaps Δ_d = η_{d−1} − η_d of the log-propensities, the default), `:κ` (`log μκ`,
`σκ`), `:angles` (`α`), `:outlier` (`π_o`), `:twist` (`m_ω`, `s_ω`) or `:all`; or names, e.g. `["Δ_1", "α"]`, or a
vector mixing both. The η enter through their gaps, the unconstrained coordinates (`η_d` alone is refused).

Both fits must be of the same model (band k, canonical angles, outliers, twist); they should use the same priors.
The test is conservative where the prior sets a parameter (`prior_ratio` near 1: the posterior is wider than the
spread of the MAP across data sets), and calibrated where the data inform it; see the manual (Validation).

`covariance = :sandwich` replaces each fit's Laplace covariance by the robust (sandwich) one, `H⁻¹ M H⁻¹`, with M
the empirical covariance of the per-stem scores: it does not trust the model's account of how much stems differ, but
it needs many more independent units than parameters compared and fitted (about ten per parameter): with fewer, it is
liberal ([§6.10](validation.md#6.10-Comparing-two-groups) of the manual). `clusters = (labels_a, labels_b)`, one
label per stem of each fit (e.g. the plant), sums the scores within each label first, for stems that are not
independent (several stretches of one plant).

Returns a `FitComparison`; `coeftable(c)` gives the per-parameter table, `c.p` the joint p-value.
"""
function compare_fits(
        a::_AnyFit, b::_AnyFit; parameters = :η, covariance::Symbol = :laplace, clusters = nothing, level::Real = 0.95,
        ndraws::Integer = 4000
    )
    ma, mb = a.model, b.model
    _check_same_model(ma, mb)
    ix = _compare_indices(ma, parameters)
    ca, cb = clusters === nothing ? (nothing, nothing) : clusters
    Va, Sa = _fit_cov(a, covariance, ca)
    Vb, Sb = _fit_cov(b, covariance, cb)
    Δu = b.u[ix] .- a.u[ix]
    V = Va[ix, ix] .+ Vb[ix, ix]
    C = cholesky(Symmetric(V); check = false)
    issuccess(C) || throw(ArgumentError("the covariance of the difference is not positive definite (too few stems or clusters for the sandwich?)"))
    chi2 = Δu' * (C \ Δu)
    df = length(ix)
    z = Δu ./ sqrt.(diag(V))
    # natural-scale differences: quantiles of θ_b(u_b) − θ_a(u_a), each u drawn from N(û, V) in the compared block (the
    # maps from u to the compared values act coordinate by coordinate, so the other coordinates stay at the MAP)
    rng = Xoshiro(0)
    blockchol(W) = (F = cholesky(Symmetric(W[ix, ix]); check = false); issuccess(F) ? F.L : Diagonal(sqrt.(max.(diag(W)[ix], 0.0))))
    La, Lb = blockchol(Va), blockchol(Vb)
    draw(fit, L) = (u = copy(fit.u); u[ix] .+= L * randn(rng, df); _gapvalues(fit.model, u)[ix])
    draws = reduce(hcat, [draw(b, Lb) .- draw(a, La) for _ in 1:ndraws])
    q = (1 - level) / 2
    ea, eb = _gapvalues(ma, a.u)[ix], _gapvalues(mb, b.u)[ix]
    ratio = max.(_gap_prior_ratio(a), _gap_prior_ratio(b))[ix]
    return FitComparison(
        _gapnames(ma)[ix], ea, eb, eb .- ea, [quantile(r, q) for r in eachrow(draws)], [quantile(r, 1 - q) for r in eachrow(draws)],
        z, 2 .* ccdf.(Normal(), abs.(z)), ratio, Δu, V, chi2, df, ccdf(Chisq(df), chi2), Float64(level), covariance, (Sa, Sb)
    )
end

# posterior sd / prior sd of each compared parameter (the gaps' prior sds are those of the log-normal gaps)
function _gap_prior_ratio(fit)
    m = fit.model
    J = ForwardDiff.jacobian(u -> _gapvalues(m, u), fit.u)
    sd = sqrt.(max.(diag(J * _vcov_u(fit) * J'), 0.0))
    psd = vcat([sqrt((exp(s^2) - 1) * exp(2μ + s^2)) for (μ, s) in zip(m.prior.μΔ, m.prior.σΔ)], _prior_sds(m)[(m.k + 1):end])
    return sd ./ psd
end

function coeftable(c::FitComparison)
    p = round(Int, 100 * c.level)
    return CoefTable(
        [c.estimate_a, c.estimate_b, c.difference, c.lower, c.upper, c.z, c.p_z, c.prior_ratio],
        ["fit a", "fit b", "b − a", "Lower $(p)%", "Upper $(p)%", "z", "Pr(>|z|)", "sd / prior sd"], c.names, 7, 6
    )
end

function Base.show(io::IO, c::FitComparison)
    return @printf(io, "FitComparison of %s: χ² = %.2f on %d df, p = %.3g", join(c.names, ", "), c.chi2, c.df, c.p)
end
function Base.show(io::IO, ::MIME"text/plain", c::FitComparison)
    @printf(
        io, "Comparison of two fits (%s, unconstrained scale): χ² = %.2f on %d df, p = %.3g\n",
        c.covariance === :laplace ? "Laplace" : "sandwich, $(c.units[1]) and $(c.units[2]) units", c.chi2, c.df, c.p
    )
    show(io, MIME"text/plain"(), coeftable(c))
    pd = c.names[c.prior_ratio .> 0.9]
    isempty(pd) || print(io, "\n  set mostly by the prior in a fit (sd / prior sd > 0.9; the test is conservative there): ", join(pd, ", "))
    return nothing
end

"""
    fit_diagnostics(fit; prior_ratio = 0.9, mode_mass = 0.9)

Checks of a `fit_map` result, as a NamedTuple:

- `converged` (every Newton fit of the schedule), `iterations` (their total), `stages` (per fit: `fit.stages`),
  `gradnorm` (largest |∂ log posterior / ∂u| at the MAP);
- `hessian_posdef` (−H positive definite: the MAP is a strict maximum), `hessian_cond` (its condition number: large
  values flag a direction the data barely determine);
- `logposterior`, `loglik`, `log_evidence` (Laplace approximation of the log marginal likelihood,
  `logposterior + D/2 log 2π − ½ log det(−H)`, to compare models fitted to the same stems, e.g. with and without
  outliers or another band k);
- `prior_dominated`: the parameters whose posterior sd exceeds `prior_ratio` × their prior sd (what the data do not
  inform, so what the prior sets);
- `low_stems`: stems whose log-likelihood per organ lies more than 3 robust sd (MAD) below the median (stems the model
  describes poorly: a measurement problem, another phyllotaxis);
- with a twist, `twist_multimodal`: the stems whose heaviest twist mode has a posterior mass below `mode_mass` (aliases
  of the twist, integrated over by the fit but worth a look), `twist_at_edge`: stems with a mode at the edge of the
  rate scan (widen `nodes_kw = (; scan)`), and `twist_left_out`: stems whose nodes leave out more than `left_out` of
  their rate posterior at the fitted law (the population law moved after the last placement of the nodes: refit with
  a larger `recenter`).
"""
function fit_diagnostics(fit::_AnyFit; prior_ratio::Real = 0.9, mode_mass::Real = 0.9, left_out::Real = 0.05)
    m = fit.model
    pd = _negH_posdef(fit)
    ev = eigvals(Symmetric(-fit.H))
    D = length(fit.u)
    log_evidence = pd ? fit.logposterior + D / 2 * log(2π) - sum(log, ev) / 2 : NaN
    ratio = stderror(fit) ./ _prior_sds(m)
    ll = _stem_loglik_per_organ(fit)
    med = median(ll)
    mad = 1.4826 * median(abs.(ll .- med))
    out = (;
        fit.converged, fit.iterations, fit.stages, gradnorm = maximum(abs, fit.gradient), hessian_posdef = pd,
        hessian_cond = (pd ? maximum(ev) / minimum(ev) : Inf), fit.logposterior, fit.loglik, log_evidence,
        prior_dominated = coefnames(fit)[ratio .> prior_ratio], low_stems = findall(ll .< med - 3 * mad),
    )
    fit.twist === nothing && return out
    edge = 25.0 - 1.0 # the default scan reaches ±25 degrees per mean step
    at_edge = findall(s -> any(md -> abs(md[1]) * _step(m, s) > edge, fit.twist.nodes.modes[s]), eachindex(m.data))
    lo = get(fit.twist, :left_out, nothing) # (fits made before it was recorded have none)
    twist_left_out = (lo === nothing ? Int[] : findall(lo .> left_out))
    return (; out..., twist_multimodal = findall(fit.twist.mode_mass .< mode_mass), twist_at_edge = at_edge, twist_left_out)
end
_step(m, s) = (x = m.torsion_x[s]; x[end] / (length(x) - 1))

# the Newton iterations of each stage: "7 Newton iterations", or "Newton iterations 7 (no twist) + 7 (fixed rates) +
# 6 + 1 (twist integrated)", a stage that did not converge marked "NOT CONVERGED"
const _STAGE_LABELS = Dict(:no_twist => "no twist", :fixed_rates => "fixed rates", :integrated => "twist integrated")
_plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
_stage_count(st) = string(st.iterations, st.converged ? "" : " NOT CONVERGED")
function _stages_text(stages)
    length(stages) == 1 && return _plural(only(stages).iterations, "Newton iteration")
    parts = String[]
    i = 1
    while i ≤ length(stages)
        j = i
        while j < length(stages) && stages[j + 1].stage == stages[i].stage
            j += 1
        end
        push!(parts, join(_stage_count.(stages[i:j]), " + ") * " (" * get(_STAGE_LABELS, stages[i].stage, string(stages[i].stage)) * ")")
        i = j + 1
    end
    return "Newton iterations " * join(parts, " + ")
end
_stem_loglik_per_organ(fit) = stem_loglik(fit) ./ length.(fit.model.data)

function Base.show(io::IO, fit::_AnyFit)
    m = fit.model
    print(io, "PhyllotaxisFit (MAP): ")
    return show(io, m)
end
function Base.show(io::IO, ::MIME"text/plain", fit::_AnyFit)
    m = fit.model
    d = fit_diagnostics(fit)
    println(io, "PhyllotaxisFit (MAP) of the ", m)
    @printf(io, "  %s, %s, max |gradient| %.1e\n", d.converged ? "converged" : "NOT CONVERGED", _stages_text(fit.stages), d.gradnorm)
    if d.hessian_posdef
        @printf(io, "  -Hessian positive definite, condition number %.1e\n", d.hessian_cond)
    else
        println(io, "  -Hessian NOT positive definite: not a strict maximum, no Laplace uncertainty")
    end
    @printf(io, "  log posterior %.2f, log-likelihood %.2f, Laplace log evidence %.2f (%d parameters)\n", d.logposterior, d.loglik, d.log_evidence, dof(fit))
    show(io, MIME"text/plain"(), coeftable(fit))
    println(io)
    isempty(d.prior_dominated) || println(io, "  set mostly by the prior (sd / prior sd > 0.9): ", join(d.prior_dominated, ", "))
    isempty(d.low_stems) || println(io, "  stems with a low log-likelihood per organ: ", d.low_stems)
    if fit.twist !== nothing
        isempty(d.twist_multimodal) || println(io, "  stems with a multimodal twist (heaviest mode < 90 %): ", d.twist_multimodal)
        isempty(d.twist_at_edge) || println(io, "  stems with a twist mode at the edge of the scan: ", d.twist_at_edge)
        isempty(d.twist_left_out) || println(io, "  stems whose twist nodes leave out > 5 % of the posterior (refit with a larger recenter): ", d.twist_left_out)
    end
    return nothing
end
