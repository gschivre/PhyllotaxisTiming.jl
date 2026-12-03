# Simulation
#
# Simulated stems: from parameters (`simulate_stems(η; ...)`), from a law of commitment delays
# (`simulate_stems(f::DelayLaw; ...)`), from a
# fitted model (`simulate_stems(fit)`: stems like the data, for posterior predictive checks), and the divergence angles
# of a stem (`divergence_angles`).

"""
    simulate_stems(...)

Simulated stems (angles, true orders, twist rates). Methods: `simulate_stems(η; ...)` (orders from the banded permanent
with log-propensities η), `simulate_stems(f::DelayLaw; ...)` (orders from independent commitment delays f), both with
the same angle and twist options, `simulate_stems(fit)` (stems like the data, from a fitted model) and
`simulate_stems(prior)` (stems drawn from the priors, a prior predictive check).
"""
function simulate_stems end

# the canonical angle of a stem, from the stick-breaking probabilities α (a tuple, one fewer than the angles)
function _draw_angle(rng::AbstractRNG, α::Tuple, angles)
    for j in eachindex(α)
        rand(rng) < α[j] && return Float64(angles[j])
    end
    return Float64(angles[end])
end

# the stick-breaking probabilities α of the simulators as a tuple, one fewer than the angles: a number, a tuple or a
# vector; `nothing` (the default) for no α with one angle, golden with probability 0.95 with two
function _simulation_alpha(α, angles)
    M = length(angles) - 1
    M ≥ 0 || throw(ArgumentError("angles: at least one canonical angle"))
    a = if α === nothing
        M ≤ 1 || throw(ArgumentError("angles: $(M + 1) canonical angles need their $(M) stick-breaking probabilities α"))
        M == 1 ? (0.95,) : ()
    else
        _ftuple(α)
    end
    length(a) == M ||
        throw(ArgumentError("α: $(M) stick-breaking probabilities for $(M + 1) canonical angles (got $(length(a)))"))
    all(x -> 0 ≤ x ≤ 1, a) || throw(ArgumentError("α: probabilities in [0, 1]"))
    return a
end

# the angles of one stem of order σ (twist coordinate x): κ ~ LogNormal(logμκ, σκ), the canonical angle from α and
# `angles`, uniform ϕ and orientation, twist ω ~ N(torsion_mean, torsion_sd²) degrees per unit of x, and each angle
# replaced with probability `outlier` by a uniform one (shared by the `simulate_stems` methods)
function _simulate_angles(
        rng::AbstractRNG, σ::AbstractVector{Int}, x::AbstractVector; logμκ, σκ, α, angles, outlier, torsion_mean,
        torsion_sd
    )
    n = length(σ)
    κ = exp(logμκ + σκ * randn(rng))
    ψ = _draw_angle(rng, α, angles)
    ϕ = 2π * rand(rng)
    o = (rand(rng) < 0.5 ? 1 : -1)
    ω = torsion_mean + torsion_sd * randn(rng)
    bad = [rand(rng) < outlier for _ in 1:n]
    # (the von Mises draw lies within π of its centre: wrapped to [0, 2π), like measured azimuths)
    y = [bad[p] ? 2π * rand(rng) : mod2pi(rand(rng, VonMises(mod2pi(ϕ + o * (σ[p] - 1) * ψ + deg2rad(ω) * x[p]), κ))) for p in 1:n]
    return (; y, ω, κ, outliers = findall(bad), ψ, o, ϕ)
end

"""
    simulate_stems(η; plants = 100, organs = 50, x = nothing, logμκ = 1.5, σκ = 0.0, α = nothing,
        angles = (Golden_angle, Lucas_angle), outlier = 0.0, torsion_mean = 0.0, torsion_sd = 0.0, rng)

Simulate from the propensity model: the order of each stem is an exact draw from the banded permanent with
log-propensities η (`η_1..η_k`, symmetric, or the full 2k + 1 vector, recognised by its middle entry `η_0 = 0`),
`κ_s ~ LogNormal(logμκ, σκ)` per stem, the canonical angle ψ of each stem one of `angles`, drawn with the stick-breaking
probabilities α as in `PhyllotaxisPrior` (α a number, a tuple or a vector, one fewer than the angles; by default, golden
with probability 0.95 else Lucas, and no α with a single angle), and the angles are `y_p ~ vM(ϕ + o (σ[p] − 1) ψ + ω_s x_p, κ_s)`, replaced with probability
`outlier` by a uniform angle.
`organs`: one count, or one per stem; `x`: the twist coordinate of each stem (default: the positions 0, 1, …, or
`torsion_coordinate(internodes)` for the stem length in mm); twist `ω_s ~ Normal(torsion_mean, torsion_sd)` degrees per
unit of x. The precision of the angles: a von Mises of concentration κ has a circular sd of about `1 / √κ` radians
(κ = 6: 23°). Returns (; angles, orders, torsion, κ, outliers, ψ, o, ϕ) (angles in [0, 2π), radians; outliers: the positions whose angle is
uniform; ψ, o, ϕ: the spiral of each stem, its canonical angle, orientation and offset, so that site j sits at
`ϕ + o (j − 1) ψ` before the twist).
"""
function simulate_stems(
        η::AbstractVector{<:Real}; plants::Int = 100, organs = 50, x = nothing, logμκ::Real = 1.5, σκ::Real = 0.0,
        α = nothing, angles = (Golden_angle, Lucas_angle), outlier::Real = 0.0, torsion_mean::Real = 0.0, torsion_sd::Real = 0.0,
        rng::AbstractRNG = Random.default_rng()
    )
    α = _simulation_alpha(α, angles)
    # a cost η_d (d ≠ 0) is negative, never 0: an η_1..η_k of odd length is not taken for the full vector
    ηf = (isodd(length(η)) && iszero(η[(end + 1) ÷ 2]) ? collect(Float64, η) : vcat(reverse(η), 0.0, η))
    k = length(ηf) ÷ 2
    ns = organs isa Integer ? fill(organs, plants) : collect(organs)
    xs = (x === nothing ? [torsion_coordinate(n) for n in ns] : x)
    (length(ns) == plants && length(xs) == plants && all(length.(xs) .== ns)) ||
        throw(ArgumentError("organs and x: one entry per stem, x with one coordinate per organ"))
    ws = PermanentWorkspace(Float64, k, maximum(ns); logspace = true)
    toeplitz_weights!(ws, ηf, maximum(ns))
    out = map(1:plants) do s
        σ = sample_permutation!(rng, ws, ns[s])
        (; σ, _simulate_angles(rng, σ, xs[s]; logμκ, σκ, α, angles, outlier, torsion_mean, torsion_sd)...)
    end
    return (;
        angles = [z.y for z in out], orders = [z.σ for z in out], torsion = [z.ω for z in out], κ = [z.κ for z in out],
        outliers = [z.outliers for z in out], ψ = [z.ψ for z in out], o = [z.o for z in out], ϕ = [z.ϕ for z in out],
    )
end

"""
    simulate_stems(f::DelayLaw; plants = 100, organs = 50, x = nothing, logμκ = 1.5, σκ = 0, α = nothing,
        angles = (Golden_angle, Lucas_angle), outlier = 0, torsion_mean = 0, torsion_sd = 0, rng)

Stems whose orders come from independent commitment delays: the order of each stem is σ = sortperm(i + eᵢ) with eᵢ ~ f, and
the angles `y_p ~ vM(ϕ + o (σ[p] − 1) ψ + ω_s x_p, κ_s)` as in the propensity model's simulator
(`κ_s ~ LogNormal(logμκ, σκ)`, ψ one of `angles` drawn with the stick-breaking probabilities α (as for `simulate_stems(η; ...)`), uniform ϕ and
orientation, uniform outlier angles with probability `outlier`). `organs` is one count or one per stem; `x` the twist coordinate of each stem (e.g. mm of stem below each organ; default: the positions
0, 1, …), and the twist `ω_s ~ N(torsion_mean, torsion_sd²)` is in degrees per unit of x. Returns (; angles, orders,
delays, torsion, κ, outliers, ψ, o, ϕ).
"""
function simulate_stems(
        f::DelayLaw; plants::Int = 100, organs = 50, x = nothing, logμκ::Real = 1.5, σκ::Real = 0.0, α = nothing,
        angles = (Golden_angle, Lucas_angle), outlier::Real = 0.0, torsion_mean::Real = 0.0, torsion_sd::Real = 0.0,
        rng::AbstractRNG = Random.default_rng()
    )
    α = _simulation_alpha(α, angles)
    ns = organs isa Integer ? fill(organs, plants) : collect(organs)
    xs = x === nothing ? [torsion_coordinate(n) for n in ns] : x
    (length(ns) == plants && length(xs) == plants && all(length.(xs) .== ns)) ||
        throw(ArgumentError("organs and x: one entry per stem, x with one coordinate per organ"))
    out = map(1:plants) do s
        n = ns[s]
        e = [rand(rng, f) for _ in 1:n]
        σ = sortperm((1:n) .+ e)
        (; σ, e, _simulate_angles(rng, σ, xs[s]; logμκ, σκ, α, angles, outlier, torsion_mean, torsion_sd)...)
    end
    return (;
        angles = [z.y for z in out], orders = [z.σ for z in out], delays = [z.e for z in out], torsion = [z.ω for z in out],
        κ = [z.κ for z in out], outliers = [z.outliers for z in out], ψ = [z.ψ for z in out], o = [z.o for z in out],
        ϕ = [z.ϕ for z in out],
    )
end

"""
    simulate_stems(fit::PhyllotaxisFit; laplace = false, rng)

Stems like the data of the fit, drawn from the fitted model: as many stems, with the same numbers of organs and the same
twist coordinates, and the fitted costs, precision law, canonical angles and their probabilities, outlier probability
and twist law. With
`laplace = true`, the parameters are first drawn from the Laplace approximation of the posterior (one draw per call),
so that replicates carry the uncertainty of the fit. Returns the result of `simulate_stems(η; ...)` with the parameters
used, `θ` (`constrained_parameters`).

A posterior predictive check compares a statistic of the data with its values on replicates, e.g. the divergence
angles (`divergence_angles`) of the corrected stems against those of `[simulate_stems(fit; laplace = true) for _ in 1:100]`.
"""
function simulate_stems(fit::PhyllotaxisFit; laplace::Bool = false, rng::AbstractRNG = Random.default_rng())
    m = fit.model
    u = fit.u
    if laplace
        _negH_posdef(fit) || throw(ArgumentError("the Hessian of the fit is not negative definite: no Laplace draws"))
        u = u .+ cholesky(Symmetric(_vcov_u(fit))).L * randn(rng, length(u))
    end
    θ = constrained_parameters(m, u)
    mω, sω = (_has_twist(m) ? (θ.m_ω, θ.s_ω) : (0.0, 0.0))
    sim = simulate_stems(
        θ.η; plants = length(m.data), organs = length.(m.data), x = m.torsion_x, θ.logμκ, θ.σκ, θ.α, m.grid.angles,
        outlier = θ.outlier, torsion_mean = mω, torsion_sd = sω, rng
    )
    return (; sim..., θ)
end

"""
    simulate_stems(prior::PhyllotaxisPrior; x, torsion = default_torsion_prior(x), outlier = true, plants = 100,
        organs = 50, rng)

Stems drawn from the prior, for a prior predictive check: the parameters are drawn once from `prior` and `torsion`
(costs η, precision law `log μκ`, `σκ`, stick-breaking α, outlier probability `π_o` with `outlier = true`, twist law
`m_ω`, `s_ω`), then `plants` stems are drawn with them as by `simulate_stems(η; ...)`. Calling it many times shows
what the priors say before any data, e.g. the divergence angles (`divergence_angles`) and the overtaking profile of
the true orders. `x`, the twist coordinate, as in `PhyllotaxisModel`: the length of stem below each organ (mm),
`:position`, or omitted with `torsion = nothing`. Returns the result of `simulate_stems(η; ...)` with the parameters
drawn, `θ = (; η, logμκ, σκ, α, outlier, m_ω, s_ω)` (η: the k costs η_1..η_k).
"""
function simulate_stems(
        prior::PhyllotaxisPrior; x = nothing, torsion::Union{Nothing, TorsionPrior} = default_torsion_prior(x), outlier::Bool = true,
        plants::Int = 100, organs = 50, rng::AbstractRNG = Random.default_rng()
    )
    ns = organs isa Integer ? fill(organs, plants) : collect(organs)
    xs = _torsion_coordinates([1:n for n in ns], torsion, x)
    η = rand(rng, LogNormalSoftPlus(collect(Float64, prior.μΔ), collect(Float64, prior.σΔ)))
    logμκ = rand(rng, Normal(prior.mκ, prior.sκ))
    σκ = rand(rng, _halft(prior.νκ, prior.τκ))
    α = map((a, b) -> rand(rng, Beta(a, b)), prior.aα, prior.bα)
    π_o = outlier ? rand(rng, Beta(prior.aπ, prior.bπ)) : 0.0
    m_ω, s_ω = (torsion === nothing ? (0.0, 0.0) : (rand(rng, Normal(torsion.mt, torsion.st)), rand(rng, _halft(torsion.νt, torsion.τt))))
    sim = simulate_stems(
        η; plants, organs = ns, x = xs, logμκ, σκ, α, prior.angles, outlier = π_o, torsion_mean = m_ω,
        torsion_sd = s_ω, rng
    )
    return (; sim..., θ = (; η, logμκ, σκ, α, outlier = π_o, m_ω, s_ω))
end

"""
    divergence_angles(y; o = 1, degrees = true)

The divergence angles of a stem from its absolute angles y (radians, bottom to top): the angle from each organ to the
next, `mod(o (y[i + 1] − y[i]), 2π)`, n − 1 of them. o = +1 measures counter-clockwise; for a stem whose spiral turns the
other way, o = −1 makes the canonical divergence read 137.5° as well (`simulate_stems` returns the orientation of each
stem, `o`, and `decode_orders(fit; full = true)` that of each data stem). In degrees by default.
"""
function divergence_angles(y::AbstractVector{<:Real}; o::Integer = 1, degrees::Bool = true)
    d = [mod(o * (y[i + 1] - y[i]), 2π) for i in 1:(length(y) - 1)]
    return degrees ? rad2deg.(d) : d
end
