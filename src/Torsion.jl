# Torsion
#
# Stem torsion, shared by the models. The organ at stem position p is rotated by `ω_s x_p` in the absolute frame, with one
# rate `ω_s` per stem (degrees per unit of x) and `x_p` the torsion coordinate of the stem:
#
# - the stem length below p in mm, `torsion_coordinate(ℓ)` from the n − 1 internodes (preferred: the twist accumulates
#   along the length; Landrein et al. 2013: an internode of length I on a stem of radius r twisted by α rotates the organs
#   above it by I tan α / r, so `ω_s = tan α / r` for a constant α / r);
# - p − 1, `torsion_coordinate(n)`, when the length is not measured (degrees per stem position).
#
# The rates are random effects, like κ: `ω_s ~ N(m_ω, s_ω²)`, with (`m_ω`, `s_ω`) fitted (hyperprior `TorsionPrior`) and each
# `ω_s` integrated out of its stem's likelihood. The per-stem likelihood is sharp compared with the population law, and can be multimodal in ω (a twist
# per position is confounded with the divergence angle; alternative spirals with a few permutations give secondary modes),
# so the integral uses *adaptive* quadrature: Gauss–Hermite nodes placed on each mode of the stem's own likelihood, found
# by a scan at preliminary parameters (`stem_nodes`), and kept fixed during the fit (an importance-sampling rule with a
# Gaussian-mixture proposal, `TorsionNodes`). The fitted objective is then a smooth function of the global parameters and
# (`m_ω`, `log s_ω`), maximised by Newton (`newton_map` in `Fitting.jl`; the derivatives in `AngleLikelihood.jl`).


"""
    corrected_angles(model, s; ω = 0)
    corrected_angles(fit, s)

Angles of stem s with a twist of rate ω (degrees per unit of the twist coordinate) removed; from a `fit_map` result, the
stem's most probable rate (no correction for a model without twist).
"""
function corrected_angles end

"""
    TorsionPrior(mt = 0.0, st = 2.0, νt = 4.0, τt = 1.0)

Hyperprior of the twist population `ω_s ~ N(m_ω, s_ω²)`, in degrees per unit of the coordinate `torsion_x` (°/mm with
internode lengths): `m_ω ~ N(mt, st²)`, `s_ω ~ half-t(νt, τt)`. The default, that of `PhyllotaxisModel` with internode lengths, puts the
mean twist within about ±4°/mm (two sd) and the spread between stems below 2.1°/mm with probability 0.9 (median 0.74):
wide for Arabidopsis inflorescences, which twist by about 1°/mm. An informative prior on the mean twist is a small
st. For rates per organ (`torsion_x = :position`), see `default_torsion_prior`.
"""
Base.@kwdef struct TorsionPrior
    mt::Float64 = 0.0
    st::Float64 = 2.0
    νt::Float64 = 4.0
    τt::Float64 = 1.0
end

"""
    default_torsion_prior(torsion_x = nothing; internode = 6.0)

The twist prior a model uses when none is given: `TorsionPrior()` (°/mm) for lengths of stem, and for
`torsion_x = :position` (degrees per organ) the same prior scaled by a typical internode of `internode` mm (6 mm, that
of Arabidopsis inflorescences): `TorsionPrior(st = 2 internode, τt = internode)`.
"""
default_torsion_prior(torsion_x = nothing; internode::Real = 6.0) =
    torsion_x === :position ? TorsionPrior(st = 2.0 * internode, τt = 1.0 * internode) : TorsionPrior()

"log hyperprior of (`m_ω`, `log s_ω`), Jacobian of the log included"
torsion_hyperprior(p::TorsionPrior, m, logs) = logpdf(Normal(p.mt, p.st), m) + logpdf(_halft(p.νt, p.τt), exp(logs)) + logs

"`x_p = p − 1` (degrees per stem position) for a stem of n organs, or the stem length below p from its n − 1 internodes"
torsion_coordinate(n::Integer) = collect(0.0:(n - 1))
torsion_coordinate(ℓ::AbstractVector{<:Real}) = vcat(0.0, cumsum(Float64.(ℓ)))

"mean step of a coordinate (1 per position, or the mean internode): the scale of a rate"
torsion_step(x::AbstractVector) = x[end] / (length(x) - 1)

"angles with the twist of rate ω (degrees per unit of x) removed (generic in ω: a dual rate gives dual angles)"
torsion_corrected(y::AbstractVector, x::AbstractVector, ω::Real) = ((ω isa AbstractFloat && iszero(ω)) ? y : y .- deg2rad(ω) .* x)

"""
    scan_rate(f, step; scan = -25:0.5:25, tol = 0.01)

Rate (per unit of x) maximising f(rate): a scan over `scan` followed by golden-section refinement to `tol`; `scan` and
`tol` are in degrees per mean step `step` of the coordinate, so the same grid suits positions and millimetres.
"""
function scan_rate(f, step::Real; scan = -25.0:0.5:25.0, tol::Real = 0.01)
    g(t) = f(t / step)
    v = [g(t) for t in scan]
    i = argmax(v)
    t, _ = golden_section_max(g, scan[max(i - 1, 1)], scan[min(i + 1, length(scan))]; tol)
    return t / step
end

"""
    golden_section_max(f, a, b; tol = 1e-3, score = identity)

Maximum of a unimodal f on [a, b] by golden-section search, to an interval narrower than `tol`. `score(f(x))` is the
number compared (for an f that returns a richer object). Returns (x, f(x)) of the best point evaluated.
"""
function golden_section_max(f, a::Real, b::Real; tol::Real = 1.0e-3, score = identity)
    c = (sqrt(5) - 1) / 2
    x1, x2 = b - c * (b - a), a + c * (b - a)
    f1, f2 = f(x1), f(x2)
    while b - a > tol
        if score(f1) > score(f2)
            b, x2, f2 = x2, x1, f1
            x1 = b - c * (b - a)
            f1 = f(x1)
        else
            a, x1, f1 = x1, x2, f2
            x2 = a + c * (b - a)
            f2 = f(x2)
        end
    end
    return score(f1) > score(f2) ? (x1, f1) : (x2, f2)
end


"""
    TorsionNodes(ω, logw, modes)

Fixed quadrature rule for each stem's rate: `∫ L_s(ω) p(ω) dω ≈ Σ_j exp(logw[s][j]) L_s(ω[s][j]) p(ω[s][j])`, with
`logw = log(Gauss–Hermite weight × mixture weight) − log q_s(ω)` for the Gaussian-mixture proposal `q_s` placed on the modes
of `L_s` (`modes[s]`: (centre, sd, log-likelihood) of each). Exact in expectation for any p (multiple importance sampling,
balance heuristic); accurate when `L_s` is close to Gaussian around each mode and p varies slowly on the scale of the sd.
"""
struct TorsionNodes
    ω::Vector{Vector{Float64}}
    logw::Vector{Vector{Float64}}
    modes::Vector{Vector{NTuple{3, Float64}}}
end

"""
    stem_nodes(f, step; law = nothing, scan = -25:0.5:25, Δ = 8.0, tol = 0.01, maxmodes = 16, nnodes = 9, inflate = 1.25,
               margin = 3.0)

Nodes of one stem from its log-likelihood f(ω): scan (degrees per mean step `step`), local maxima within Δ log-units of
the best, each refined by golden section, with sd from the curvature (× `inflate`); `nnodes` Gauss–Hermite nodes per
kept mode. Returns (ω, logw, modes, others) for `TorsionNodes`; `others`, the refined modes not kept, as `modes`.

The modes are ranked by their posterior mass, the Laplace mass of the likelihood under the population law
`law = (m_ω, s_ω)` (rates per unit of x; `nothing`: a flat law, the mass of the likelihood alone). The heaviest are kept
until the others hold less than `tol` of the total, at most `maxmodes`: what is left out is what contributes least to
the stem's integral at that law. The law only chooses the modes; the node weights do not depend on it.

Only the scan maxima within Δ + `margin` of the best scan value (likelihood × law) are refined: a peak between two scan
points can rise above its scan value by (h / 2)² / (2 sd²) for a scan step h, which `margin` = 3 covers down to peaks
of sd 0.1 per step.
"""
function stem_nodes(
        f, step::Real; law = nothing, scan = -25.0:0.5:25.0, Δ::Real = 8.0, tol::Real = 0.01, maxmodes::Int = 16,
        nnodes::Int = 9, inflate::Real = 1.25, margin::Real = 3.0
    )
    g(t) = f(t / step)
    # the law in degrees per step; log of a mode's posterior mass from its centre t, sd h and log-likelihood ll
    lawt = (law === nothing ? nothing : (law[1] * step, law[2] * step))
    prior(t) = (lawt === nothing ? 0.0 : logpdf(Normal(lawt[1], lawt[2]), t))
    logmass(t, h, ll) = ll + log(h) + (lawt === nothing ? 0.0 : logpdf(Normal(lawt[1], hypot(lawt[2], h)), t))
    v = [g(t) for t in scan]
    sv = v .+ prior.(scan)
    cand = [i for i in eachindex(v) if (i == 1 || v[i] ≥ v[i - 1]) && (i == length(v) || v[i] ≥ v[i + 1])]
    smax = maximum(sv[cand])
    filter!(i -> sv[i] ≥ smax - Δ - margin, cand)
    sort!(cand; by = i -> -sv[i])
    found = NTuple{4, Float64}[] # (centre, sd, log-likelihood, log posterior mass), per step
    for i in cand[1:min(end, 2 * maxmodes)]
        a, b = scan[max(i - 1, 1)], scan[min(i + 1, length(scan))]
        t = scan_rate(g, 1.0; scan = range(a, b; length = 5), tol = 0.002) # golden section on [a, b]
        gt = g(t)
        any(m -> abs(m[1] - t) < 0.25, found) && continue
        δ = 0.05
        c2 = (g(t + δ) - 2gt + g(t - δ)) / δ^2
        sd = min(1 / sqrt(max(-c2, 1.0e-3)), 2.0)
        push!(found, (t, inflate * sd, gt, logmass(t, sd, gt)))
    end
    sort!(found; by = m -> -m[4])
    lm = [m[4] for m in found]
    share = exp.(lm .- logsumexp(lm))
    nkeep = min(something(findfirst(≥(1 - tol), cumsum(share)), length(found)), maxmodes)
    modes, rest = found[1:nkeep], found[(nkeep + 1):end]
    # mixture weights ∝ Laplace mass of each mode's likelihood; nodes in rate units (per unit of x)
    best = maximum(m -> m[3], modes)
    lπ = [m[3] - best + log(m[2]) for m in modes]
    lπ .-= logsumexp(lπ)
    z, w = gausshermite(nnodes; normalize = true)
    comps = [(m[1] / step, m[2] / step) for m in modes]
    logq(ω) = logsumexp([lπ[r] + logpdf(Normal(c, h), ω) for (r, (c, h)) in enumerate(comps)])
    ω, logw = Float64[], Float64[]
    for (r, (c, h)) in enumerate(comps), j in eachindex(z)
        x = c + h * z[j]
        push!(ω, x)
        push!(logw, lπ[r] + log(w[j]) - logq(x))
    end
    perunit(ms) = NTuple{3, Float64}[(m[1] / step, m[2] / step, m[3]) for m in ms]
    return ω, logw, perunit(modes), perunit(rest)
end

"""
    left_out_mass(modes, others, mω, sω)

Laplace estimate of the share of a stem's rate posterior, under the population law N(m_ω, s_ω²), held by `others`, the
modes `stem_nodes` did not keep (each (centre, sd, log-likelihood), as `modes`).
"""
function left_out_mass(modes, others, mω::Real, sω::Real)
    isempty(others) && return 0.0
    lm(m) = m[3] + log(m[2]) + logpdf(Normal(mω, hypot(sω, m[2])), m[1])
    kept, out = logsumexp(map(lm, modes)), logsumexp(map(lm, others))
    return exp(out - logaddexp(kept, out))
end

"log terms `a_j = logw_j + ℓ_j + log N(ω_j | m, s)` of one stem's integral; the stem's integrated log-likelihood is logsumexp(a)"
node_logterms(ω, logw, ℓ, m, s) = [logw[j] + ℓ[j] + logpdf(Normal(m, s), ω[j]) for j in eachindex(ω)]

"posterior of one stem's rate from its node terms a (Float64): (mean, sd, most probable mode centre, mass of that mode)"
function node_posterior(ω, a, modes)
    pw = exp.(a .- logsumexp(a))
    μ = sum(pw .* ω)
    sd = sqrt(max(sum(pw .* (ω .- μ) .^ 2), 0.0))
    nn = length(ω) ÷ length(modes)
    mass = [sum(pw[((r - 1) * nn + 1):(r * nn)]) for r in eachindex(modes)]
    b = argmax(mass)
    return μ, sd, modes[b][1], min(mass[b], 1.0) # (a sum of normalised weights can exceed 1 by rounding)
end
