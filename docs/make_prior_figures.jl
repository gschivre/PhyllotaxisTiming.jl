# Figure of the manual page "The priors" (docs/src/priors.md): the prior predictive check of the default priors.
# Simulated stems only, no fit, about a minute. Run from the docs environment (CairoMakie):
#   julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make_prior_figures.jl")'

using PhyllotaxisTiming, Random, Statistics
using CairoMakie

const FIG = joinpath(@__DIR__, "src", "figures")

# the data lines of a summary file in docs/data (comments and the header skipped)
datalines(f) = filter(l -> !isempty(l) && !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", f)))[2:end]

# the stems of the page: 40 stems of 45 organs, internodes shortening from 9 to 3 mm (as in "Simulating stems")
internodes(n) = [9.0 - 6.0 * (p - 1) / (n - 2) for p in 1:(n - 1)]
const ORGANS = 45
const X = [torsion_coordinate(internodes(ORGANS)) for _ in 1:40]

# one prior draw: the parameters, then 40 stems; their divergence angles (each stem's orientation) and the overtaking
# profile of their true orders
function prior_draw(rng; prior = PhyllotaxisPrior(), torsion = TorsionPrior())
    sim = simulate_stems(prior; x = X, torsion, plants = length(X), organs = ORGANS, rng)
    div = reduce(vcat, [divergence_angles(y; o) for (y, o) in zip(sim.angles, sim.o)])
    q = overtaking_profile([(; orders = [σ], w = [1.0]) for σ in sim.orders]).q
    return (; div, q, sim.θ)
end

function fig_prior_predictive(; ndraws = 400, rng = Xoshiro(2026))
    draws = [prior_draw(rng) for _ in 1:ndraws]
    edges = 0:7.5:360
    centres = edges[1:(end - 1)] .+ step(edges) / 2
    dens(v) = (
        h = zeros(length(centres)); for a in v
            h[clamp(floor(Int, a / step(edges)) + 1, 1, length(h))] += 1
        end; h ./ (length(v) * step(edges))
    )
    H = reduce(hcat, [dens(d.div) for d in draws]) # one column per prior draw
    band(M, p) = [quantile(r, p) for r in eachrow(M)]
    # the reference: the 116 wild-type stems of the calibration (summaries in docs/data, written by the calibration
    # script): the density of their divergence angles in the same bins, and the overtaking profile of their decoded orders
    href = [parse(Float64, split(l, ",")[2]) for l in datalines("wt_divergence_density.csv")]
    length(href) == length(centres) || error("wt_divergence_density.csv: $(length(href)) bins, the figure has $(length(centres))")
    wt = [parse.(Float64, split(l, ",")) for l in datalines("wt_profile.csv")]
    qref, qse = [r[2] for r in wt], [r[3] for r in wt]

    fig = Figure(size = (1100, 430))
    ax1 = Axis(
        fig[1, 1]; xlabel = "divergence angle (°)", ylabel = "density", xticks = 0:45:360,
        title = "(a) Divergence angles of stems drawn from the priors", titlesize = 14
    )
    band!(ax1, centres, band(H, 0.05), band(H, 0.95); color = (:steelblue, 0.25), label = "prior, 90 % of draws")
    band!(ax1, centres, band(H, 0.25), band(H, 0.75); color = (:steelblue, 0.45), label = "prior, 50 % of draws")
    lines!(ax1, centres, band(H, 0.5); color = :steelblue, linewidth = 2, label = "prior, median")
    lines!(ax1, centres, href; color = :black, linestyle = :dash, linewidth = 1.5, label = "116 wild-type stems")
    vlines!(ax1, [137.5, 275.0, 222.5]; color = :gray60, linestyle = :dot)
    text!(ax1, [137.5, 275.0, 222.5], fill(0.0, 3); text = ["ψ", "2ψ", "−ψ"], align = (:center, :bottom), offset = (0, 4), fontsize = 12, color = :gray40)
    xlims!(ax1, 0, 360)
    ylims!(ax1, 0, nothing)
    axislegend(ax1; position = :rt, framevisible = true, labelsize = 11)

    Q = reduce(hcat, [d.q for d in draws]) # lag × draw
    Qf = max.(Q, 1.0e-5) # a draw with no overtaking at a lag, drawn at the bottom of the axis
    ax2 = Axis(
        fig[1, 2]; xlabel = "distance d (sites)", ylabel = "q_d, fraction overtaken", yscale = log10, xticks = 1:4,
        title = "(b) Overtaking profile", titlesize = 14
    )
    for (lo, hi, a) in ((0.05, 0.95, 0.25), (0.25, 0.75, 0.45))
        band!(ax2, 1:4, band(Qf, lo), band(Qf, hi); color = (:steelblue, a))
    end
    scatterlines!(ax2, 1:4, band(Qf, 0.5); color = :steelblue, linewidth = 2, label = "prior, median")
    rangebars!(ax2, 1:4, qref .- 2 .* qse, qref .+ 2 .* qse; color = :black, whiskerwidth = 6)
    scatterlines!(ax2, 1:4, qref; color = :black, linestyle = :dash, marker = :diamond, label = "116 wild-type stems (± 2 se)")
    ylims!(ax2, 1.0e-5, 1)
    axislegend(ax2; position = :lb, framevisible = true, labelsize = 11)
    colsize!(fig.layout, 1, Relative(0.58))
    save(joinpath(FIG, "p1_prior_predictive.png"), fig; px_per_unit = 2)

    # numbers quoted on the page
    θs = [d.θ for d in draws]
    return (;
        q_median = band(Q, 0.5), q05 = band(Q, 0.05), q95 = band(Q, 0.95), qref,
        κ_sd_deg = quantile([rad2deg(1 / sqrt(exp(θ.logμκ))) for θ in θs], [0.05, 0.5, 0.95]),
        golden = quantile([θ.α[1] for θ in θs], [0.05, 0.5, 0.95]),
        outlier = quantile([θ.outlier for θ in θs], [0.05, 0.5, 0.95]),
        drift_top = quantile([abs(θ.m_ω) * X[1][end] for θ in θs], [0.5, 0.9]),
    )
end

fig_prior_predictive()
