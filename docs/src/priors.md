# The priors

Every parameter of the model has a prior. The defaults are weak: they rule out what is implausible (a stem that
twists by tens of degrees per mm, a precision of a few degrees) and leave the rest to the data. This page says what
each default means, how to change it, and how to check a prior before fitting, by drawing stems from it.

```julia
m = PhyllotaxisModel(angles; torsion_x = x)   # the same as:
m = PhyllotaxisModel(angles, PhyllotaxisPrior(); torsion_x = x, torsion = TorsionPrior())
```

## The twist needs the length of the stem

A stem twists as it elongates, so the rotation of an organ grows with the length of stem below it, not with its rank
([§2.3](angles.md#2.3-The-twist)). The model therefore asks for that length, `torsion_x`, built from the internodes
with `torsion_coordinate(internodes)` (in mm).

**Without internode lengths**, `torsion_x = :position` counts the twist per organ instead, ``x_p = p - 1``.

**assumption** — all the internodes of a stem have the same length.

They do not: on *Arabidopsis* inflorescences, they shorten from about 6 mm at the base to 2.5 mm at the top. The
length below an organ then departs from a straight line in its rank by 22 mm on a typical stem, and up to 44 mm. At a
twist of 1°/mm, a twist counted per organ leaves errors of 20 to 40° along the stem, as large as the angular noise.
The model can only read them as noise or as permutations.

**Simulation.** Forty stems with the internodes of measured stems, a twist of 0.9 ± 0.6°/mm and the delay law of the
running example, fitted once with their lengths and once with `torsion_x = :position`.

**result** — the fit with the lengths decodes 97 % of the organs correctly, the per-organ fit 92 %. The per-organ fit
also underestimates the precision (a circular sd of 28° instead of 24°) and finds permutations that are not there:
the fraction overtaken at distance 1 is 0.109 instead of 0.087, at distance 2 0.042 instead of 0.027 (with the
lengths: 0.095 and 0.030). Two groups measured one with and one without lengths would differ by this much from the
twist alone.

`torsion = nothing` fits no twist at all. Even a stem said to be untwisted drifts, and the drift is then read as
permutations ([§2.3](angles.md#2.3-The-twist)): use it only for stems simulated without twist.

## The phyllotaxis prior

`PhyllotaxisPrior()` holds the priors of the order, the precision of the angles, the canonical angles and the outliers:

| parameter | what it is | default prior | what the default says |
|---|---|---|---|
| ``\eta_d``, ``d = 1, \dots, k`` | the cost of a displacement by ``d`` sites: its propensity ``e^{\eta_d}`` relative to staying in place ([§4.2](propensity.md)) | ``\eta_d = -(\Delta_1 + \dots + \Delta_d)``; for the default band ``k = 4``, log-normal gaps of means 1.2, 1.4, 0.5, 0.5 and variances 0.41, 0.56, 0.16, 0.16 (`μΔ`, `σΔ`, from `η_prior`; `LogNormalSoftPlus`), calibrated on wild-type stems ([below](#Where-the-default-gaps-come-from)) | a longer displacement is never cheaper than a shorter one; on average ``\eta = (-1.2, -2.6, -3.1, -3.6)``: a displacement by one is about a third as likely as staying in place, by four about 35 times less likely |
| ``\log\mu_\kappa`` | the median precision of the angles (von Mises concentration ``\kappa``) | ``\mathcal N(1.5, 0.5^2)`` (`mκ`, `sκ`) | a median ``\kappa`` of ``e^{1.5} \approx 4.5``, a circular sd of 27° (90 % of the prior between 18° and 41°) |
| ``\sigma_\kappa`` | how much the precision varies between stems (sd of ``\log\kappa``) | half-t(4, 0.25) (`νκ`, `τκ`) | stems of a group differ little in precision: median 0.19 (a factor 1.2 in ``\kappa``), below 0.53 with probability 0.9 |
| ``\alpha`` | the probability that a stem follows the golden spiral rather than the Lucas one | Beta(95, 5) (`aα`, `bα`, `angles`) | about one stem in twenty on the Lucas spiral (α between 0.91 and 0.98 with probability 0.9) |
| ``\pi_o`` | the probability that an angle is an outlier, uniform on the circle | Beta(1, 49) (`aπ`, `bπ`) | 2 % on average (median 1.4 %), rarely above 6 % |

The gaps must stay positive, so the fit does not work on them directly. Each gap is mapped to the real line by the
inverse of the softplus, ``\theta_d = \log(e^{\Delta_d} - 1)``, so that ``\Delta_d = \log(1 + e^{\theta_d})``. The fit
finds the most probable ``\theta``, with the log-Jacobian of this map added to the log-normal prior
([§4.4](propensity.md#4.4-Fitting)). The softplus is close to the identity for large gaps and to ``e^{\theta_d}`` for
small ones, so a small gap is still fitted on a log-like scale.

And `TorsionPrior()`, the prior of the twist population ``\omega_s \sim \mathcal N(m_\omega, s_\omega^2)``:

| parameter | what it is | default prior | what the default says |
|---|---|---|---|
| ``m_\omega`` | the mean twist rate of the stems, °/mm | ``\mathcal N(0, 2^2)`` (`mt`, `st`) | either direction, within about ±4°/mm |
| ``s_\omega`` | the spread of the rates between stems, °/mm | half-t(4, 1) (`νt`, `τt`) | median 0.74°/mm, below 2.1°/mm with probability 0.9 |

*Arabidopsis* inflorescences twist by about 1°/mm, well inside both. With `torsion_x = :position`, the default is
`default_torsion_prior(:position)`, the same prior in degrees per organ for internodes of 6 mm:
`TorsionPrior(st = 12.0, τt = 6.0)`.

## Where the default gaps come from

The gaps of the costs are the one default that is not weak. Long displacements are rare, so a stem carries little
information about them, and the prior sets them in part ([§4.3](propensity.md#4.3-Prior)). The default is therefore
calibrated on wild-type stems.

**The stems.** 116 inflorescences of *Arabidopsis thaliana* Col-0 from six experiments (10 to 46 stems each, 5,460
organs in all). The plants grew 4 weeks in short days (8 h light, 16 h dark), then in long days (16 h, 8 h), at 21 °C
by day and 19 °C by night, 50 % relative humidity and 120 µmol m⁻² s⁻¹ of light. These conditions are expected to
give somewhat more permutations than long days throughout: a month of short days enlarges the meristem
[landrein2015meristem](@cite). The default thus leans towards disorder for plants grown in long days only. Every
stem was fitted with its internode lengths and the twist.

**The fits.** Under a weak reference prior (every gap of mean 1.5 and variance 9, so 90 % between 0.08 and 5.4), the
stems were fitted all together, then each experiment alone:

| gap | all 116 stems | the six experiments | spread between experiments (sd of ``\log\Delta``) | default: mean (sd of ``\log\Delta``) |
|---|---|---|---|---|
| ``\Delta_1`` | 1.16 ± 0.03 | 0.93 to 1.29 | 0.10 | 1.2 (0.5) |
| ``\Delta_2`` | 1.46 ± 0.12 | 1.01 to 2.09 | 0.26 | 1.4 (0.5) |
| ``\Delta_3`` | 0.52 ± 0.20 | 0.33 to 0.67 | none detected | 0.5 (0.7) |
| ``\Delta_4`` | 0.22 ± 0.17 | 0.28 to 1.04 | none detected | 0.5 (0.7) |

*The spread is the standard deviation of ``\log\Delta_d`` between experiments beyond their own standard errors
(random effects): 0.10 is about 10 % from one experiment to the next, 0.26 about 30 %.*

**result** — ``\Delta_1`` is well determined and varies little between experiments (about 10 %). ``\Delta_2`` varies
more, from about 1 to 2. Both differ more than their standard errors allow (p = 0.01 and 0.02): batches of plants
differ in how often they swap neighbours, and more in how often they swap sites two apart. ``\Delta_3`` and
``\Delta_4`` are poorly determined in each experiment; combining the experiments gives 0.48 and 0.50 (the ``\Delta_4``
of all the stems together, 0.22, is below every experiment's, but within its standard error). The overtaking profile
of the 116 stems is ``q_1, \dots, q_4`` = 0.095, 0.026, 0.012, 0.006: beyond ``d = 2``, each distance is overtaken
about half as often as the one before.

**The default.** The means of ``\Delta_1`` and ``\Delta_2`` are those of all the stems. ``\Delta_3`` and ``\Delta_4``
share the mean of the experiments combined, 0.5: the prior expects the tail to keep decaying at the same rate. The
widths, a standard deviation of 0.5 and 0.7 on the log scale, are two to five times the spread between experiments,
so a mutant with twice or half the wild-type gaps lies within the 90 % range of the prior.

**How much the prior weighs.** With 116 stems, little. Under a prior that expects long displacements to be far
rarer (gaps growing to 2 and 3.75 at ``d = 3`` and 4), they give nearly the same ``\Delta_1`` to ``\Delta_3`` and the same
profile (``q_4`` = 0.0051 instead of 0.0057); only ``\Delta_4`` moves, from 0.22 to 0.81.

**Simulation.** Stems drawn from the fit of the 116 wild-type stems, with the internodes and organ counts of real
stems: three sets of 40 stems and six of 11, each fitted under the default and under that prior. The overtaking
profile decoded from the fits is compared with that of the true orders (totals over the sets).

**result** — with 40 stems, the default recovers ``q_3`` and ``q_4`` at 0.81 and 0.78 of their true values: rare
long displacements are hard to decode, whatever the prior. The prior that expects fewer of them loses more, a third
of ``q_3`` and half of ``q_4`` (0.64 and 0.52). With 11 stems, a set holds only one to three pairs overtaken at
``d = 4``, and the decoded ``q_3`` and ``q_4`` range from a quarter to one and a half times their true values. Under both
priors they also come out about 40 % higher than with 40 stems, so two groups of very different sizes differ at ``d = 3`` and 4
by their sizes alone. Simulating stems at the sizes of the groups calibrates such a comparison.

**Why a prior centred on the wild type?** A prior that expects fewer long displacements looks cautious, but it loses
a third to a half of them even with 40 stems, and a fit would report this loss as a property of the plants. With
other plants (another accession, other growth conditions), the gaps can be set from their own wild
type the same way: fit it under a weak prior, and give its gaps, with variances that cover the spread between
experiments, to `η_prior`.

**Displacements beyond the band.** A displacement beyond the band ``k`` cannot be decoded, but it does not pile up at
``\lvert d\rvert = k``. An organ displaced by ``d`` sites lies ``d\psi`` from its own place on the spiral (modulo
360°), and the model reads it as whatever lies closest. On the golden spiral, a displacement by +5 lands at −32.5°:
20° from a displacement by −3, 32.5° from no displacement at all (read as noise, or as an outlier). On the Lucas
spiral it lands at 137.5°: 23.5° from a displacement by −2, 38° from one by +1. Where the displacements beyond the
band go thus depends on the canonical angle: they do not bias the last gap alone. With the wild-type decay they are
rarer still than displacements by four, so a band of 4 suits wild-type stems; for a mutant with many long
displacements, refit with ``k = 5``.

## Adapting a prior

Only the keywords given change; the others keep their defaults:

```julia
# stems measured less precisely: a lower expected precision
prior = PhyllotaxisPrior(; mκ = 1.0, sκ = 0.7)
# a mutant expected to lose the golden spiral more often: a flat prior on α
prior = PhyllotaxisPrior(; aα = 1, bα = 1)
# a noisier pipeline: more outliers expected (mean 10 %)
prior = PhyllotaxisPrior(; aπ = 2, bπ = 18)
# a prior from a previous experiment on the mean twist: 1.0 ± 0.3 °/mm
torsion = TorsionPrior(; mt = 1.0, st = 0.3)

m = PhyllotaxisModel(angles, prior; torsion_x = x, torsion)
```

The band and the costs go together: a band of ``k = 5`` needs five gaps (`μΔ, σΔ = η_prior(means, variances)`, with
five of each). The canonical angles have [their own page](canonical_angles.md).

## Checking the priors by simulation

A prior is easier to judge by what it predicts than by its parameters. `simulate_stems(prior; x, torsion)` draws
one set of parameters from the priors, then stems with those parameters. Repeated, it shows the stems that the priors
consider possible before any data (a *prior predictive check*):

```julia
using PhyllotaxisTiming, Random, Statistics
rng = Xoshiro(2026)

internodes(n) = [9.0 - 6.0 * (p - 1) / (n - 2) for p in 1:(n - 1)]
x = [torsion_coordinate(internodes(45)) for _ in 1:40]   # 40 stems of 45 organs

draws = map(1:400) do _
    sim = simulate_stems(PhyllotaxisPrior(); x, plants = 40, organs = 45, rng)
    divergences = reduce(vcat, [divergence_angles(y; o) for (y, o) in zip(sim.angles, sim.o)])
    profile = overtaking_profile([(; orders = [σ], w = [1.0]) for σ in sim.orders]).q
    (; divergences, profile, sim.θ)     # θ: the parameters of this draw
end
```

![Prior predictive check of the default priors](figures/p1_prior_predictive.png)

*Figure 1. Stems drawn from the default priors: 400 draws of the parameters, each with 40 stems of 45 organs.
(a) The distribution of the divergence angles (median and 50 % and 90 % bands over the draws), against the 116
wild-type stems of the calibration (dashed, [above](#Where-the-default-gaps-come-from)), each in its own orientation.
(b) The overtaking profile: the fraction of pairs of sites ``d`` apart whose organs are inverted on the stem, for the
true orders of the drawn stems, against the decoded orders of the 116 wild-type stems (dashed, ± 2 standard
errors).*

**Reading the check.** The default priors are wider than the wild type. Their stems have a lower precision (a
median ``\kappa`` of 4.5, against 6.6 for the wild-type stems), so their divergence angles spread far more around
137.5°, and they range from well ordered to very disordered: ``q_1`` from 0.02 to 0.27 (90 % of the draws). The
profile is centred on the wild type, as calibrated: the prior median is 0.135, 0.036, 0.014 and 0.005 at ``d = 1`` to
4, against 0.095, 0.026, 0.012 and 0.006 for the wild-type stems. At ``d = 4`` the prior is the widest, from none to
0.04: few stems carry displacements by four, so this is where the prior weighs most on a fit. It is why groups are
compared on ``d = 1, 2, 3`` (`compare_profiles`).

The same check applies to any prior: pass it to `simulate_stems` (and `torsion` for the twist prior), and compare what
it draws with what is plausible for the plants at hand. A fit is checked against its data the same way, with stems
drawn from the fitted model ([Simulating stems](simulation.md#Checking-a-fit-against-its-data)).

**Code.** `PhyllotaxisPrior`, `TorsionPrior`, `default_torsion_prior`, `η_prior`, `torsion_coordinate`;
`simulate_stems(prior; x, torsion, outlier, plants, organs)` (its result holds the parameters drawn, `θ`);
`divergence_angles`, `overtaking_profile`.
