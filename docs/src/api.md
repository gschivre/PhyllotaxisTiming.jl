# API

The exported names, by source file. The building blocks that are needed for an analysis (the banded
permanents, the numerical tools, the internals of the likelihood) are not exported; they are listed at the end, by
their qualified names (declared `public` on Julia ≥ 1.11).

```@docs
PhyllotaxisTiming
```

## Propensity model

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["PropensityModel.jl", "PropensityPriors.jl", "Fitting.jl"]
Private = false
```

## Simulation

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["Simulation.jl"]
Private = false
```

## Angle likelihood, decoding and order posterior

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["AngleLikelihood.jl", "Decoding.jl"]
Private = false
```

## Breaks of the spiral

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["Breaks.jl"]
Private = false
```

## Stem twist

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["Torsion.jl"]
Private = false
```

## Commitment timing

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["CommitmentTiming.jl"]
Private = false
```

## Plastochron

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["Plastochron.jl"]
Private = false
```

## Numerical tools

```@autodocs
Modules = [PhyllotaxisTiming]
Pages = ["Common.jl"]
Private = false
```

## Internals (not exported)

The banded permanents:

```@docs
PhyllotaxisTiming.Permanents
PhyllotaxisTiming.Permanents.PermutationGraph
PhyllotaxisTiming.Permanents.PermanentWorkspace
PhyllotaxisTiming.Permanents.toeplitz_weights!
PhyllotaxisTiming.Permanents.prefix_logperms!
PhyllotaxisTiming.Permanents.forward!
PhyllotaxisTiming.Permanents.forward_linear!
PhyllotaxisTiming.Permanents.backward!
PhyllotaxisTiming.Permanents.sample_permutation!
PhyllotaxisTiming.Permanents.map_permutation
PhyllotaxisTiming.Permanents.logprob_permutation
PhyllotaxisTiming.Permanents.cycle_lengths
```

The likelihood of one stem, the derivatives behind `fit_map`, and the twist quadrature:

```@docs
PhyllotaxisTiming.stem_loglik!
PhyllotaxisTiming.angle_vgh
PhyllotaxisTiming.twist_vgh
PhyllotaxisTiming.GradientCache
PhyllotaxisTiming.stem_nodes
PhyllotaxisTiming.scan_rate
PhyllotaxisTiming.golden_section_max
PhyllotaxisTiming.newton_map
PhyllotaxisTiming.logbesseli
PhyllotaxisTiming.besseliratio
PhyllotaxisTiming.marginal_quantiles
```
