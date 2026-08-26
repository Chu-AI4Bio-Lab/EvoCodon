# ReST codon harmonization

ReST treats codon harmonization as preservation of a source-species `%MinMax` rhythm in a target host. The package exposes CFU lookup, centered `%MinMax` construction, MSE, PCC, normalized DTW, profile similarity and profile overlap.

`ReSTHarmonizer` accepts a `ReSTOptimizer` that proposes synonymous candidate CDSs and evaluates them against the target rhythm. This interface can wrap local search algorithms or hosted optimization workflows.
