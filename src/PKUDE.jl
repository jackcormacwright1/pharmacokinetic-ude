"""
    PKUDE

A universal differential equation for oral pharmacokinetics, and the question of whether eleven blood
samples can determine the function inside it.

The companion repository `pharmacokinetic-identifiability` asks which *parameters* a concentration-time
curve determines, and finds that the answer is fewer than a fit reports. This asks the same question one
level up. Replace a term in the model with a neural network — keeping the rest of the physics — and the
network can represent a large family of functions. Can the data choose between them?

A `module` in Julia is a namespace. `export` lists the names a user gets by writing `using PKUDE`;
everything else stays reachable as `PKUDE.name`. Julia has no classes: the module holds plain functions,
and the types they act on are defined separately.
"""
module PKUDE

import CSV
import ComponentArrays as CA
import DataFrames as DF
import ForwardDiff            # not called directly; its presence enables OPT.AutoForwardDiff()
import Logging
import Lux
import Optimization as OPT
import OptimizationOptimJL as OptimJL
import OptimizationOptimisers as OPO
import OrdinaryDiffEq as ODE
import Random
import SciMLSensitivity       # not called directly; loading it registers the solver's AD rules
import StableRNGs
import Statistics

# Julia note: `import X as Y` binds the module under a short name without bringing its exported names
# into scope, so every call reads `ODE.solve` rather than a bare `solve`. With several packages that all
# export a `solve`, that explicitness is what keeps the code readable — and it is the convention the
# SciML documentation itself now follows.

export load_theophylline, subjects, subject_data, observed_range,
       build_network, clearance, mechanistic_solve, ude_solve, bateman,
       fit_mechanistic, fit_ude, ensemble_fit, acceptable,
       clearance_curve, clearance_spread

# `include` splices another file's text in at this point, as though it had been typed here. Julia has no
# per-file imports: the module's `import` statements above cover every included file.
include("data.jl")
include("models.jl")
include("fitting.jl")

end # module
