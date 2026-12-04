# Fitting the two models, and the ensemble that stands in for a profile likelihood.
#
# The companion repository establishes its results with profile likelihood: fix one parameter, let the
# rest compensate, and see how much worse the fit becomes. That does not transfer here. The object of
# interest is not a parameter but a *function*, and the twenty-five weights that encode it are
# individually meaningless — profiling weight seventeen would answer nothing anyone asked.
#
# What transfers is the idea underneath. Ask whether the data distinguishes between things it might have
# distinguished. So: fit the same network from many different random initialisations, keep every fit that
# describes the data acceptably well, and look at the functions they learned. Where those functions agree,
# the data determined the answer. Where they fan apart while fitting the observations equally well, the
# fitted function came from the initialisation rather than from the subject's blood.
#
# This is cruder than a profile likelihood and it does not come with a confidence level. It is also the
# honest version of what practitioners actually do when they train a neural network once and present the
# result, which is to say it is the same procedure with the ensemble left visible.

"""
    PENALTY

Loss returned when the solver fails to reach the last requested time.

A diverging trajectory is a bad parameter set rather than a crash, so it gets a bad score and the
optimiser moves away. The value is finite rather than `Inf` because an infinite loss propagates `NaN`
derivatives into the optimiser and stalls it permanently.
"""
const PENALTY = 1.0e6

"""
    sum_of_squares(predicted, observed) -> Float64

Unweighted least squares. Theophylline assay error is roughly constant over this concentration range, so
an ordinary squared residual is the right one; an assay with proportional error would want the residuals
on the log scale and would produce different fits.
"""
sum_of_squares(predicted, observed) = sum(abs2, observed .- predicted)

"""
    baseline_ssr(times, observed) -> Float64

The part of any residual sum of squares that no parameter can touch.

An oral model predicts a concentration of exactly zero at t = 0, for every parameter set, because the
drug has not been absorbed yet. Several subjects nonetheless record a positive concentration there, and
those points are kept (see `data.jl` for why). The consequence is arithmetic rather than philosophical:
a subject with 0.74 mg/L at t = 0 contributes 0.74^2 = 0.5476 to the loss of *every* model ever fitted
to them, and no optimiser can reduce it.

That matters more than it sounds. Subject 1's best universal differential equation reaches a total SSR
of 0.574, of which 0.5476 is this floor — leaving **0.026 across the ten post-dose observations.** The
headline "the UDE fits seven times better than the mechanistic model" is computed on totals and badly
understates what is happening: on the part the optimiser can actually change, the reduction is 142-fold,
and a residual that small over ten points is interpolation rather than fitting.

It also matters for selecting an ensemble. Keeping fits within a factor of two of the best *total* SSR
sounds strict and is not: it admits a post-dose SSR of 0.600 against the best fit's 0.026, twenty-three
times as much error in the only part that varies.
"""
function baseline_ssr(times, observed)
    times = collect(times)
    observed = collect(observed)
    return sum(abs2, observed[times .== 0])
end

"""
    post_dose_ssr(total, times, observed) -> Float64

The residual sum of squares with the unfittable baseline removed. This is the quantity to compare models
on, and the quantity to filter an ensemble on.
"""
post_dose_ssr(total, times, observed) = total - baseline_ssr(times, observed)

"""
    mechanistic_loss(p, dose, times, observed)
"""
function mechanistic_loss(p, dose, times, observed)
    predicted = mechanistic_solve(p, dose, times)
    length(predicted) == length(observed) || return convert(eltype(p), PENALTY)
    return sum_of_squares(predicted, observed)
end

"""
    ude_loss(p, dose, times, observed, network, state)
"""
function ude_loss(p, dose, times, observed, network, state)
    predicted = ude_solve(p, dose, times, network, state)
    length(predicted) == length(observed) || return convert(eltype(p), PENALTY)
    return sum_of_squares(predicted, observed)
end

"""
    initial_mechanistic_guess(dose, times, observed) -> ComponentArray

A starting point read off the observed curve rather than hard-coded: absorption rate from the time of
the peak, volume from its height, clearance from the terminal slope.

Crude, but it puts every subject in the right basin, and a bad start in a three-parameter model converges
somewhere plausible and wrong.
"""
function initial_mechanistic_guess(dose, times, observed)
    peak_index = argmax(observed)
    peak_time = max(times[peak_index], 0.25)
    cmax = max(maximum(observed), 1e-6)

    ka = max(1 / peak_time, 0.1)
    volume = dose / cmax
    late = times .> maximum(times) / 2
    ke = if count(late) >= 2 && all(observed[late] .> 0)
        # A straight line through the log concentrations of the late samples; its slope is -ke.
        x, y = times[late], log.(observed[late])
        slope = (Statistics.mean(x .* y) - Statistics.mean(x) * Statistics.mean(y)) /
                (Statistics.mean(x .^ 2) - Statistics.mean(x)^2)
        max(-slope, 1e-3)
    else
        0.1
    end
    return CA.ComponentArray(logka = log(ka), logCL = log(ke * volume), logV = log(volume))
end

"""
    fit_mechanistic(dose, times, observed) -> NamedTuple

Least-squares fit of the classical three-parameter model.

Returns the fitted parameters alongside the loss, as a named tuple — Julia's lightweight record type,
accessed by field (`result.loss`) and costing nothing at runtime.
"""
function fit_mechanistic(dose, times, observed)
    start = initial_mechanistic_guess(dose, times, observed)
    objective = OPT.OptimizationFunction((x, _) -> mechanistic_loss(x, dose, times, observed),
                                         OPT.AutoForwardDiff())
    problem = OPT.OptimizationProblem(objective, start)
    solution = OPT.solve(problem, OptimJL.BFGS(); maxiters = 500)
    p = solution.u
    total = mechanistic_loss(p, dose, times, observed)
    return (parameters = p, loss = total,
            post_dose_loss = post_dose_ssr(total, times, observed),
            ka = exp(p.logka), CL = exp(p.logCL), V = exp(p.logV))
end

"""
    fit_ude(dose, times, observed; seed, hidden, adam_iters, polish) -> NamedTuple

Fit the universal differential equation: the network's weights and the two retained mechanistic
parameters, all at once.

Three stages, which is the standard recipe for this kind of problem and not a sign that something is
wrong. Adam at a large step size explores; Adam at a small step size settles; BFGS, which uses curvature,
converges the last few digits that a first-order method approaches only slowly. Starting with BFGS
instead tends to find the nearest local minimum to the initialisation and stop there.

Automatic differentiation is forward mode here. Reverse-mode adjoints are the usual choice for neural
differential equations and are dramatically faster — on a model with thousands of parameters. This one
has twenty-seven, where forward mode costs a handful of extra solves of a two-state ODE and is the most
robust path through the solver. Choosing the faster method would be optimising the part that is already
free.
"""
function fit_ude(dose, times, observed;
                 seed::Integer = 1, hidden::Integer = 8,
                 adam_iters::Integer = 500, polish::Bool = true)
    network, nn_parameters, state = build_network(hidden = hidden,
                                                  rng = StableRNGs.StableRNG(seed))
    mechanistic = initial_mechanistic_guess(dose, times, observed)
    start = CA.ComponentArray(nn = nn_parameters,
                              logka = mechanistic.logka, logV = mechanistic.logV)

    objective = OPT.OptimizationFunction(
        (x, _) -> ude_loss(x, dose, times, observed, network, state), OPT.AutoForwardDiff())

    current = start
    for rate in (0.05, 0.01)
        problem = OPT.OptimizationProblem(objective, current)
        current = OPT.solve(problem, OPO.Adam(rate); maxiters = adam_iters).u
    end
    if polish
        problem = OPT.OptimizationProblem(objective, current)
        current = OPT.solve(problem, OptimJL.BFGS(); maxiters = 200).u
    end

    total = ude_loss(current, dose, times, observed, network, state)
    return (parameters = current, network = network, state = state, seed = seed,
            loss = total, post_dose_loss = post_dose_ssr(total, times, observed),
            ka = exp(current.logka), V = exp(current.logV))
end

"""
    clearance_curve(fit, concentrations) -> Vector

The learned clearance function evaluated across a grid of concentrations — the actual output of the
exercise, separated from the trajectory it was fitted through.
"""
function clearance_curve(fit, concentrations)
    return [clearance(fit.network, fit.parameters.nn, fit.state, c) for c in concentrations]
end

"""
    ensemble_fit(dose, times, observed; replicates, hidden, kwargs...) -> Vector of fits

The same model fitted from `replicates` different random initialisations.

Julia note: `kwargs...` collects any further keyword arguments and `; kwargs...` splats them back into
the inner call, so options like `adam_iters` pass straight through without being listed twice.
"""
function ensemble_fit(dose, times, observed; replicates::Integer = 20, hidden::Integer = 8, kwargs...)
    return [fit_ude(dose, times, observed; seed = seed, hidden = hidden, kwargs...)
            for seed in 1:replicates]
end

"""
    acceptable(fits; factor = 2.0) -> Vector of fits

Keep the fits that describe the data about as well as the best one does.

A fit that is ten times worse has not found a different equally good explanation, it has failed, and
including it would overstate the spread.

The comparison is on `post_dose_loss`, not the total. Every fit to a subject carries the same unfittable
baseline residual (see `baseline_ssr`), and for subject 1 that floor is 0.5476 against a best total of
0.574 — so a factor of two on the total is a factor of twenty-three on the part that actually varies.
Filtering on the total would admit fits that are nowhere near equally good and call the resulting spread
agreement. The threshold is deliberately generous and deliberately crude:
unlike the F-based threshold in the companion repository there is no sampling theory behind it, because
the number of effective parameters in a regularised-by-early-stopping neural network is not a number
anyone can write down honestly.
"""
function acceptable(fits; factor::Real = 2.0)
    best = minimum(fit.post_dose_loss for fit in fits)
    return [fit for fit in fits if fit.post_dose_loss <= best * factor]
end

"""
    clearance_spread(fits, concentrations) -> NamedTuple of vectors

At each concentration: the median learned clearance across the ensemble, and the range it spans.

The width of that range, read against where the data actually sat, is the result this package exists to
produce.
"""
function clearance_spread(fits, concentrations)
    curves = [clearance_curve(fit, concentrations) for fit in fits]
    # `stack` builds a matrix from a vector of equal-length vectors; each column is one ensemble member,
    # so reducing along dimension 2 summarises across members at a fixed concentration.
    matrix = stack(curves)
    return (median = [Statistics.median(row) for row in eachrow(matrix)],
            low = [minimum(row) for row in eachrow(matrix)],
            high = [maximum(row) for row in eachrow(matrix)])
end
