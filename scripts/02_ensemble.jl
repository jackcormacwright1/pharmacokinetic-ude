# The real question: on real data, does the subject's blood determine the learned function?
#
# Fit the same universal differential equation to one subject's eleven samples from many different
# random initialisations. Keep the fits that describe the data about equally well. Then look at the
# functions they learned.
#
# Where those functions agree, the data chose the answer. Where they disagree while fitting the
# observations just as closely, the fitted function came from the initialisation — and a single run,
# reported on its own, would have presented one arbitrary member of that family as the discovered
# pharmacology.

using PKUDE
import CSV
import DataFrames as DF
import Printf: @printf
import Statistics

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

const SUBJECT = 1
const REPLICATES = 20

table = load_theophylline()
dose, times, observed = subject_data(table, SUBJECT)
low, high = observed_range(observed)

@printf("Subject %d: %d samples, dose %.2f mg/kg, concentrations %.2f-%.2f mg/L\n\n",
        SUBJECT, length(times), dose, low, high)

println("Mechanistic reference fit")
reference = fit_mechanistic(dose, times, observed)
@printf("  ka = %.3f /h   CL = %.4f L/h/kg   V = %.3f L/kg   SSR = %.3f\n\n",
        reference.ka, reference.CL, reference.V, reference.loss)

@printf("Fitting the UDE from %d random initialisations", REPLICATES)
println(" (this is the slow part)")
fits = ensemble_fit(dose, times, observed; replicates = REPLICATES, adam_iters = 400)
good = acceptable(fits; factor = 2.0)
losses = [f.loss for f in fits]
post = [f.post_dose_loss for f in fits]
floor_value = PKUDE.baseline_ssr(times, observed)

# Both totals, because the difference between them is most of the story. The baseline is the squared
# measurement at t = 0, which an oral model must predict as zero whatever its parameters, so no fit can
# reduce it and every comparison on totals is mostly comparing it.
@printf("  unfittable baseline (the t=0 measurement, %.2f mg/L squared): %.4f\n", 
        maximum(observed[times .== 0]), floor_value)
@printf("  total SSR     : best %.3f, median %.3f, worst %.3f\n",
        minimum(losses), Statistics.median(losses), maximum(losses))
@printf("  post-dose SSR : best %.4f, median %.4f, worst %.4f   <- the part the optimiser can change\n",
        minimum(post), Statistics.median(post), maximum(post))
@printf("  %d of %d fits are within a factor of two of the best POST-DOSE loss and are kept\n",
        length(good), length(fits))
@printf("  mechanistic model: total %.3f, post-dose %.4f\n", reference.loss, reference.post_dose_loss)
@printf("  reduction on the part that varies: %.0fx\n\n", reference.post_dose_loss / minimum(post))

# One row per ensemble member per concentration: the raw material for the figure, and for anyone who
# wants to check the summary rather than take it.
grid = collect(range(0.0, high * 4, length = 150))
rows = DF.DataFrame(seed = Int[], concentration = Float64[], clearance = Float64[], loss = Float64[])
for fit in good
    for (c, value) in zip(grid, clearance_curve(fit, grid))
        push!(rows, (fit.seed, c, value, fit.loss))
    end
end
CSV.write(joinpath(RESULTS, "ensemble_curves.csv"), rows)

spread = clearance_spread(good, grid)
summary = DF.DataFrame(concentration = grid, median = spread.median,
                       low = spread.low, high = spread.high,
                       inside_data = (grid .>= low) .& (grid .<= high),
                       mechanistic = fill(reference.CL, length(grid)))
CSV.write(joinpath(RESULTS, "ensemble_summary.csv"), summary)

# The headline number. How wide is the ensemble at a given concentration, relative to its own centre
# there — inside the range the samples visited, and outside it.
relative(mask) = Statistics.median((spread.high[mask] .- spread.low[mask]) ./
                                   max.(spread.median[mask], 1e-9))
inside = (grid .>= low) .& (grid .<= high)
beyond = grid .> high

@printf("ensemble spread inside the sampled range  (%.1f-%.1f mg/L): %.2fx its own median\n",
        low, high, relative(inside))
@printf("ensemble spread beyond it                 (%.1f-%.1f mg/L): %.2fx\n",
        high, high * 4, relative(beyond))
@printf("\nratio: the learned function is %.1f times less determined outside the data than inside it\n",
        relative(beyond) / max(relative(inside), 1e-9))

println("\nwrote results/ensemble_curves.csv and results/ensemble_summary.csv")
