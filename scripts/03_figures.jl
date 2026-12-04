# Two figures, drawn from the CSVs the previous scripts wrote.
#
# Kept separate from the analysis on purpose: plotting pulls in by far the heaviest dependency here, and
# a failure to draw a picture should not cost anyone the numbers. Run 01 and 02 first.

import CSV
import DataFrames as DF
import Plots

const ROOT = joinpath(@__DIR__, "..")
const RESULTS = joinpath(ROOT, "results")
const FIGURES = joinpath(ROOT, "figures")
mkpath(FIGURES)

Plots.default(fontfamily = "Helvetica", framestyle = :axes, grid = false,
              legendfontsize = 8, guidefontsize = 9, titlefontsize = 10, dpi = 160)

# Hex strings rather than `RGB(...)`: that constructor lives in Colors.jl, which Plots depends on but
# does not re-export into a script's namespace, so naming it there is an UndefVarError. A hex string is
# understood by Plots directly and needs nothing imported. The values match the Python companion repos.
const TRUTH_COLOUR = :black
const CASE_COLOURS = ["#2b6cb0", "#c05621"]     # noise-free, realistic noise
const LEARNED_COLOUR = "#c05621"
const BAND_COLOUR = "#2b6cb0"
const INK = "#1a202c"

# --- figure 1: recovery against a known truth ---------------------------------------------------

recovery = CSV.read(joinpath(RESULTS, "recovery.csv"), DF.DataFrame)
cases = unique(recovery.case)
sampled = recovery[recovery.inside_data, :]
true_cl = first(recovery.truth)

# Log scale, for the same reason as figure 2 below: the noisy case spans several orders of magnitude,
# and on a linear axis it simply leaves the top of the frame, which hides how far it goes.
plot1 = Plots.plot(xlabel = "concentration (mg/L)", ylabel = "clearance (L/h/kg, log scale)",
                   yscale = :log10, title = "Recovering a clearance we already know",
                   legend = :outerbottom)
# The band first, so the lines draw over it.
Plots.vspan!(plot1, [minimum(sampled.concentration), maximum(sampled.concentration)],
             color = BAND_COLOUR, alpha = 0.12, label = "range the samples visited")
first_case = recovery[recovery.case .== first(cases), :]
Plots.plot!(plot1, first_case.concentration, fill(true_cl, size(first_case, 1)),
            color = TRUTH_COLOUR, linestyle = :dash, linewidth = 1.5, label = "true clearance")
for (index, name) in enumerate(cases)
    subset = recovery[recovery.case .== name, :]
    Plots.plot!(plot1, subset.concentration, max.(subset.clearance, 1e-6),
                color = CASE_COLOURS[mod1(index, length(CASE_COLOURS))], linewidth = 2, label = name)
end
# A window around the truth: wide enough to show the drift, tight enough that the flat case still
# reads as flat rather than as a line squashed against the axis.
Plots.ylims!(plot1, 1e-4, 10.0)      # the same window as figure 2, so the two compare directly
Plots.savefig(plot1, joinpath(FIGURES, "fig1_recovery.png"))

# --- figure 2: the ensemble on real data --------------------------------------------------------

curves = CSV.read(joinpath(RESULTS, "ensemble_curves.csv"), DF.DataFrame)
summary = CSV.read(joinpath(RESULTS, "ensemble_summary.csv"), DF.DataFrame)
observed = summary[summary.inside_data, :]

# Log scale on clearance, because the learned function spans three orders of magnitude across the
# sampled range. On a linear axis everything below the mechanistic constant collapses onto the axis and
# the shape — which is the finding — disappears.
plot2 = Plots.plot(xlabel = "concentration (mg/L)", ylabel = "clearance (L/h/kg, log scale)",
                   yscale = :log10, legend = :outerbottom,
                   title = "Twenty fits that describe the data equally well")
Plots.vspan!(plot2, [minimum(observed.concentration), maximum(observed.concentration)],
             color = BAND_COLOUR, alpha = 0.12, label = "range the samples visited")
# Every ensemble member, faintly: the fan is the result, and summarising it away would hide it.
for (index, seed) in enumerate(unique(curves.seed))
    member = curves[curves.seed .== seed, :]
    Plots.plot!(plot2, member.concentration, max.(member.clearance, 1e-6),
                color = LEARNED_COLOUR, alpha = 0.3, linewidth = 1,
                label = index == 1 ? "individual fits (20)" : "")
end
Plots.plot!(plot2, summary.concentration, max.(summary.median, 1e-6),
            color = LEARNED_COLOUR, linewidth = 2.5, label = "ensemble median")
Plots.plot!(plot2, summary.concentration, summary.mechanistic,
            color = TRUTH_COLOUR, linestyle = :dash, linewidth = 2,
            label = "mechanistic fit (constant)")
Plots.ylims!(plot2, 1e-4, 10.0)
Plots.savefig(plot2, joinpath(FIGURES, "fig2_ensemble.png"))

# --- figure 3: the paired comparison, if 05 has been run -----------------------------------------
#
# The question this answers cannot be answered by either model alone: eleven noisy points damage any
# fit, so the UDE's parameter error only means something against what the mechanistic model suffered on
# the *same* data. A paired plot puts each draw at one point, with the diagonal as "no worse".

paired_path = joinpath(RESULTS, "paired.csv")
if isfile(paired_path)
    paired = CSV.read(paired_path, DF.DataFrame)
    mech = paired[paired.model .== "mechanistic", :]
    ude = paired[paired.model .== "UDE", :]

    plot3 = Plots.plot(xlabel = "mechanistic model: fold error on the same data",
                       ylabel = "UDE: fold error",
                       xscale = :log10, yscale = :log10, legend = :outerbottom,
                       title = "Same thirty noisy datasets, both models, paired by draw")
    # Both axes share one window, because the diagonal only means "equal error" if they do. A handful
    # of UDE fits are degenerate — errors of 1e4 and worse — and scaling to them pushes the other
    # fifty-odd points into a corner where the comparison is unreadable. The window covers the bulk and
    # the count beyond it is stated, which is the same treatment the README gives the clearance
    # fold-range: a distribution rather than a worst case.
    limit = 20.0
    beyond = count(>(limit), vcat(ude.ka_fold_error, ude.V_fold_error))
    Plots.plot!(plot3, [1.0, limit], [1.0, limit], color = TRUTH_COLOUR, linestyle = :dash,
                linewidth = 1.5, label = "equal error (below this line the UDE is better)")
    Plots.scatter!(plot3, mech.ka_fold_error, ude.ka_fold_error,
                   color = CASE_COLOURS[1], markerstrokewidth = 0, markersize = 5, label = "ka")
    Plots.scatter!(plot3, mech.V_fold_error, ude.V_fold_error,
                   color = CASE_COLOURS[2], markerstrokewidth = 0, markersize = 5, label = "V")
    Plots.xlims!(plot3, 0.95, limit)
    Plots.ylims!(plot3, 0.95, limit)
    if beyond > 0
        Plots.annotate!(plot3, 1.6, limit * 0.55,
                        Plots.text("$beyond of 60 points lie above this window,\nall of them UDE fits",
                                   8, :left, INK))
    end
    Plots.savefig(plot3, joinpath(FIGURES, "fig3_paired.png"))
    println("wrote figures/fig1_recovery.png, fig2_ensemble.png and fig3_paired.png")
else
    println("wrote figures/fig1_recovery.png and figures/fig2_ensemble.png")
    println("(run scripts/05_paired.jl for figure 3)")
end
