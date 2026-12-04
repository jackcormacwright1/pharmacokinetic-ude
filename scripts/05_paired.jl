# How much parameter error does freeing the clearance function add, beyond what noise already causes?
#
# `01_recovery.jl` shows that with realistic noise the UDE's retained mechanistic parameters come back
# badly wrong — ka out by a factor of two, V by nearly as much. That is a counterexample to the claim
# that retaining mechanistic terms protects their interpretation, and it is only a counterexample. It
# rests on one noise draw and one network initialisation, and it compares the UDE against the truth,
# which leaves the obvious question unanswered: **eleven noisy points would have damaged the mechanistic
# fit too. How much of the error is the noise, and how much is the network?**
#
# Answering that needs the matched comparison. For each of many noise draws, fit both models to the
# *same* data and compare their errors in the same parameters. The pairing is what makes it a fair
# question: both fits see identical observations, so the difference between them is attributable to the
# model rather than to the luck of the draw.
#
# A note on the flip-flop. The mechanistic model has an exact mirror solution — exchange the absorption
# and elimination rates, rescale the volume, and the predicted curve is unchanged — so an unconstrained
# fit can land on either branch and a naive error calculation would record a perfectly good fit as a
# catastrophe. The mechanistic fits are therefore put on the canonical branch before comparison. The UDE
# has no analogous mirror, because its elimination term is not a scalar rate, so its fits are compared as
# they come. That asymmetry favours the mechanistic model slightly and is stated rather than hidden.

using PKUDE
import CSV
import DataFrames as DF
import Printf: @printf
import StableRNGs
import Statistics

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

const TRUE_KA, TRUE_CL, TRUE_V, DOSE = 1.5, 0.04, 0.45, 4.5
const TIMES = [0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.1, 7.03, 9.05, 12.12, 24.37]
const NOISE = 0.73               # the residual scale of a real one-compartment fit, not pure assay error
const DRAWS = 30

truth = bateman(TRUE_KA, TRUE_CL, TRUE_V, DOSE, TIMES)
low, high = observed_range(truth)
grid = collect(range(max(low, 0.1), high, length = 60))

"""
    canonical(ka, cl, volume) -> (ka, cl, volume)

Put a one-compartment fit on the absorption-faster-than-elimination branch.

Of the two parameter sets that predict the identical curve, one has ka > ke and the other ka < ke. The
convention takes the first, because for most oral drugs absorption really is faster than clearance and
the alternative implies a volume of distribution smaller than the blood the drug is dissolved in.
Clearance is invariant under the exchange, which is why only ka and V move.
"""
function canonical(ka, cl, volume)
    ke = cl / volume
    return ka > ke ? (ka, cl, volume) : (ke, cl, volume * ke / ka)
end

"""Error in a positive quantity, as a factor rather than a difference: 1.0 is exact."""
fold_error(estimate, actual) = max(estimate / actual, actual / estimate)

rows = DF.DataFrame(draw = Int[], model = String[], ka = Float64[], V = Float64[],
                    ka_fold_error = Float64[], V_fold_error = Float64[],
                    post_dose_ssr = Float64[], clearance_fold_range = Float64[])

@printf("Fitting both models to %d matched noisy datasets (noise scale %.2f mg/L)\n\n", DRAWS, NOISE)

for draw in 1:DRAWS
    rng = StableRNGs.StableRNG(1000 + draw)
    observed = truth .+ NOISE .* randn(rng, length(TIMES))

    mech = fit_mechanistic(DOSE, TIMES, observed)
    ka_m, _, v_m = canonical(mech.ka, mech.CL, mech.V)
    push!(rows, (draw, "mechanistic", ka_m, v_m,
                 fold_error(ka_m, TRUE_KA), fold_error(v_m, TRUE_V),
                 mech.post_dose_loss, 1.0))

    ude = fit_ude(DOSE, TIMES, observed; seed = draw, adam_iters = 400)
    learned = clearance_curve(ude, grid)
    push!(rows, (draw, "UDE", ude.ka, ude.V,
                 fold_error(ude.ka, TRUE_KA), fold_error(ude.V, TRUE_V),
                 ude.post_dose_loss, maximum(learned) / max(minimum(learned), 1e-12)))

    draw % 5 == 0 && @printf("  %d/%d\n", draw, DRAWS)
end

CSV.write(joinpath(RESULTS, "paired.csv"), rows)
println()

mechanistic = rows[rows.model .== "mechanistic", :]
ude = rows[rows.model .== "UDE", :]

println("=" ^ 72)
@printf("%-14s %14s %14s %16s\n", "", "ka fold error", "V fold error", "post-dose SSR")
println("-" ^ 72)
for (name, subset) in (("mechanistic", mechanistic), ("UDE", ude))
    @printf("%-14s %10.2fx %14.2fx %16.4f   (medians)\n", name,
            Statistics.median(subset.ka_fold_error), Statistics.median(subset.V_fold_error),
            Statistics.median(subset.post_dose_ssr))
end
println("-" ^ 72)

# The paired statistic. Comparing medians across models would ignore that both fits saw the same data;
# the per-draw ratio does not, and it is what the question actually asks.
ka_ratio = ude.ka_fold_error ./ mechanistic.ka_fold_error
v_ratio = ude.V_fold_error ./ mechanistic.V_fold_error
@printf("\npaired, per noise draw — how much worse is the UDE on the SAME data:\n")
@printf("    ka: median %.2fx worse, UDE worse in %d of %d draws\n",
        Statistics.median(ka_ratio), count(>(1), ka_ratio), DRAWS)
@printf("    V : median %.2fx worse, UDE worse in %d of %d draws\n",
        Statistics.median(v_ratio), count(>(1), v_ratio), DRAWS)

@printf("\nlearned clearance fold-range across the sampled concentrations (UDE):\n")
@printf("    median %.1fx, worst %.1fx — the truth is a constant, so 1.0x is correct\n",
        Statistics.median(ude.clearance_fold_range), maximum(ude.clearance_fold_range))

println("""

The mechanistic row is the baseline that was missing. Whatever the UDE's parameter errors are, the
question is how much of them eleven noisy observations would have produced anyway — and the paired
ratios answer it on identical data, draw by draw.
""")
println("wrote results/paired.csv")
