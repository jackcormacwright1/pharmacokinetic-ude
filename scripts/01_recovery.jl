# Can the universal differential equation recover a function we already know the answer to?
#
# Before asking what the network learns from real data, ask what it learns from data where the truth is
# known. Three cases, in increasing order of how much they resemble a real experiment:
#
#   1. The model is right and the data is perfect.  The network should return a flat line at CL.
#   2. The model is right and the data is noisy.    Realistic noise, correct physics.
#   3. The model is wrong and the data is real.     That is `02_ensemble.jl`.
#
# Case 2 is the control that matters, and it was added after the first run of case 3 produced something
# unexpected. On subject 1 the learned clearance swings 240-fold across the sampled concentrations,
# against a mechanistic estimate that is constant. Two explanations fit that: the network is absorbing
# noise, or it is absorbing the structure a one-compartment model misses on that subject. Case 2 holds
# the physics correct and the noise realistic, so whichever of the two it reproduces is the one doing
# the work.
#
# Julia note: a script run with `julia --project scripts/01_recovery.jl` executes top to bottom in
# module `Main`. There is no `if __name__ == "__main__"` guard to write.

using PKUDE
import CSV
import DataFrames as DF
import Printf: @printf
import StableRNGs
import Statistics

const RESULTS = joinpath(@__DIR__, "..", "results")
mkpath(RESULTS)

# The truth. These are typical theophylline values, close to what the companion repository fits.
const TRUE_KA, TRUE_CL, TRUE_V, DOSE = 1.5, 0.04, 0.45, 4.5
const TIMES = [0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.1, 7.03, 9.05, 12.12, 24.37]

# The residual standard deviation of the one-compartment fit to subject 1, which is what a real
# theophylline assay at this concentration range actually delivers.
const REALISTIC_NOISE = 0.73

truth = bateman(TRUE_KA, TRUE_CL, TRUE_V, DOSE, TIMES)
low, high = observed_range(truth)
grid = collect(range(0.0, high * 4, length = 200))
inside = (grid .>= low) .& (grid .<= high)

@printf("Mechanistic truth: ka = %.3f /h   CL = %.4f L/h/kg   V = %.3f L/kg\n", TRUE_KA, TRUE_CL, TRUE_V)
@printf("The trajectory visits %.2f to %.2f mg/L\n\n", low, high)

"""
    fold_range(values) -> Float64

How many times larger the largest value is than the smallest, over the concentrations the data visited.

This is the number to compare across cases. A clearance that is genuinely constant gives 1. The real
data gives 240. Anything in between says how much of that 240 the case in question accounts for.
"""
fold_range(values) = maximum(values) / max(minimum(values), 1e-12)

results = DF.DataFrame(case = String[], concentration = Float64[],
                       clearance = Float64[], truth = Float64[], inside_data = Bool[])

for (name, observed) in (
        ("noise-free", truth),
        ("realistic noise", truth .+ REALISTIC_NOISE .* randn(StableRNGs.StableRNG(42), length(TIMES))))

    println("=== $name ===")
    fit = fit_ude(DOSE, TIMES, observed; seed = 1, adam_iters = 500)
    learned = clearance_curve(fit, grid)

    @printf("  residual sum of squares %.4g\n", fit.loss)
    @printf("  retained parameters: ka = %.3f (true %.3f), V = %.3f (true %.3f)\n",
            fit.ka, TRUE_KA, fit.V, TRUE_V)
    @printf("  median relative error in the learned clearance, inside the sampled range: %5.1f%%\n",
            100 * Statistics.median(abs.(learned[inside] .- TRUE_CL) ./ TRUE_CL))
    # The headline comparison. The real data gives 240; a correctly specified model should give ~1.
    @printf("  fold-range of the learned clearance across the sampled range: %.1fx\n\n",
            fold_range(learned[inside]))

    append!(results, DF.DataFrame(case = name, concentration = grid, clearance = learned,
                                  truth = fill(TRUE_CL, length(grid)), inside_data = inside))
end

CSV.write(joinpath(RESULTS, "recovery.csv"), results)
println("wrote results/recovery.csv")
println()
println("For comparison, 02_ensemble.jl fits the same network to subject 1's real measurements,")
println("where the learned clearance ranges 240-fold across the same sampled span. Whichever case")
println("above approaches that number is the one explaining it.")
