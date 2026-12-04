# Structural identifiability, done symbolically rather than by hand.
#
# The companion repository `pharmacokinetic-identifiability` derives with algebra, then confirms
# numerically, that the one-compartment oral model is *structurally* non-identifiable: exchanging the
# absorption and elimination rates and rescaling the volume produces a parameter set predicting the
# identical curve, to 5e-15 mg/L, for every one of the twelve subjects. Clearance survives the exchange
# unchanged; `ka` and `V` do not.
#
# A derivation done by hand is a claim. This checks it with a computer algebra system that knows nothing
# about the hand derivation, has no access to the data, and answers from the structure of the equations
# alone.
#
# `assess_identifiability` returns one of three verdicts per parameter:
#
#   :globally          one value fits the observed output. A measurement, in principle.
#   :locally           finitely many values fit, and no experiment of this design can choose between
#                      them. A fit returns whichever its starting point was nearest.
#   :nonidentifiable   a continuum of values fits. The fitted number came from the optimiser.
#
# **The prediction being tested.** If the hand derivation is right, the one-compartment model returns
# `CL => :globally` with `ka` and `V` merely `:locally` — two solutions, the real one and its mirror.
# Anything else means the hand derivation is wrong, and so is the companion repository's fourth finding.
#
# For the two-compartment model the prediction is looser. Fitted to noise-free data generated with
# ka = 1.5, it returns ka = 1.896 with the same three eigenvalues and an identical curve, which looks
# like the same exchange generalised — absorption swapping with one of the disposition rates. If so,
# several of its parameters should come back `:locally` rather than `:globally`.
#
# Note what this adds that no amount of data could. A numerical result says this experiment did not
# determine the parameter. A symbolic one says no experiment of this design ever could.
#
# Slow: structural identifiability is a Gröbner basis computation and the three-state model is the
# expensive one. Minutes, not seconds.
#
# Julia note: `using` rather than `import ... as`, unlike the rest of this repository. `@ODEmodel` is a
# macro whose body names the package's own internals, and every documented example calls it unqualified;
# this is not the place to be clever about namespaces.

using StructuralIdentifiability
import Printf: @printf

"""
    report(name, model)

Run the analysis and print the verdict for each parameter, grouped so the answer is legible.
"""
function report(name::String, model; known = nothing)
    println("=" ^ 72)
    println(name)
    println("=" ^ 72)

    elapsed = @elapsed result = known === nothing ?
        assess_identifiability(model) :
        assess_identifiability(model, known_ic = known)
    @printf("  computed in %.1fs\n\n", elapsed)

    labels = (globally = "globally identifiable  (one value fits)",
              locally = "locally identifiable   (finitely many fit; a fit picks one)",
              nonidentifiable = "non-identifiable       (a continuum fits)")

    for verdict in (:globally, :locally, :nonidentifiable)
        matching = sort([string(key) for (key, value) in result if value == verdict])
        isempty(matching) && continue
        println("  ", getproperty(labels, verdict))
        for item in matching
            println("      ", item)
        end
        println()
    end
    return result
end

# --- one compartment, oral -----------------------------------------------------------------------
#
#   gut'      = -ka · gut
#   central'  =  ka · gut − (CL/V) · central
#   y         =  central / V
#
# The observation is a concentration, which is why the output divides by V. That division is what ties
# the volume to anything observable at all, and it is also what the flip-flop exploits.

one_compartment = @ODEmodel(
    gut'(t) = -ka * gut(t),
    central'(t) = ka * gut(t) - (CL / V) * central(t),
    y(t) = central(t) / V
)

# Two questions, not one, and the difference between them turns out to matter more than either.
#
# By default the analysis treats every initial condition as an unknown to be estimated alongside the
# parameters. For this model that means the dose is unknown — and an unknown dose is fatal, because
# multiplying the dose and the volume by the same factor leaves the observed concentration exactly
# unchanged. Nothing downstream of that scaling can be pinned down.
#
# The actual experiment fixes the entire initial state, not just part of it. Subject 1 swallowed
# 4.02 mg/kg, which is recorded, **and** had no theophylline in the blood beforehand. The Bateman
# function in the companion repository encodes both: the dose D appears in the numerator and the blood
# compartment starts empty. `known_ic` has to say both, and it takes two corrections to get here.
#
# The first run of this script declared nothing known and found almost nothing identifiable — an
# unknown dose alone sinks it, since scaling dose and volume together leaves the concentration
# unchanged. The second declared the dose known and still returned CL as only locally identifiable,
# because the blood compartment's starting value was left free, which adds a second exponential with a
# free amplitude to the observable curve.
#
# The lesson generalises past this model: a structural identifiability verdict is a statement about the
# experiment you described, and it is easy to describe an experiment as less informative than the one
# that was actually run. Under-declare what is known and the method reports a pessimism that belongs to
# the description rather than to the science.

report("ONE COMPARTMENT - generic initial conditions", one_compartment)
report("ONE COMPARTMENT - the experiment's initial state", one_compartment, known = [gut, central])


# --- two compartments, oral ----------------------------------------------------------------------
#
# The same model with a peripheral compartment exchanging with the central one at clearance Q.

two_compartment = @ODEmodel(
    gut'(t) = -ka * gut(t),
    central'(t) = ka * gut(t) - (CL / V1) * central(t) - (Q / V1) * central(t) + (Q / V2) * peri(t),
    peri'(t) = (Q / V1) * central(t) - (Q / V2) * peri(t),
    y(t) = central(t) / V1
)

report("TWO COMPARTMENTS - generic initial conditions", two_compartment)
report("TWO COMPARTMENTS - the experiment's initial state", two_compartment,
       known = [gut, central, peri])

# --- why the symbolic verdict and the hand derivation disagree ---------------------------------
#
# With the experiment's initial state declared, the analysis above returns every parameter as globally
# identifiable. The companion repository derives the opposite for the one-compartment model, and
# confirms it numerically: exchanging the rates and rescaling the volume reproduces the observed curve
# to 5e-15 mg/L on all twelve subjects.
#
# Both are right, and the reason is worth more than either result.
#
# `known_ic` means the initial conditions are known *generic* values, and structural identifiability is
# a generic property — it asks whether identifiability holds for almost all parameter values, ignoring
# sets of measure zero. The flip-flop lives on exactly such a set. It requires the blood compartment to
# start at precisely zero, and it collapses the instant that value is anything else. A generic analysis
# is therefore correct to call the model identifiable, and correct in a way that is useless here,
# because `central(0) = 0` is not an exotic corner of parameter space. It is every oral dosing study
# ever run: the drug is not in the blood before it is swallowed.
#
# The arithmetic below makes the point concrete rather than taking it on trust.

println("=" ^ 72)
println("WHY THE SYMBOLIC AND NUMERICAL ANSWERS DISAGREE")
println("=" ^ 72)

let dose = 4.02, ka = 1.7774, cl = 0.01992, volume = 0.3693
    ke = cl / volume
    # The mirror solution: exchange the rates, rescale the volume, leave clearance alone.
    ka_mirror, volume_mirror = ke, volume * ke / ka
    ke_mirror = cl / volume_mirror
    times = range(0.01, 25.0, length = 400)

    concentration(a, e, v, start) =
        @. dose * a / (v * (a - e)) * (exp(-e * times) - exp(-a * times)) + start * exp(-e * times) / v

    println("  subject 1's fit, against its flip-flop mirror, for different starting blood levels:\n")
    for start in (0.0, 1e-6, 0.01, 0.5)
        gap = maximum(abs.(concentration(ka, ke, volume, start) .-
                           concentration(ka_mirror, ke_mirror, volume_mirror, start)))
        @printf("      blood starts at %-8s  largest difference %.3e mg/L\n", start, gap)
    end
    println("""
      At exactly zero the two parameter sets are indistinguishable to floating point. At one part in
      a million they are already ten orders of magnitude apart. The non-identifiability is real and
      it is confined to a single point — the point every oral study is conducted at.
""")
end

println("=" ^ 72)
println("""
Reading this.

The two cases ask different questions, and the gap between them is the finding. With the dose unknown,
scaling the dose and the volume together leaves the observed concentration identical, so almost nothing
survives. With the dose known — which it is, in any real study — that freedom is gone and what remains
undetermined is a property of the model rather than of the bookkeeping.

`:locally` means finitely many parameter sets produce the identical output. A fit returns whichever its
starting point was nearest, and the confidence interval printed beside it describes only that branch.
The companion repository finds this numerically for the one-compartment model: the mirror solution
agrees to 5e-15 mg/L on all twelve subjects, and one subject's unconstrained fit landed on the branch
whose volume of distribution is below plasma volume.

Anything `:globally` is determined despite that — identifiable even though the parameters it is built
from may not be.

These verdicts come from the equations alone: no data, no optimiser, no starting point. They say what no
experiment of this design could ever resolve, as distinct from what this particular experiment happened
not to.
""")
