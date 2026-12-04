# Pharmacokinetic UDE

A universal differential equation for oral pharmacokinetics, written in Julia, asking whether eleven
blood samples can determine a function.

The companion repository [`pharmacokinetic-identifiability`](https://github.com/jackcormacwright1/pharmacokinetic-identifiability)
asks which *parameters* a concentration-time curve determines, and finds that adding a compartment the
data cannot support doesn't merely leave the new parameters undetermined — it widens the confidence
interval on the volume of distribution, the parameter you came for, by a median factor of 42.

This asks the same question one level up. Replace a term in the model with a neural network, keep the
rest of the physics, and the network can represent a large family of functions. **Can the data choose
between them?**

The answer is no, and the way it fails is worse than not choosing.

---

## The model

The standard one-compartment oral model, written so elimination is a clearance times a concentration:

```
dA_gut/dt = -ka · A_gut
dA_c/dt   =  ka · A_gut − CL · C          with C = A_c / V
```

The universal differential equation changes exactly one term:

```
dA_c/dt   =  ka · A_gut − clearance(C) · C
```

`clearance` is now a small neural network — 25 weights against 11 observations, which is the situation
on purpose. Everything else is retained: the absorption term, the mass balance, and two pieces of prior
knowledge built into the structure rather than left for the network to rediscover (elimination is never
negative, and is exactly zero when nothing is present). That retention is what makes this a *universal*
differential equation rather than a neural ODE. The known physics stays known.

Or so the framing goes. Testing that claim is most of what follows.

---

## What it finds

**1. Given correct physics and perfect data, the method works exactly.**
Fitted to noise-free data generated from the mechanistic model, where the true clearance function is a
horizontal line at CL, the network returns that line: **0.0% median error** across the sampled range,
fold-range **1.0×**, and the retained mechanistic parameters come back at `ka` = 1.500 against a true
1.500 and `V` = 0.450 against a true 0.450. Residual sum of squares 5.4e-12.

**2. Add realistic noise to the same correct model and it falls apart.**
Keeping the physics exactly right and adding σ = 0.73 mg/L — the residual scale of a real theophylline
fit — the learned clearance swings **1188-fold** across the sampled range, with a median error of
**835%**.

And the damage is not confined to the learned term. The retained mechanistic parameters, the ones a UDE
is supposed to keep interpretable, come back at `ka` = 3.011 against a true 1.500 and `V` = 0.254
against a true 0.450 — out by factors of 2.0 and 1.8. **A flexible term elsewhere in the model does not
leave the known physics alone.** It gives the fit somewhere else to put the error, and some of the error
goes into the parameters you were relying on.

**3. On real data the same thing happens, and twenty independent fits agree on it.**
Fitted to subject 1's eleven measurements from twenty random initialisations, every fit lands within a
factor of two of the best. The learned clearance they agree on:

| concentration | learned clearance |
|---|---|
| 1.1 mg/L | 1.07 |
| 5.1 mg/L | **0.0045** |
| 9.9 mg/L | 0.089 |

against a mechanistic estimate of 0.0199, constant. That is a 240-fold swing across a ten-fold
concentration range, dipping to a fifth of the mechanistic value in the middle. No pharmacology produces
that shape — saturable elimination gives a monotone decrease, not a dip.

**Twenty out of twenty agreeing is exactly the evidence that would normally be cited for trusting a
result.** It is not evidence of correctness. It means the optimiser reliably finds the same overfit.

**4. It is the noise, not missing physics.**
There were two candidate explanations for the shape in (3): the network is absorbing measurement noise,
or it is absorbing real structure that a one-compartment model misses — and subject 1 is exactly the
subject where the companion repository found a two-compartment model fitting 26% better.

Finding (2) settles it. Correct physics plus realistic noise produces a **1188-fold** swing, five times
larger than the 240-fold seen on real data. Noise alone is more than sufficient. The arithmetic agrees:
the UDE reaches SSR 0.574 where the one-compartment model gets 4.286 and the two-compartment model gets
3.164, so it is fitting **5.5 times better than the missing compartment can explain**. It is not
discovering physics. It is interpolating noise and labelling the result pharmacology.

**5. Outside the data it is unconstrained, as expected.**
The ensemble's spread is 1.57× its own median inside the sampled range and 11.09× beyond it — 7.1 times
less determined where no sample was taken. This was the finding the repository was built to demonstrate,
and it is the least interesting one here.

---

## Figures

| | |
|---|---|
| ![recovery](figures/fig1_recovery.png) | **The same model, the same truth, with and without noise.** Blue sits on the true clearance. Orange is the identical setup with the noise a real assay delivers. |
| ![ensemble](figures/fig2_ensemble.png) | **Twenty fits to subject 1's real data**, all within a factor of two of the best. They agree closely on a function that is not clearance, and fan out beyond the last sample. |

---

## What this does not show

- **Not that universal differential equations are a bad idea.** They work: finding (1) is a clean
  recovery of a known function. The claim is about what eleven noisy points can support, which is a
  statement about this experiment rather than about the method.
- **Not that a larger network would be worse or a smaller one better.** Network size was not varied.
  Twenty-five weights was chosen to be obviously more than eleven points can determine, and that is all
  the architecture is doing here.
- **Not a demonstration that regularisation would not help.** It probably would — a prior pulling the
  learned function toward a constant is exactly what this situation calls for, and a hierarchical fit
  across all twelve subjects would be better still. Neither is implemented. What is shown is the
  unregularised fit that a straightforward application of the method produces.
- **Not a claim about the real pharmacology of theophylline.** Its elimination is approximately linear
  at these concentrations, which is why the one-compartment model is the standard choice and why it is
  used here as the thing to recover.

---

## Running it

Julia 1.10 or later.

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'   # first time only; installs dependencies
julia --project -e 'using Pkg; Pkg.test()'          # 33 tests

julia --project scripts/01_recovery.jl              # known truth, with and without noise
julia --project scripts/02_ensemble.jl              # twenty fits to real data (slow)
julia --project scripts/03_figures.jl               # figures, from the CSVs the above wrote
julia --project scripts/04_identifiability.jl       # symbolic check of the mechanistic models
```

`--project` tells Julia to use this directory's `Project.toml` as the active environment rather than the
global one. The first `instantiate` resolves and downloads everything and takes several minutes;
afterwards startup is quick, though the first call into the solver in any session pays a compilation
cost that is characteristic of the SciML stack rather than of this code.

## Layout

```
src/
  PKUDE.jl          the module: imports, exports, and what it is for
  data.jl           the Theophylline data and its two quirks
  models.jl         mechanistic model, the UDE, and the scaling that makes it trainable
  fitting.jl        fitting both models, and the ensemble that stands in for a profile likelihood
scripts/            01 recovery, 02 ensemble, 03 figures, 04 symbolic identifiability
test/runtests.jl    33 tests: solver against algebra, fitting against known truth, and the claims above
```

### Symbolic identifiability of the mechanistic models

`scripts/04_identifiability.jl` takes the question to a computer algebra system.
[`StructuralIdentifiability.jl`](https://docs.sciml.ai/StructuralIdentifiability/dev/) answers from the
equations alone — no data, no optimiser, no starting point — and labels each parameter `:globally`
identifiable (one value fits the output), `:locally` (finitely many fit, and no experiment of this
design can choose between them) or `:nonidentifiable` (a continuum fits).

The distinction is the one worth having. A numerical result says *this experiment* failed to determine
a parameter. A symbolic one says *no experiment of this design ever could*.

The companion repository's flip-flop was derived by hand and then confirmed numerically, and a hand
derivation is a claim. The prediction: the one-compartment model should return `CL => :globally` with
`ka` and `V` merely `:locally` — the real solution and its mirror.

**The first run refuted it**, returning `ka => :locally` and everything else, `CL` included,
`:nonidentifiable`. The hand derivation was not what failed; the model specification was. By default the
analysis treats every initial condition as an unknown, which here means **the dose is unknown** — and an
unknown dose is fatal for a reason that has nothing to do with pharmacology, since multiplying the dose
and the volume by the same factor leaves the observed concentration exactly unchanged. `V` goes, and
`CL = ke·V` goes with it. The companion repository's derivation assumes a known dose throughout, writing
`D` explicitly into the Bateman function, so the two were answering different questions.

The tell was in the output: `gut(t)` and `central(t)` appear in the non-identifiable list, which is the
analysis reporting the initial conditions as unknowns.

The script now runs both cases, because the gap between them is a result in its own right: it prices
what knowing the dose buys you. With the dose known the restated prediction is the original one, since
the observable content of the curve is the *set* of two exponential rates plus one amplitude — the set
does not say which rate is absorption, which is the flip-flop, so `ka` and `V` should be `:locally`,
while `CL = ke·V` maps under the exchange to `ka·(V·ke/ka) = ke·V` and should be `:globally`.

**The dose-known run refuted it too**, though it moved a long way: `ka` and `V` came back `:locally` as
predicted, but `CL` was `:locally` rather than `:globally`. The reason is again in the output —
`central(0) => :locally`. Declaring the dose known left the *blood* compartment's starting value free,
and a free `central(0)` adds a second exponential with its own amplitude to the observable curve. That
extra freedom is what costs `CL` its global identifiability. The real experiment fixes both: subject 1
swallowed 4.02 mg/kg **and** had no theophylline in the blood beforehand, which is exactly what the
Bateman function encodes — `D` in the numerator, blood starting empty. The script now declares the
whole initial state.

Two wrong runs, both the same mistake: **under-declaring what the experiment fixes.** That is worth more
than the right answer will be, because it generalises. A structural identifiability verdict is a
statement about *the experiment you described*; describe it as less informative than the one actually
run and the method reports a pessimism belonging to your description rather than to the science — with
exactly the same authority as a real result, and no flag saying you forgot something.

It is the mirror image of the failure both repositories are about. There, numbers that are not
measurements get used as though they were. Here, a tool calls things unknowable that the experiment
knows perfectly well, because nobody told it.

**Final results pending** — they go here once the corrected specification has been run and read.

### Identifiability without a profile likelihood

The companion repository establishes its results by profiling: fix one parameter, let the rest
compensate, see how much worse the fit gets. That does not transfer. The object of interest here is a
*function*, and the twenty-five weights encoding it are individually meaningless — profiling weight
seventeen would answer nothing anyone asked.

What transfers is the idea underneath: **ask whether the data distinguishes between things it might have
distinguished.** Hence the ensemble. It is cruder than a profile likelihood and carries no confidence
level. It is also the honest version of what is usually done — train once, report the result — with the
other nineteen runs left visible.

### Three implementation choices worth flagging

**Forward-mode automatic differentiation, not an adjoint.** Reverse-mode adjoints are standard for
neural differential equations and dramatically faster — on a model with thousands of parameters. This
one has twenty-seven, where forward mode costs a handful of extra solves of a two-state ODE and is the
most robust path through the solver.

**Two fixed scale constants**, one on the network's input and one on its output. `tanh` saturates
outside roughly ±2, so raw concentrations of 0–11 mg/L would leave most of the input range in a flat
region with no gradient; and a freshly initialised network outputs `softplus(0) ≈ 0.69` against a true
clearance near 0.04, which starts the optimiser somewhere the drug vanishes instantly. Both are
conditioning rather than modelling — fixed, never fitted, and restricting nothing.

**A low solver step limit.** The optimiser explores log-parameter space freely, and some of what it
tries makes the system violently stiff. A non-stiff solver meeting such a system does not fail quickly;
it takes smaller and smaller steps until it reaches its iteration limit, and the default limit is
100,000. Those parameter sets are meant to be rejected and the loss function does reject them — the only
question is how long the rejection takes. At the default, the first run of this code spent nine minutes
in the test suite; at 10,000, the same suite takes thirty-six seconds.

## Data

`data/theoph.csv` — the Theophylline dataset: 12 subjects, 11 samples each over roughly 25 hours after a
single oral dose. Identical to the copy in the companion repository, and the same two quirks apply.
Several subjects have a nonzero concentration recorded at t = 0, which an oral model must predict as
exactly zero; they are kept, because dropping the points that disagree with the model is how any model
is made to look good. And the dose is per kilogram, so volumes come out in L/kg without needing the
weights.

It ships with R as `datasets::Theoph` and originates in Boeckmann, Sheiner and Beal's NONMEM
documentation; this copy comes from the [Rdatasets](https://github.com/vincentarelbundock/Rdatasets)
mirror.

As a cross-check on both repositories: this one's mechanistic fit to subject 1 gives `ka` 1.777,
`CL` 0.0199, `V` 0.369, SSR 4.286, and the Python companion — a completely separate implementation,
SciPy's `least_squares` over an eigendecomposition solver rather than Julia's BFGS over Tsit5 — gives
1.7774, 0.01992, 0.3693, 4.286.
