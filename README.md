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

> **Under revision.** An external review of the committed outputs found three claims below that this
> repository's own numbers do not support as stated. The arithmetic has been checked and the corrections
> are in place; two figures that depend on a changed ensemble filter are being recomputed and are marked
> where they appear. The original claims are shown struck through rather than deleted.

**1. Given correct physics and perfect data, the method works exactly.**
Fitted to noise-free data generated from the mechanistic model, where the true clearance function is a
horizontal line at CL, the network returns that line: **0.0% median error** across the sampled range,
fold-range **1.0×**, and the retained mechanistic parameters come back at `ka` = 1.500 against a true
1.500 and `V` = 0.450 against a true 0.450. Residual sum of squares 5.4e-12.

**2. Add realistic noise to the same correct model and it falls apart.**
Keeping the physics exactly right and adding σ = 0.73 mg/L — **the residual scale of a one-compartment
fit to subject 1**, which bounds the assay error from above rather than measuring it, since it also
contains whatever the model misses — the learned clearance swings **1188-fold** across the sampled
range, with a median error of **835%**.

And the damage is not confined to the learned term. The retained mechanistic parameters, the ones a UDE
is supposed to keep interpretable, come back at `ka` = 3.011 against a true 1.500 and `V` = 0.254
against a true 0.450 — out by factors of 2.0 and 1.8. **A flexible term elsewhere in the model does not
leave the known physics alone.**

This rests on **one noise draw and one initialisation**, so it is a counterexample to the claim that
retaining mechanistic terms protects their interpretation, and nothing more. It cannot say how often the
failure occurs, and it compares the UDE against the truth without asking what eleven noisy points would
have done to the *mechanistic* fit on the same data. `scripts/05_paired.jl` supplies that missing
baseline over thirty matched draws.

**3. On real data the ensemble pins a qualitative feature and not its magnitude.**
Fitted to subject 1's eleven measurements from twenty random initialisations, the learned clearance at
three selected concentrations:

| concentration | median clearance | range across the twenty fits |
|---|---|---|
| 1.13 mg/L | 1.072 | 0.0181 – 2.3335 — a **129× spread** |
| 5.07 mg/L | **0.0045** | 0.00114 – 0.00824 |
| 9.87 mg/L | 0.0890 | 0.0400 – 0.1259 |

**All twenty fits** put clearance at 5.07 mg/L below its value at both other concentrations, and the
range at 5.07 does not overlap the range at 9.87 — so the mid-range minimum is established directly,
not inferred from a median. But at 1.13 mg/L the fits differ 129-fold and that range **includes the
mechanistic constant of 0.0199**. The optimiser finds a qualitative shape reliably while leaving its
magnitude unresolved by two orders of magnitude inside the observed range.

Across the whole sampled range the median curve spans **291-fold**. ~~240-fold~~ — the earlier figure
came from the three hand-picked concentrations above rather than from all grid points.

**Twenty out of twenty agreeing is exactly the evidence that would normally be cited for trusting a
result.** It establishes the shape. It says nothing about the level.

**4. Noise alone can produce a larger distortion than subject 1 shows.**
~~It is the noise, not missing physics.~~ Two explanations compete for the shape in (3): the network is
absorbing measurement noise, or it is absorbing real structure a one-compartment model misses — and
subject 1 is where the companion repository found a two-compartment model fitting 26% better.

Finding (2) shows noise is *sufficient*: correct physics plus a realistic residual scale produces a
1188-fold swing against the 291-fold seen on real data. It does not establish that noise is what
happened here, and one draw cannot.

~~It is fitting 5.5 times better than the missing compartment can explain.~~ That sentence compared
remaining SSRs (3.164/0.574); comparing improvements over the one-compartment model gives 3.31, and
neither attributes residual variation to noise or physiology. **The baseline decomposition makes the
point properly.**

**5. Most of every SSR in this repository is unfittable, and that changes the comparisons.**
Subject 1's concentration at t = 0 is 0.74 mg/L. An oral model predicts exactly zero there for every
parameter set, so that single observation contributes 0.74² = **0.5476 to the loss of every model ever
fitted to this subject.**

| model | total SSR | baseline | post-dose SSR |
|---|---|---|---|
| one-compartment | 4.286 | 0.5476 | 3.7384 |
| two-compartment | 3.164 | 0.5476 | 2.6164 |
| UDE, best of twenty | 0.574 | 0.5476 | **0.0264** |

**0.026 across ten observations is interpolation, not fitting** — and it is the clearest demonstration
in this repository that eleven points cannot constrain twenty-seven parameters. On the part an optimiser
can actually change, the UDE's reduction over the mechanistic model is **142-fold**, not the ~~7.5×~~
the totals suggested.

It also means the ensemble filter was far laxer than it read. "Within a factor of two of the best total
SSR" admits a post-dose SSR of 0.600 against the best fit's 0.026 — **twenty-three times the error** in
the only part that varies. `acceptable` now filters on post-dose loss, and the spread figures in (6) are
being recomputed under it.

**6. Outside the data it is unconstrained, as expected.**
The ensemble's spread was 1.57× its own median inside the sampled range and 11.09× beyond it. *Pending
recomputation under the corrected filter.* This was the finding the repository was built to demonstrate,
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

### Symbolic identifiability, and a method certifying what it should not

`scripts/04_identifiability.jl` takes the question to a computer algebra system.
[`StructuralIdentifiability.jl`](https://docs.sciml.ai/StructuralIdentifiability/dev/) answers from the
equations alone — no data, no optimiser, no starting point — labelling each parameter `:globally`
identifiable (one value fits the output), `:locally` (finitely many fit) or `:nonidentifiable` (a
continuum fits). A numerical result says *this experiment* failed to determine a parameter. A symbolic
one says *no experiment of this design ever could*.

The companion repository derives the flip-flop by hand and confirms it numerically, and a hand
derivation is a claim. The prediction here was that the CAS would agree: `CL => :globally` with `ka` and
`V` merely `:locally`, the real solution and its mirror.

**It took three runs, and the prediction was wrong every time.**

**Run 1** returned `ka => :locally` and everything else, `CL` included, `:nonidentifiable`. The model
specification was at fault, not the derivation: by default every initial condition is an unknown, so
the **dose** was unknown — and scaling dose and volume together leaves the observed concentration
identical, which sinks `V`, and `CL = ke·V` with it.

**Run 2** declared the dose known and returned `ka` and `V` as `:locally` but `CL` still only
`:locally`. The tell was again in the output: `central(0) => :locally`. Declaring the dose left the
*blood* compartment's start free, and a free `central(0)` adds a second exponential with its own
amplitude to the observable curve.

Both failures are the same error — **under-declaring what the experiment fixes** — and it generalises
well past this model. A structural identifiability verdict describes *the experiment you specified*.
Specify one less informative than the experiment actually run, and the method reports a pessimism
belonging to your specification rather than to the science, with the same authority as a real result
and no indication that anything was omitted.

**Run 3** declared the whole initial state and returned **every parameter globally identifiable, in
both models**. Which contradicts the flip-flop outright — a result verified numerically to 5e-15 mg/L
on all twelve subjects.

**Both are correct.** Testing the mirror solution at a range of starting blood concentrations:

| blood starts at | largest difference between the two parameter sets |
|---|---|
| 0.0 | 1.8e-15 mg/L |
| 1e-6 | 8.5e-5 |
| 0.01 | 0.85 |
| 0.5 | 42.5 |

The flip-flop holds at `central(0) = 0` and nowhere else. Structural identifiability is a *generic*
property — it asks whether identifiability holds for almost all values, discarding sets of measure
zero — and `known_ic` supplies known **generic** initial conditions. The flip-flop lives on exactly such
a set, so the CAS is right, and right in a way that is useless here:

> **Generic structural identifiability analysis can certify a model as fully identifiable while a real
> non-identifiability holds exactly at the initial condition every experiment of that design uses.**

`central(0) = 0` is not an exotic corner of parameter space. It is every oral dosing study ever run —
the drug is not in the blood before it is swallowed. The tool reports `:globally` with complete
authority and no indication that the experimentally universal case is the one it discarded.

That is the same shape as the finding in both companion repositories — a number carrying more authority
than its derivation supports — one level up, about the method rather than the data.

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
