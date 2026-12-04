# The mechanistic model, the universal differential equation that replaces one term of it, and the
# scaling that makes the replacement trainable.
#
# A drug swallowed as a tablet is absorbed from the gut and then removed from the blood. The standard
# one-compartment model writes both as first-order processes:
#
#     dA_gut/dt = -ka * A_gut
#     dA_c/dt   =  ka * A_gut - CL * C          with C = A_c / V
#
# written so that elimination is a *clearance* CL multiplied by the current concentration. That form is
# chosen deliberately, because it makes the substitution this package is about a one-line change:
#
#     dA_c/dt   =  ka * A_gut - clearance(C) * C
#
# where `clearance` is now a neural network rather than a constant. Everything else — the absorption
# term, the mass balance, the fact that an empty compartment eliminates nothing — is retained. That is
# what makes it a *universal* differential equation rather than a neural ODE: the known physics stays
# known, and the network is asked for one specific unknown function.
#
# For a drug with linear kinetics the true clearance function is a horizontal line at CL. So the
# recovery test has an unusually clean target: not "does the curve look right" but "is the learned
# function flat, and at the right height".

"""
Scale factor applied to concentrations before they reach the network, in mg/L.

`tanh` saturates for inputs much beyond ±2, so feeding raw concentrations of 0–11 mg/L into the first
layer would leave most of the network's input range in a flat region where gradients vanish. Dividing by
a fixed reference puts the data in the responsive part of the activation.

This is conditioning, not modelling: the constant is fixed, never fitted, and scaling an input does not
restrict which functions the network can represent.
"""
const CONC_SCALE = 10.0

"""
Scale factor applied to the network's output, in L/h/kg.

Theophylline clearance is around 0.04 L/h/kg. A freshly initialised network outputs values near zero,
and `softplus(0) ≈ 0.69` — seventeen times too large, which starts the optimiser in a region where the
drug is eliminated almost instantly and the gradient carries little information about the data. Scaling
the output to the physiological range starts the fit somewhere sensible.

Like `CONC_SCALE` this is fixed and not fitted, and it restricts nothing: softplus is unbounded above,
so any positive clearance remains reachable.
"""
const CL_SCALE = 0.05

"""
Step limit for a single ODE solve, and the reason it is far below the default.

The optimiser explores log-parameter space freely, and some of what it tries makes the system violently
stiff — an absorption rate of 1e6 per hour is nonsense pharmacologically but perfectly reachable by a
gradient step. A non-stiff solver meeting such a system does not fail quickly; it takes smaller and
smaller steps until it reaches its iteration limit, and the default limit is 100,000.

Those parameter sets are meant to be rejected, and the loss function does reject them: a solve that does
not reach the last requested time returns fewer points than there are observations, which scores
`PENALTY`. The only question is how long the rejection takes. At the default limit the first run of this
code spent most of nine minutes grinding through doomed integrations and printing a warning for each
one. Eleven time points over twenty-five hours need a few hundred steps when the parameters are sane, so
a limit of ten thousand is generous for every case worth keeping and quick for every case that is not.

Each doomed solve also emits a warning, which is not news — it is the optimiser working as intended —
so the solve calls run inside a `NullLogger`. OrdinaryDiffEq v7 does have its own verbosity control
(`verbose = DEVerbosity(SciMLLogging.None())`), and an earlier version of this file reached for the v6
spelling `verbose = false`, which v7 rejects outright. Base Julia's logger does the same job with no
dependency on a package API, and `with_logger` scopes the silence to the one call rather than turning
warnings off for the session.
"""
const MAX_SOLVER_STEPS = 10_000

"""
    softplus(x)

A smooth, strictly positive version of `max(x, 0)`, written in the numerically stable form so that a
large positive `x` does not overflow `exp`.

Clearance is applied as `softplus(network output) * concentration`, which enforces two things the data
should not have to teach the network: elimination is never negative (the body does not create the drug),
and it is exactly zero when the concentration is zero (nothing present, nothing removed). Both are prior
knowledge, and a universal differential equation is supposed to keep that kind of knowledge rather than
spend data relearning it.

Julia note: the one-line form `f(x) = ...` defines a function exactly as `function f(x) ... end` does.
"""
softplus(x) = log1p(exp(-abs(x))) + max(x, zero(x))

"""
    build_network(; hidden = 8, rng = StableRNGs.StableRNG(1)) -> (network, parameters, state)

A small multilayer perceptron mapping scaled concentration to scaled clearance.

Twenty-five parameters against eleven observations, which is the situation on purpose. The question is
not whether such a network can fit the data — it obviously can — but whether the data pins down the
function it represents.

Julia note: arguments after `;` are keyword arguments, passed by name. `Lux.setup` returns the initial
parameters and the layer state as a pair; the state is empty for plain dense layers but has to be
carried anyway, because layers like dropout or batch normalisation keep information there.
"""
function build_network(; hidden::Integer = 8, rng = StableRNGs.StableRNG(1))
    network = Lux.Chain(Lux.Dense(1, hidden, tanh), Lux.Dense(hidden, 1))
    parameters, state = Lux.setup(rng, network)

    # Lux initialises weights in Float32, which is the right default for deep learning and the wrong
    # one here: the ODE state, the dose and the measured concentrations are all Float64, so every
    # network call would be a mixed-precision matrix multiply. Those fall off the optimised path and
    # onto a generic fallback — the first run of this code spent nine minutes in the test suite and
    # announced the fallback by name. Converting once here keeps everything downstream in one type.
    #
    # The conversion goes through the flat data vector rather than the nested parameter tree, because
    # `ComponentArray` stores its contents as one vector plus a description of the nesting; rebuilding
    # it with converted data and the same axes changes the element type and nothing else.
    flat = CA.ComponentArray(parameters)
    parameters = CA.ComponentArray(Float64.(CA.getdata(flat)), CA.getaxes(flat))

    return network, parameters, state
end

"""
    clearance(network, nn_parameters, state, concentration) -> clearance in L/h/kg

The learned function itself, evaluated at one concentration.

This is the object the whole repository is about, so it is worth being able to ask for it directly
rather than only through a solved trajectory.
"""
function clearance(network, nn_parameters, state, concentration)
    scaled = [concentration / CONC_SCALE]
    # A Lux layer is called as `layer(input, parameters, state)` and returns `(output, new_state)`. The
    # parameters live outside the layer rather than inside it, which is what makes the network an
    # ordinary function of its weights and therefore differentiable by the ODE solver's machinery.
    output, _ = network(scaled, nn_parameters, state)
    return CL_SCALE * softplus(output[1])
end

"""
    mechanistic_rhs(u, p, t)

Right-hand side of the classical model. `u` is `[amount in gut, amount in blood]`, `p` carries `logka`,
`logCL` and `logV`.

Parameters are stored as logarithms because every one of them is a rate, a clearance or a volume, so
every one is positive; optimising the logarithm enforces that without bounds and makes a 10% change in a
fast parameter the same size of step as in a slow one.

Julia note: returning a fresh array (rather than writing into a preallocated `du`) is the out-of-place
form. It allocates more, but it composes cleanly with automatic differentiation, and at two state
variables the allocation is irrelevant.
"""
function mechanistic_rhs(u, p, t)
    ka, cl, volume = exp(p.logka), exp(p.logCL), exp(p.logV)
    gut, central = u
    concentration = central / volume
    return [-ka * gut, ka * gut - cl * concentration]
end

"""
    ude_rhs(u, p, t, network, state)

The same equations with the clearance constant replaced by the network. Note how little changes: one
term, and the parameters gain an `nn` field.
"""
function ude_rhs(u, p, t, network, state)
    ka, volume = exp(p.logka), exp(p.logV)
    gut, central = u
    concentration = central / volume
    cl = clearance(network, p.nn, state, concentration)
    return [-ka * gut, ka * gut - cl * concentration]
end

"""
    initial_state(dose, p)

The state at t = 0: the whole dose in the gut, nothing in the blood.

The element type is taken from the parameters rather than fixed to `Float64`. That detail matters more
than it looks: when the optimiser differentiates through the solver, the parameters arrive as dual
numbers carrying derivative information alongside their value, and a `Float64` initial condition would
silently drop it at the first step. Promoting the initial state keeps the chain intact.
"""
function initial_state(dose, p)
    T = eltype(p)
    return T[convert(T, dose), zero(T)]
end

"""
    mechanistic_solve(p, dose, times) -> Vector of concentrations

Solve the classical model and return the predicted plasma concentration at each requested time, in mg/L
— directly comparable to an observation.
"""
function mechanistic_solve(p, dose, times)
    problem = ODE.ODEProblem(mechanistic_rhs, initial_state(dose, p),
                             (zero(eltype(times)), maximum(times)), p)
    solution = Logging.with_logger(Logging.NullLogger()) do
        ODE.solve(problem, ODE.Tsit5(); saveat = times, abstol = 1e-10, reltol = 1e-10,
                  maxiters = MAX_SOLVER_STEPS)
    end
    # Row 2 is the blood compartment; dividing by the volume turns an amount into a concentration.
    return solution[2, :] ./ exp(p.logV)
end

"""
    ude_solve(p, dose, times, network, state) -> Vector of concentrations

As above, with the learned clearance in place of the constant.

Tolerances are looser here than in the mechanistic solve because this one runs inside the optimiser's
inner loop thousands of times; 1e-8 is still far tighter than the measurement error it is being compared
against.
"""
function ude_solve(p, dose, times, network, state)
    rhs = (u, params, t) -> ude_rhs(u, params, t, network, state)
    problem = ODE.ODEProblem(rhs, initial_state(dose, p),
                             (zero(eltype(times)), maximum(times)), p)
    solution = Logging.with_logger(Logging.NullLogger()) do
        ODE.solve(problem, ODE.Tsit5(); saveat = times, abstol = 1e-8, reltol = 1e-8,
                  maxiters = MAX_SOLVER_STEPS)
    end
    return solution[2, :] ./ exp(p.logV)
end

"""
    bateman(ka, cl, volume, dose, times)

The closed-form solution of the mechanistic model, kept only so that the numerical solver can be tested
against algebra rather than against itself.

Undefined where the absorption and elimination rates coincide, which is a removable singularity in the
expression and a measure-zero accident of parameterisation that never arises in a fit.
"""
function bateman(ka, cl, volume, dose, times)
    ke = cl / volume
    isapprox(ka, ke) &&
        throw(ArgumentError("ka and ke coincide; the closed form has a removable singularity there"))
    # `@.` turns every operator on the line into its broadcast form, so this is evaluated elementwise
    # over `times` without writing a loop or a dot on each operator.
    return @. dose * ka / (volume * (ka - ke)) * (exp(-ke * times) - exp(-ka * times))
end
