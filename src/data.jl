# The Theophylline data: twelve subjects, eleven blood samples each, one oral dose.
#
# Identical to the dataset in `pharmacokinetic-identifiability`, and the same two quirks apply. Several
# subjects have a nonzero concentration recorded at t = 0, which an oral model must predict as exactly
# zero; they are kept, because dropping the points that disagree with the model is how any model is made
# to look good. And the dose is per kilogram, so volumes come out in L/kg without needing the weights.

"""
    load_theophylline(path = default_data_path()) -> DataFrame

One row per observation, with columns `subject`, `dose`, `time`, `concentration`.

Julia note: the argument has a default value, so this is callable as `load_theophylline()`. That is not
two methods written out — Julia generates them. `->` in the signature above is the return type, written
for the reader rather than enforced.
"""
function load_theophylline(path::AbstractString = default_data_path())
    raw = CSV.read(path, DF.DataFrame)
    table = DF.DataFrame(
        subject = Int.(raw.Subject),
        dose = Float64.(raw.Dose),
        time = Float64.(raw.Time),
        concentration = Float64.(raw.conc),
    )
    # `!` by convention marks a function that mutates its argument. It is a naming rule the language
    # does not enforce, but the whole ecosystem follows it, so `sort!` sorting in place is predictable.
    sort!(table, [:subject, :time])
    return table
end

"""
    default_data_path() -> String

The CSV shipped with this package.

`@__DIR__` is a macro — the `@` marks it — that expands at parse time to the directory holding this
source file, so the path is correct wherever the package is installed from.
"""
default_data_path() = joinpath(@__DIR__, "..", "data", "theoph.csv")

"""
    subject_data(table, subject) -> (dose, times, concentrations)

The dose, sample times and measured concentrations for one subject, which is the unit everything here
fits to.

Returning three values returns a tuple, and the caller destructures it with
`dose, times, observed = subject_data(table, 1)`.
"""
function subject_data(table::DF.DataFrame, subject::Integer)
    # `.==` is the broadcast form of `==`: the dot applies the operator elementwise, so this compares
    # every row's subject against the one asked for and yields a vector of booleans used as a mask.
    rows = table[table.subject .== subject, :]
    isempty(rows) && throw(ArgumentError("no subject $subject in this table"))
    doses = unique(rows.dose)
    length(doses) == 1 ||
        throw(ArgumentError("subject $subject has more than one recorded dose: $doses"))
    return only(doses), Vector{Float64}(rows.time), Vector{Float64}(rows.concentration)
end

"""
    subjects(table) -> Vector{Int}
"""
subjects(table::DF.DataFrame) = sort(unique(table.subject))

"""
    observed_range(observed) -> (low, high)

The span of concentrations a subject's samples actually visited.

This is load-bearing rather than descriptive. A neural network inside the model is only constrained
where the solution spends time, so every statement about what the network learned has to be qualified by
where it was looked at. Outside this interval the network is extrapolating, and what it says there comes
from its architecture and initialisation rather than from the subject's blood.
"""
observed_range(observed::AbstractVector) = (minimum(observed), maximum(observed))
