# Candidate research directions

[Documentation map](../README.md) · [Project report](../PROJECT_REPORT.md)

These hypotheses support selection of the next experiment. The report's
[future steps](../PROJECT_REPORT.md#4-what-are-possible-future-steps) give the current priority.

## 1. Projection feedback: established diagnostic

The completed [repair study](../experiments/split-repair/README.md) shows how
finite split-projection normal error enters later tangent predictions. The fixed
endpoint identity and exact Gaussian moment recurrence provide controls. The
query diagnostic is `Q^T J_D delta_x`.

A broader characterization could map when that feedback matters as covariance,
constraint spectrum, time grid and solver tolerance change. Compare its equations
with MAFM's endpoint/adjoint sensitivity analysis and MintFlow's intervention
mechanism before selecting a contribution.

## 2. Allocate projection work by future tangent effect

**Hypothesis:** the required projection accuracy depends on how a residual affects
later free-coordinate predictions. An allocation rule could use this sensitivity
alongside residual magnitude.

A candidate diagnostic is `||Q^T J_D delta_x||`. A practical rule would estimate
remaining normal error from family operations, such as last-sweep changes and a
contraction estimate. A joint solution used to measure that error is an explicitly
charged diagnostic. Near-parallel families make contraction estimates sensitive.

Compare against fixed sweeps, residual-adaptive sweeps, angle-aware tolerances
and joint projection under identical maximum budgets. Charge residual evaluations,
JVPs/VJPs, basis setup and failed solves. Validate on multiple covariance/angle
settings and a small mixture before making a broad inference claim.

The experiment should test whether the sensitivity estimate predicts fidelity
and whether it improves cost at matched feasibility and fidelity. Retain outcomes
where residual stopping or the joint solver provides the better tradeoff.

Closest sources: MintFlow's intervention timing, MAFM's sensitivities,
covariance-aware FM guidance, and inexact/adaptive projection methods. See
[related work](RELATED_WORK.md) for the source map and reading depth.

## 3. Preserve conditional mode probabilities

**Hypothesis:** local Gaussian or mean-only corrections can match constraints while
returning incorrect mode probabilities for a mixture.

Use a small analytic Gaussian mixture and affine targets whose conditional mode
weights differ from the prior weights. The reference must update component
probabilities by each component's observation density. Separate mode weighting,
endpoint mean averaging, integration error and projection error.

A proposed probabilistic weighting/resampling rule needs declared information
access, proposal density, normalization, diversity and actual cost. Label any fitted
mixture estimator as an additional learned prior. Compare equations with importance
sampling, SMC, local posterior mixtures and covariance guidance.

Measure whether the rule improves mode mass while retaining diversity and cost.
Include existing Bayesian controls and report component-fitting overhead.

## Selection record

For a chosen direction, record in [DECISIONS.md](../development/DECISIONS.md):

- The changed update equation and required information.
- The observed failure and controls isolating its mechanism.
- Closest sources, versions, sections and equation-level differences.
- Proposed benefit, cost ceiling and strong simple baselines.
- Validation settings, frozen confirmation settings and stopping criterion.
- The decision and evidence after the bounded test.
