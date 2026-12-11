# Constraint Geometry and Conditional Sampling for Frozen Flow Matching

Revised research contract, 2026-12-11. Initial Gaussian oracle/learned experiments
and tests are complete. See README and docs/archive/REPORT.md for evidence and limits.
The selected deliverable is a controlled course-project study. Novel method
selection remains open. This project is independent of the archived discrete
experiments and the [original continuous draft](docs/archive/history/continuous-draft.md).

## 1. Goal and contribution boundary

### 1.1 Main question

When equalities are supplied only at inference time, which frozen-FM steering
procedures produce feasible samples with the correct constraint-conditioned law? How do data correlation, target rarity, constraint-family angle,
and finite inference budgets affect the difference?

The poster's central statement is **feasibility does not imply correct conditional
sampling**. Explain mechanisms using exact references before introducing a new
method. A negative result for alternating correction is useful evidence.

### 1.2 Selected scope

The first check is one 2D Gaussian family with an affine equality. A 4D angle
study and small Gaussian mixture are follow-ups after its controls pass. Use analytic references and an analytic unconditional FM oracle
before training a velocity model. Sphere–plane is an optional support illustration.
Nonlinear constraints, persistent anchors, fields, and PDEs are deferred.

Alternating projection is a mechanism ablation. Evaluate feasibility, conditional
fidelity, convergence and cost against the selected controls. Candidate ideas in
[IDEAS](docs/research/IDEAS.md) require separate selection.

### 1.3 Motivating example and required strong control

For standard bivariate normal `(U,V)` with correlation `rho`, impose `U=b`.
Euclidean projection fixes U and keeps `V ~ N(0,1)`. The correct conditional is
`V | U=b ~ N(rho*b, 1-rho^2)`. Both are feasible; mean and variance reveal bias.
For `rho=0` projection is correct. Include the covariance-aware Gaussian sample
correction as an exact conditional control (§4).

### 1.4 Exploratory questions

- Does correction during sampling improve fidelity, or introduce additional bias
  even with an exact unconditional endpoint model?
- Which effects survive integration-step and projection-tolerance refinement?
- Do finite split-projection budgets alter the distribution as well as residuals?
  Distinguish this from known angle-dependent geometric convergence.
- On mixtures, can mode probabilities fail despite good Gaussian moment controls?
- Does a specific failure suggest a genuinely unaddressed inference mechanism?

No favorable answer is required. Preserve the explanatory project if no novel
algorithm survives the literature and baseline checks.

## 2. State, target measure, and frozen model

### 2.1 Continuous variables and equalities

Let `X in R^d`, data law `p_data`, and equality `C(X)=0`, with `C:R^d -> R^k`,
`0<k<d`. Use full-row-rank Jacobians near the regular feasible levels being studied.
For affine constraints `C(x)=Ax-b`. Ill-conditioned but full-rank problems are
allowed and diagnosed; rank-deficient/singular limits are separate settings.
Require an attainable intersection with remaining stochastic degrees of freedom.

### 2.2 Declare the conditional law

Fix the residual function, units, residual norm, and tube for every experiment:

```text
nu_C(B) = lim as eps -> 0 of
          P[X in B, ||C(X)||_2 <= eps] / P[||C(X)||_2 <= eps].
```

The limit must exist. For a smooth ambient density and regular level, its surface
density is proportional to `p_data(x)/sqrt(det(J_C(x) J_C(x)^T))`. This is not
automatically uniform surface measure. For singular data support use intrinsic
geometry or an independently derived conditional; no ambient density is presumed.

State-dependent residual rescaling along the level can change the law. Constant
invertible linear rescaling does not change the limiting normalized conditional
at a regular level, but does change finite tolerances and numerical conditioning.
Fix the convention regardless. Equalities usually have zero probability under an
ambient continuous density; constraints already encoded by a singular data law
are exceptions. M0 is an unconstrained control, not logically always infeasible.

The primary target is the **true data conditional**. A conditional of the learned
model is a different target unless model error is absent. Projected training
samples are not automatically either reference. Record reference construction
cost separately and never hide it inside an evaluated learned sampler.

### 2.3 Independent linear-path flow matching

```text
X0 ~ N(0,I), X1 ~ p_data, independently
Xt = (1-t) X0 + t X1
v*(x,t) = E[X1-X0 | Xt=x]
D_theta(x,t) = x + (1-t) v_theta(x,t)
D*(x,t) = E[X1 | Xt=x], for t < 1.
```

Train by squared velocity regression on this path. D is an endpoint conditional
mean. The unconditional oracle models the unconstrained probability path. Stable Gaussian and
mixture formulas are in [REFERENCE_MATH](docs/research/REFERENCE_MATH.md). Near time one use
a stable velocity formula rather than dividing by `1-t`.

Freeze one checkpoint per data/training setting and seed across all inference
comparisons. No target input, per-method retraining, or inference-time parameter
updates. Any extra data-fitted covariance estimator is explicitly labeled/costed.

## 3. Selected testbeds and controlled changes

### 3.1 Correlated Gaussian: first experiment

Use `d=2`, zero mean, covariance `[[1,rho],[rho,1]]`, `A=[1,0]`, condition `U=b`.
First-check settings: `rho in {0,0.9}`, `b in {0,2}` (four combinations).
Intermediate values such as rho=0.5 or b=1 are later extensions, not mandatory.
These settings define the protocol, not tuned optima. Completed observations are
recorded in REPORT. Check mean shifts
and variance changes, including the independent `rho=0` control.

The exact conditional and covariance-aware correction do not need an FM model.
This is a mechanics/diagnostic testbed, not evidence that neural sampling is needed.

### 3.2 Second check: two affine families with a fixed intersection

Use `d=4`, a declared SPD covariance, and canonical equalities `x1=b1, x2=b2`,
leaving two free coordinates. For angle theta define:

```text
a1 = e1,                      rhs1 = b1
a2 = cos(theta)e1+sin(theta)e2, rhs2 = cos(theta)b1+sin(theta)b2.
```

Angles `{90,45,15,5}` degrees have the same intersection and true conditional;
only the split representation and its conditioning change. Exclude zero from
this full-rank comparison. Correlate constrained and free coordinates so bias
can be measured; record the canonical covariance and all matrices in config.

Compare the stacked Euclidean projector and `S in {1,2,4,8}` alternating sweeps.
Report supplied residual, canonical residual `||(x1-b1,x2-b2)||`, and distance to
the fixed intersection. Otherwise small-angle residual scaling can masquerade
as better feasibility. Reset Dykstra corrections per new projection problem;
cross-time warm starts are a different unselected algorithm.

Classical angle-dependent convergence is a sanity check. The project question is
its effect on conditional fidelity under changing endpoints and finite budgets.
For a fixed affine endpoint, every Euclidean family correction is normal to the
stacked feasible set; a subsequent exact joint projection erases the finite split
difference. Test this identity (REFERENCE_MATH §7). Iterative model feedback can
still transfer normal differences into tangential distributional error.
Do not run two independent constraints in 2D and claim a diversity study of the
single-point intersection.

### 3.3 Small Gaussian mixture: non-Gaussian extension

Use 2–4 full-rank components in 2D or 4D with explicit means, covariances, weights,
and independent sample seeds. Choose affine targets for which conditional mode
weights differ from prior weights and multiple modes retain meaningful mass.
Record that design before comparing methods. Reference weights must be updated
by the density of `AX` at b; global moment conditioning is only an approximation.

Inspect density and conditional mode mass beyond first moments. Overlapping
components make nearest-center labels imperfect; audit assignment error or use
posterior responsibilities with an explicitly defined diagnostic.

### 3.4 Optional sphere illustration and deferred extensions

Uniform `S^2` conditioned on `z=c`, `|c|<1`, is uniform on a circle of radius
`sqrt(1-c^2)`. Orthogonal plane projection produces points inside that circle,
with uniform azimuth by rotational symmetry. It demonstrates support loss, not
necessary angular bias. Radial mapping to the correct circle restores uniform
angle in this symmetric example; label it a privileged support-aware control.
The limits `|c|=1` are singular separate cases.

After the affine/mixture study, a quadratic constraint may be added with explicit
finite-tube sensitivity. Gaussian fields with linear mean/sensor observations
are another extension. Divergence-free fields can have singular covariance; work
in generating coordinates or a restricted support. Energy constraints, PDE
solvers, real datasets, and large networks are not initial requirements.

## 4. Minimal first comparison and later methods

The first check is one 2D affine-Gaussian problem. The only generated-output
comparison rows are **M0, M1, M3-base, and F0 (FLOWER)**. R0/R1 are cheap analytic
reference/correctness controls. M3-unsteered is a targeted diagnostic, not another
full benchmark sweep. See [PILOT](docs/archive/PILOT.md) for the bounded initial workload.

| ID | Method | Role in first check |
|---|---|---|
| M0 | Actual unconditional FM ODE integration | Shared raw baseline |
| M1 | Euclidean terminal projection of those same M0 outputs | Simplest constrained baseline |
| M3-base | Joint endpoint projection with fixed-source reinterpolation | Simple per-step correction; explicitly PCFM/ECI-inspired |
| F0 | FLOWER with a documented noiseless affine limit | Published posterior-sampling family; preserve uncertainty/source refresh |

**Reference controls, not extra learned models:** R0 directly samples the true
analytic conditional. R1 applies the known covariance-aware Gaussian/Matheron
correction to true unconditional Gaussian draws. Check both against analytic
moments. R1's true covariance is privileged and it is exact only under its
Gaussian assumptions. A fitted covariance variant and mixture corrections are
not required for this first check.

**Targeted diagnostic:** run M3-unsteered (identity
correction in the M3-base reinterpolation loop) on the independent and correlated
control cases. Retain it in diagnostics to isolate the sampler change. Do not
claim a per-step correction benefit without this check. It need not be run over
a broad parameter grid.

**Second check only:** M5 replaces the stacked projector in M3-base with finite
per-family sweeps in the 4D fixed-intersection angle study. Do not implement or
benchmark it in the initial single-constraint check. A small stacked affine solve
is available; do not manufacture its absence. Dykstra is a later classical solver
control if a projection-accuracy question justifies it.

**Deferred:** M2 residual-gradient guidance, M4 extra ECI mixing/source-refresh
variants, M6 MAFM persistent anchors, beta-Flow, HardFlow, and D-Flow SGLD.
No implementation requirement follows from their presence in RELATED_WORK.

Methods share initial source arrays and endpoints/checkpoints where appropriate;
FLOWER additionally uses explicitly seeded fresh random variables. Equal step
counts are not equal costs. Reference parameters cannot be hidden inside methods
claimed to use only a frozen denoiser and constraint access.

## 5. Sampler definitions and comparison fairness

### 5.1 Vanilla solver and terminal projection

Implement M0 first with a declared solver, time grid, terminal time, and dtype.
Euler is an acceptable start; use refinement and a high-accuracy analytic/tiny
problem control. M1 adds a declared terminal projection to those exact M0 outputs.
It must not regenerate or replace the preceding trajectory.

### 5.2 Separate endpoint-reinterpolation family

For original Gaussian source xi, `x_0=xi`, and evaluation times `t_n<1`:

```text
d_n = x_n + (1-t_n) v(x_n,t_n)
z_n = P(d_n)
x_(n+1) = (1-t_(n+1)) xi + t_(n+1) z_n.
```

P is identity for M3-unsteered, stacked projection for M3-base, and finite split
projection for M5. Identity P does **not** generally recover ordinary Euler FM.
M1 is not this loop with early projections skipped. At one step this loop returns
the projected predicted endpoint, not a projected many-step vanilla sample.

Call this a simplified/inspired family. Published PCFM includes shooting choices,
relaxed corrections, and terminal handling; ECI includes mixing choices. Shared
schematics do not establish complete reproduction or operator equivalence. Any
such claim requires exact equations/settings and a direct matched-update check.

### 5.3 FLOWER comparison and target compatibility

Use [FLOWER 2509.26287v2](https://arxiv.org/html/2509.26287v2), method §3 and
Appendix 8.1. F0 is its explicitly documented **noiseless affine limit**, not an
unverified full reproduction of the paper's noisy inverse-problem experiments.
Its uncertainty sampling and refreshed source distinguish it from deterministic
fixed-source endpoint projection. Use gamma=1 for the initial posterior-sampling
comparison; do not silently replace it with gamma=0 to improve reconstruction.

The published covariance approximation is local/isotropic; do not inject the true
Gaussian covariance from R1 into F0. Its Gaussian conditioning substep does not
guarantee the correct global conditional law. PILOT documents a stable affine
limit and the distinction between equality and finite-noise targets. Check that
limit algebraically and numerically before comparing results. Any positive-noise
run needs its own matching analytic noisy posterior and is separately labeled.
Do not use an arbitrary tiny noise or final projection to disguise a target change.

### 5.4 Projection and final corrections

For full-row-rank A, use the affine projector
`P(d)=d+A^T solve(AA^T,b-Ad)` with stable solves. In nonlinear cases distinguish
one local Gauss–Newton correction, convergence to feasibility, and nearest-point
optimality. Report tolerances, damping, iterations, rank issues, and failures.
Alternating projection need not return the nearest point for general convex
sets. Dykstra solves that projection problem under standard assumptions; neither
procedure establishes a conditional probability law.

Store outputs before and after any common terminal correction. A final stacked
projection must not conceal split-projection failure or distributional changes.
If the principal claim excludes a joint solve, do not silently use one for its
reported output; a postprocessed diagnostic is separately labeled and charged.

### 5.5 Budgets

Report NFE/calls and batch examples, analytic-oracle evaluations, VJPs/JVPs,
projection calls and sweeps, linear/Newton solves/failures, relevant memory, and
wall time. Equal NFE is not equal compute with extra derivatives or solves. Use
feasibility–fidelity–cost curves; do not promise identical steps and matched cost
simultaneously. Time studies run sequentially without competing jobs. Record
atomic-operation overruns and reference construction separately.

## 6. Evaluation and causal controls

Primary axes: declared/canonical feasibility and discrepancy to the true
conditional. Report all attempts. Nonfinite outputs may make a distance metric
undefined; report failures and the evaluable subset instead of silently dropping
them. Do not report fidelity solely among conveniently selected valid samples.

For Gaussian references report free-coordinate means/covariances. Gaussian W2
is an exact population metric only if both compared laws are known Gaussian;
otherwise label a moment-based Gaussian approximation. Add sample-based 1D or
sliced Wasserstein and a validation-frozen MMD/energy-distance check. Empirical
Wasserstein and histogram TV are estimates, not exact population metrics.

Use a fixed canonical null-space basis to separate normal feasibility from
tangential distributional errors. Free-coordinate fidelity alone can hide large
normal error; also report ambient distance. For mixtures inspect density and
mode mass. Include matched-size diversity and reference-versus-reference noise
floors. Nearest-training distance is supplementary, not proof of no memorization.
A nonsingular Gaussian has full ambient support; distance to its support is zero
and is not a useful realism metric.

Attribute failures using R0/R1, refined oracle M0, oracle M3-unsteered versus M0,
identical steering with oracle versus learned endpoints, and solve-tolerance
refinement. These distinguish numerical, sampler, learning, and projection effects;
an additive error decomposition is not presumed. Transient states contain noise:
use the correct time-dependent reference or endpoint-estimate diagnostics. Do not
require every intermediate noisy state to satisfy the clean endpoint constraint.

## 7. Staged execution and decisions

1. **Math checks, no training:** Gaussian conditional law, Euclidean/R1
   moments, unconditional oracle, ODE refinement, and the affine FLOWER limit.
2. **First CPU check:** follow PILOT: 2D Gaussian, 512 paired initial sources,
   rho in {0,0.9}, b in {0,2}, 32 steps, M0/M1/M3-base/F0. R0/R1 are analytic
   controls; M3-unsteered is a targeted diagnostic. Use 16/64-step checks on one
   correlated case for numerical attribution, not an immediate full grid sweep.
   No training, M5, mixture, sphere, or new algorithm is needed yet.
3. **Second check only if controls pass:** 4D fixed-intersection angle study with
   M5, followed by one small mixture to expose mode mass if warranted. Benchmark
   runtime before expanding. Mixture R0 must update conditional weights.
4. **One learned setting:** small MLP and one seed only after oracle/unconditional
   checks. Freeze its checkpoint across methods; use validation for tuning.
5. **Confirmation or new idea:** use independent source/reference pools and
   paired-source uncertainty intervals. Initially 2,000 samples if needed; separate
   Monte Carlo from training-seed variation. Add seeds or select at most one idea
   only after the failure/closest-paper checks justify it. Otherwise finish the
   explanatory study. This is the staging protocol; completed commands and
   observations are recorded in README and REPORT.

Fix inaccurate vanilla oracle sampling before interpreting steering. Retain a
simple exact/cheap correction as a control. Use known small-angle convergence
as a geometry check. Begin with a bounded CPU workload and measure runtime.

## 8. Related work and contribution assessment

[RELATED_WORK](docs/research/RELATED_WORK.md) gives primary sources, read-depth notes,
mechanisms, and overlap. FM, ECI, PCFM, FLOWER, MAFM, MintFlow, covariance-aware guidance,
Bayesian flow conditioning, Matheron updates, and classical projection methods
all bear on this design. Compare mechanisms, information access and target laws
with those sources.

A potential contribution is a precise conditional-bias characterization,
counterexample, or validated inference rule. Record equation-level comparisons
with the closest algorithms. The explanatory project can present the observed
mechanisms and measured outcomes as its completed deliverable.

## 9. Acceptance, reproducibility, and deliverables

Tests must cover reference moments/weights, projector properties/truncation,
oracle algebra, solver refinement, distinct method semantics, failures, pairing,
and budgets. Add a tiny train/checkpoint/reload/inference smoke when learned code
exists. All seeds, configurations, versions, dtype/device/threads, revision/dirty
state and source hashes, reference/checkpoint hashes, pre/post outputs, and costs
belong in a fresh ignored run directory. Do not overwrite other runs.

Fit kernels/bins/settings on validation, freeze held-out evaluation before reading
it, and retain reference sampling floors and confidence intervals. Put compact
reports, index-selected plots, and exact commands in `docs/experiments/`; update
REPORT and README. Distinguish analytic predictions, tests, pilots, and confirmed
findings. The poster should contain the motivating counterexample, a controlled
method comparison, geometry/cost curves, and oracle-versus-learned diagnosis.
