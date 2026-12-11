# Independent continuous-project guide

## Authority and boundaries

This folder is a separately authorized continuous-state project. Its own `spec.md`
Sections 1–3 define research behavior; later sections define methods and evidence.
The enclosing discrete project's model-proposal-only edits, binary connectivity,
count preservation, and cave-source requirements do not apply here. Analytic
conditioning, Jacobians, linear solves, and declared projections are allowed.
Do not import the enclosing package or reuse its checkpoints.

Start with `docs/README.md` for the reading paths. Before implementation or
experiments, read `docs/development/HANDOFF.md`, `docs/development/DECISIONS.md`,
`docs/PROJECT_REPORT.md`, and the relevant reference mathematics in
`docs/research/REFERENCE_MATH.md`. The first-check protocol is archived in
`docs/archive/PILOT.md`; completed study protocols and evidence are indexed in
`docs/experiments/README.md`. Read `docs/research/RELATED_WORK.md` and the primary
algorithm before naming a paper's method. `docs/research/IDEAS.md` records
hypotheses for later selection. The active `spec.md` defines research behavior.

Write findings and definitions directly. Remove repetitive defensive comparisons
and consolidate measured limitations in the relevant report's scope section.

## Research invariants

- Specify the constraint-conditioned target, residual function, and tube convention.
  Distinguish true data conditionals from learned-model conditionals.
- Report feasibility, support consistency, and conditional fidelity separately.
  A nearest feasible point need not be a correct conditional sample.
- Separate analytic distribution references, unconditional FM oracles, conditional
  flow oracles, and learned models. Label privileged information explicitly.
- M0 uses an actual FM ODE solver. M1 projects those same completed samples.
  Fixed-source endpoint reinterpolation is a different sampler family.
- An analytic endpoint model does not remove integration, projection-solve, or
  steering error. Attribute failures with controls rather than assumptions.
- Freeze one checkpoint per training setting/seed. Reuse source arrays across
  compatible methods/targets; do not train per steering method.
- Angle experiments leave a nontrivial tangent space and keep the feasible target
  fixed as specified. Check rank, supplied residual, and canonical distance.
- One Gauss–Newton step is not an exact nonlinear nearest projection. Record
  tolerances, damping, failed solves, and terminal correction costs.
- Retain failures, nonfinite outputs, and mode loss. Report pre/post terminal
  correction and the sample population on which each metric is computable.
- Compare actual costs: steps/NFE, model examples, oracle calls, projections,
  sweeps, VJPs/JVPs, solves, reference cost, and wall time. Equal steps/NFE need
  not mean equal compute. Avoid competing jobs during timing comparisons.
- Matheron/Kalman updates, alternating projection, Dykstra, angle-dependent
  convergence, and denoiser-covariance identities are established ideas.
  A novelty claim requires a mechanism-level check against nearby literature.

## Engineering and validation

Start with a small independent Python `src/` package and simple typed functions.
Introduce `pyproject.toml` and dependencies when code is added. Support explicit
CPU/device, seed, dtype, batch, and thread settings; no machine-specific paths.
Avoid a general framework or parent-code migration.

Test conditional moments/support, mixture reweighting, Euclidean versus
covariance-aware corrections, oracle endpoint/velocity consistency, ODE step
refinement, projection properties, fixed-intersection angle construction,
degenerate cases, failures, and budget accounting. Truncated split projections
may remain infeasible; test their limit rather than asserting exactness per sweep.
Reset Dykstra state per new projection problem unless persistence is selected as
a different algorithm. Add tiny training/reload/inference smoke when learned code
exists. Documentation-only work needs consistency checks, not training.

Use `test/` for tests and temporary or ignored `local/test/` output. Each run gets
a new directory under `local/`; never overwrite another run. Record configuration,
all seeds, versions/device/dtype/threads, revision/dirty status and source hashes
when necessary, checkpoint/reference hashes, costs, failures, and outputs. Keep
caches, data, checkpoints, environments, and scratch ignored. Retain compact
reports/plots in `docs/experiments/`, update its index and `docs/PROJECT_REPORT.md`, and
add only verified commands to README. Tune on validation; freeze held-out settings.

## Scope and autonomy

The user has no GPU currently: favor analytic controls and cheap CPU pilots.
Keep the explanatory project complete even if no new method emerges. Do not add
PDE solvers, real data, every cited method, or full-size sweeps implicitly.
Record selected scope changes in `docs/development/DECISIONS.md`.

The user has reviewed the first-check code and explicitly authorized training
and the full initial oracle-to-learned experiment flow with quantitative and
qualitative reporting. Proceed autonomously within that scope; no further
approval gate is needed for the selected Gaussian study. Do not spawn agents
unless the user or applicable instructions explicitly request delegation.
