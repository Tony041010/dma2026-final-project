# Implementation guide

[Documentation map](../README.md) · [Running guide](RUNNING.md)

## Package structure

| Files in `src/continuous_constraints/` | Responsibility |
|---|---|
| `gaussian.py`, `oracle.py` | Gaussian references, conditional draws, Matheron correction and unconditional FM oracle |
| `constraints.py` | Affine geometry, canonical/free coordinates and fixed-intersection angle construction |
| `sampling.py`, `flower.py` | Euler ODE, terminal correction, fixed-source reinterpolation and affine F0 |
| `split_repair.py` | Two-hyperplane acceleration and capped residual stopping |
| `model.py`, `training.py` | Optional velocity MLP, validation selection, checkpoint reload and inference |
| `metrics.py`, `angle_metrics.py` | Feasibility, conditional fidelity, covariance and paired intervals |
| `diagnostics.py`, `angle_diagnostics.py` | Exact discrete Gaussian population calculations |
| `accounting.py`, `artifacts.py` | Operation counts, fresh directories, hashes and provenance |
| `pilot.py`, `angle_study.py`, `repair_study.py` | The three bounded experiment runners |
| `plotting.py`, `comparison.py`, `angle_comparison.py`, `repair_report.py` | Figures and curated evidence |
| `renoise.py`, `renoise_report.py` | Paired noise ablations, bootstrap and export for the repair runner's `--renoise` mode |
| `angle_budget.py`, `angle_budget_check.py`, `angle_budget_report.py` | Angular scan, independent threshold checks and export |
| `cli.py` | Main CLI and numerical-library thread setup |

Configs live in `configs/`; numerical and integration tests live in `test/`.
The [running guide](RUNNING.md) contains verified setup, test and experiment commands.

## Sampler interfaces

Samples have shape `(n,d)`. Geometry and references use NumPy arrays with an explicit
dtype. Samplers receive a velocity provider, source array, step count, batch size
and relevant constraints. Results carry samples, costs and index-selected traces.

M0 integrates the velocity ODE. M1 projects the completed M0 outputs and charges
shared upstream work. M3 predicts, corrects and reinterpolates endpoints with the
original source. M5 uses that loop with finite family sweeps. An explicit correction
callback supports the two-plane repair and residual-adaptive projection.

F0 adds local isotropic uncertainty and refreshes source noise each step. With an
exact affine correction, projecting a randomized endpoint gives the same update
as projecting its mean and adding tangent noise. Its finite-split variants retain
the residual from approximate local conditioning.

Two-plane acceleration uses two full sweeps and angle-aware extrapolation. It
validates independent normals, computes a stable sin² denominator, and resets
for every new endpoint problem. Residual stopping uses a constraint-derived
singular-value bound and records cap exhaustion.

## Validation

The current suite has 50 passing tests, including paired noise and repeat checks. It covers conditional moments and support,
Euclidean/covariance-aware corrections, oracle identities, ODE refinement,
projection geometry, fixed-intersection invariance, split convergence, exact
population recurrences, normal-to-tangent feedback, failure retention, budgets,
artifacts and tiny 2D/4D training/reload/inference.

For new samplers, check the update algebra and limiting controls before research
runs. Compare oracle and learned behavior with shared sources and fixed checkpoints.
Use validation for choices, then freeze fresh confirmation settings. Record any
selected scope extension in [DECISIONS.md](DECISIONS.md).

## Artifact contract

Each run creates a new directory under `local/` containing resolved configuration,
seeds, versions/build/device/dtype/threads, source hashes, checkpoint/reference
hashes, status, inputs, pre/post outputs, finite masks, traces, metrics and costs.
Failures and exhausted budgets remain in the record. Timings run sequentially.

Keep feasibility and conditional fidelity separate. Compute fidelity on all finite
attempts and report that population. Charge any terminal correction separately.
Report model/oracle calls and examples, projections, sweeps, residual checks,
extrapolation, derivatives, solves, reference construction and wall time. Logical
stored-array bytes describe artifact storage; peak memory requires measurement.

Curate compact figures/tables under `docs/experiments/`, add the study to its index,
and update the [project report](../PROJECT_REPORT.md). Historical protocols and
technical chronology are indexed in the [archive](../archive/README.md).
