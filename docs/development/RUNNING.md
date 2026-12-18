# Running guide

[Documentation map](../README.md) · [Project report](../PROJECT_REPORT.md)

Commands run from the project root. This guide covers setup, verification,
training, experiment execution and saved artifacts.

## Setup

Use Python 3.11 or newer. From this folder, on Linux/WSL/macOS:

```bash
python3 -m venv --system-site-packages local/venv
source local/venv/bin/activate
python -m pip install --no-build-isolation -e .
```

This creates a project environment and installs the editable package. The
`--system-site-packages` option permits reuse of installed numerical dependencies. The
build needs setuptools >=68 and wheel. Dependencies are NumPy >=1.24 and
Matplotlib >=3.6; pip needs network access if required packages are missing.
A fully isolated environment is also suitable when those dependencies are installed.

The verified development setup used Python 3.12, NumPy 1.26.4, Matplotlib 3.6.3,
and setuptools 68.1.2. All commands below assume the environment is activated
and the working directory is this project root.

## Validate and test without running the pilot

```bash
continuous-constraints --help
continuous-constraints check-config --config configs/pilot_gaussian2d.toml
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s test -v
```

`check-config` prints validated settings without sampling or creating a run.
Tests cover analytic conditionals, Matheron versus Euclidean correction, oracle
identities, ODE refinement, sampler semantics, FLOWER's local zero-noise limit,
random-stream reproducibility, failure retention, costs, and CLI/artifact contracts.
The test suite uses Python's standard-library unittest; no test dependency is needed.
Integration tests execute tiny temporary sampling checks.

## Tiny end-to-end smoke check

```bash
continuous-constraints smoke --output local/test
```

This runs two tiny settings with 12 sources, 24 reference draws, four steps,
and eight bootstrap resamples. It checks packaging, samplers, metrics, plots,
and saved artifacts.
Each invocation creates a fresh directory and prints its location.

The equivalent module entry point is:

```bash
python -m continuous_constraints check-config
```

## Run the Gaussian oracle pilot

This command runs the selected four-setting oracle pilot and saves fresh artifacts:

```bash
continuous-constraints run --config configs/pilot_gaussian2d.toml --output local/runs
```

It runs sequentially on CPU, using:

- Correlated standard bivariate Gaussian data, with `rho` in `{0, 0.9}`.
- Equality `U=b`, with `b` in `{0, 2}`. The true target is
  `U=b, V ~ N(rho*b, 1-rho²)` under the Euclidean residual-tube limit.
- 512 shared initial Gaussian sources, 2,000 independent reference samples,
  32 steps, float64, batch size 128, and one numerical-library thread.
- 16/64-step refinement only at `rho=0.9, b=2`.
- Targeted identity-reinterpolation diagnostics at both correlations and `b=2`.
- Paired bootstrap intervals and matched-size reference noise floors.

Edit the TOML file to change sample counts, settings, refinement steps, tolerances,
and bootstrap repeats. Set `bootstrap=0` to disable intervals, or
`refinement_steps=[]` to disable refinement. Runtime overrides are supported:

```bash
continuous-constraints check-config --threads 1 --batch 64 --seed 123 --dtype float64 --device cpu
```

The CLI sets BLAS/OpenMP thread environment variables before importing NumPy.
Only CPU is supported; float32 is available for explicit numerical sensitivity
checks. Choose a tolerance appropriate to dtype; the default `1e-10` is for float64.
Python API users must set their numerical-library thread environment before
importing NumPy themselves.

## Implemented methods

| ID | Update | Interpretation |
|---|---|---|
| M0 | Explicit Euler FM ODE integration on `[0,1]` | Unconditional baseline |
| M1 | Euclidean projection of exactly the completed M0 samples | Terminal baseline; shares M0 work |
| M3-base | Endpoint mean → joint projection → original-source reinterpolation | Simplified PCFM/ECI-inspired variant |
| M5 | M3 loop with finite ordered per-family projection sweeps | 4D angle-study variant |
| F0 | Endpoint mean → locally conditioned uncertainty → fresh-noise interpolation | FLOWER-noiseless-affine, `gamma=1` |
| R0 | Direct analytic conditional draws | Privileged reference control |
| R1 | True-covariance Matheron correction of true Gaussian draws | Privileged exact Gaussian control |
| M3-unsteered | Identity correction inside M3's loop | Targeted sampler-change diagnostic |

M0/M1 and M3 are separate sampler families. The endpoint predictor returns a conditional mean. F0 preserves fresh
independent uncertainty/source noise each iteration and never inserts the true
Gaussian covariance into its local correction. Its conditional-fidelity measurements are retained in the study reports.

F0 follows the declared affine zero-noise limit of
[FLOWER v2, §3 and Algorithm 1](https://arxiv.org/html/2509.26287v2), specified in
`docs/archive/PILOT.md`. Positive-noise formulas provide a local-limit test helper.

## Train and evaluate the small FM

PyTorch is optional for oracle-only work. To install learned-model support:

```bash
python -m pip install --no-build-isolation -e '.[learned]'
```

Train an unconditional model (the default is the initial 2,000-update budget):

```bash
continuous-constraints train --config configs/train_gaussian2d.toml --output local/runs
```

The validation-selected extended run uses:

```bash
continuous-constraints train --config configs/train_gaussian2d_extended.toml --output local/runs
```

Each training command prints a new directory containing `checkpoint.pt`, validation
arrays, configuration/provenance, losses, generation-validation diagnostics, and
`training.png`. The extended config runs 10,000 updates and freezes the checkpoint
with minimum independent validation velocity-regression MSE. It does not select
weights from conditional steering results. Training draws are unconditional;
constraints/target values are never network inputs.

Use the printed checkpoint path for every method and target. For example, the
retained model from this study is:

```bash
continuous-constraints run --config configs/learned_gaussian2d.toml --checkpoint local/runs/20261211T093341108754Z-train-6d272e62/checkpoint.pt --output local/runs
```

For a new independent held-out pool, run both commands sequentially with the
same configuration/seed (replace the checkpoint path after your own training):

```bash
continuous-constraints run --config configs/confirm_gaussian2d.toml --output local/runs
continuous-constraints run --config configs/confirm_gaussian2d.toml --checkpoint local/runs/20261211T093341108754Z-train-6d272e62/checkpoint.pt --output local/runs
```

`run` without `--checkpoint` uses the analytic unconditional oracle. With a
checkpoint it uses frozen MLP velocities, rejects incompatible data rho, and
records checkpoint hashes and separate learned-model calls/examples. Initial
sources, references, and F0 random streams match across these paired runs.
Float64 sampler states/projection are kept separate from float32 MLP arithmetic.

Training uses CPU, explicit seed/threads/dtype, fresh synthetic pairs, and a
64x64 SiLU network. Validation generation is independent of experiment sources.
The standard test suite includes tiny train/save/reload/inference checks when
PyTorch is installed; it skips that optional test otherwise.

## Run the 4D fixed-intersection study

The second study holds x1=x2=2 fixed while rotating the supplied constraint
representation through 90/45/15/5 degrees. M5 uses 1/2/4/8 complete alternating
sweeps. The oracle screen includes rho=0 independence and rho=.9 correlation,
256 sources, 32 steps, and a difficult-angle refinement check:

```bash
python -m continuous_constraints check-angle-config --config configs/angle_gaussian4d.toml
python -m continuous_constraints angles --config configs/angle_gaussian4d.toml --output local/runs
```

Train a new unconditional 4D model; a 2D checkpoint is incompatible:

```bash
python -m continuous_constraints train --config configs/train_gaussian4d.toml --output local/runs
```

After validation selection/freeze, run paired 2,000-source/10,000-reference
confirmation sequentially. The retained study checkpoint is shown below; use
the printed checkpoint path if you train a new model:

```bash
python -m continuous_constraints angles --config configs/confirm_gaussian4d.toml --output local/runs
python -m continuous_constraints angles --config configs/learned_gaussian4d.toml --checkpoint local/runs/20261211T114827936681Z-train-a93d152d/checkpoint.pt --output local/runs
```

Outputs retain all attempts, supplied/canonical residuals, both free coordinates,
full tangent covariance, sliced W1/energy, pre/post terminal correction, paired
intervals, exact privileged oracle populations, traces, costs and figures. Main
results at 5 degrees/64 steps: learned M3 sliced W1=.519, M5-S8=1.182, F0=.067;
M5 becomes feasible after a terminal solve but its free-coordinate error persists.
The angle study measures this finite-sweep feedback effect.
Full results and verified report-regeneration commands are in
[the second-study report](../experiments/4d-angle-study/README.md) and its
[commands](../experiments/4d-angle-study/commands.md).

## Analyze and repair finite alternation

The follow-up separates near-parallel projection error from the surrounding
sampler's conditional bias. Two accelerated family sweeps exactly recover joint
projection for these two affine hyperplanes. Using the same repair with F0's
uncertainty/fresh-source loop recovers joint F0. No retraining is needed:

```bash
python -m continuous_constraints.repair_study --config configs/repair_validation4d.toml --output local/runs
python -m continuous_constraints.repair_study --config configs/repair_confirmation4d.toml --checkpoint local/runs/20261211T114827936681Z-train-a93d152d/checkpoint.pt --output local/runs
```

On fresh held-out learned samples at 5 degrees/64 steps, sliced W1 is 1.194 for
fixed eight-sweep M5, .521 after geometric repair, and .058 with repaired F0.
The accelerated variants are feasible; their outputs match the joint controls.
The direct joint solve remains cheaper in this small affine problem. The classical
formula applies to two hyperplanes and amplifies roundoff at tiny angles. See the
[derivation](../experiments/split-repair/analysis.md),
[results and figures](../experiments/split-repair/README.md), and
[verified commands](../experiments/split-repair/commands.md).

## Run the 4D source refresh study

The [verified commands](../experiments/renoise/commands.md) use the repair
runner with `--renoise`, independent validation and confirmation configs, and
the same frozen 4D checkpoint. The export command checks source and reference
hashes and writes the CSV, control summaries, run index and sample figure.

## Run the 5° angle scan

Follow the [verified study commands](../experiments/angle-budget/commands.md) for
the sweep grid, independent boundary checks and report export.

## Run the fixed-budget scheduling study

Use the [sequential commands](../experiments/sweep-schedule/commands.md)
for the main comparison, independent follow-up and saved-sample audit.

## Measure perturbation sensitivity and allocate sweeps

Use the [verified commands](../experiments/sensitivity/commands.md) for
the validation probes, fresh paired comparisons and figure export.

## Run CIFAR-10 reconstruction

The [CIFAR-10 commands](../experiments/cifar-ppr/commands.md) cover the binary
dataset, CPU CNN training, calibration, PPR comparisons and figure export.
Use the explicit validation directory when running the held-out comparison.

## Compare CIFAR-10 experiments C and D

Use the [C/D commands](../experiments/cifar-cd/commands.md) with the same
frozen CNN. Separate calibration and held-out runs precede the QR audit
and figure export.

## Read the outputs

Each new run contains:

```text
config.json                 Resolved settings, seed streams, method/target conventions
provenance.json             Source hashes, versions, device, NumPy build, thread environment
source_cost.json            Shared initial-source generation accounting
sources.npy                 Exact common initial sources
status.json                 Running/complete/failed status; completed cases and errors
summary.json                All case summaries
overview.png               Mean/variance errors and empirical W1 across main settings
cost-fidelity.png           Sampler wall time versus empirical W1
refinement.png              Refinement spot check (when selected)
case-00-main/               One setting, with the same contract for later cases
  inputs.npz                Reference, R0/R1, true unconditional draws and noise-floor pools
  M0.npz                    pre/post terminal correction plus finite masks (all methods)
  M0-trace.npz              First index-selected trajectories (where available)
  summary.json              Metrics, input hashes, costs, controls and paired intervals
  density.png               V distribution versus analytic conditional density
  metrics.png               Pre/post moments and residuals
  paired.png                First eight paired indices and state residual traces
```

Trace `time` is the updated state time; `query_time` is the preceding oracle
query time. Raw/corrected endpoint estimates have a different meaning from noisy
states. Intermediate noisy states need not satisfy the clean constraint.

Metrics report all attempt counts, nonfinite failures, feasibility fractions over
all attempts, and the finite population on which distribution metrics are defined.
Fidelity is never restricted to feasible samples. Free-coordinate metrics are
paired with canonical distance and ambient sliced W1 so normal error stays visible.
W1 and energy distance are empirical estimates; reference floors show sampling
noise. Bootstrap intervals condition on the saved reference and F0 random paths;
they exclude reference resampling, fresh-stream variability, and training uncertainty.

Costs include batch oracle and learned-model calls/examples, projection calls/examples, linear
solves/failures, normal draws, and wall time. `cost_incremental` for M1 is only
its projection; `cost_total` includes its shared M0 work. The common post-terminal
correction is a separately charged diagnostic. Setup and reference costs are
separate. Logical stored-array bytes describe the saved arrays. Traces are included in sampler timing; metrics, saving, and plotting are not.
Projection and noise costs are recorded alongside step counts.

Nonfinite arrays remain in NPZ files. Undefined/nonfinite JSON metric values are
`null`, with failure counts retained. A failed run keeps its directory and status;
runs never overwrite one another. Raw output is ignored by Git.

## Code and research guide

```text
src/continuous_constraints/
  gaussian.py, oracle.py       True Gaussian controls and unconditional FM oracle
  model.py, training.py        Optional frozen MLP, validation and checkpointing
  diagnostics.py              Privileged exact discrete-oracle moment recurrences
  comparison.py               Curated matched-run tables and figures
  constraints.py               Affine geometry and stable solves
  sampling.py, flower.py        Selected samplers
  metrics.py, accounting.py    Evaluation and costs
  artifacts.py                 Reproducibility and fresh output directories
  pilot.py, plotting.py        Bounded first comparison and static figures
  angle_study.py               4D angle runner and configured experiments
  angle_metrics.py              Two-free-coordinate fidelity and paired intervals
  angle_diagnostics.py          Exact privileged 4D Gaussian populations
  angle_comparison.py           Curated second-study tables and figures
  split_repair.py               Two-hyperplane extrapolation and residual stopping
  repair_study.py, repair_report.py  Fresh repair experiments and evidence
  cli.py                       Command-line entry point
configs/                       Versioned pilot settings
test/                          Numerical and integration tests
docs/experiments/              Curated evidence, separate from ignored raw runs
```

Read `spec.md`, `docs/archive/PILOT.md`, `docs/research/REFERENCE_MATH.md`, and
`docs/development/IMPLEMENTATION.md` for implementation details. The
[project report](../PROJECT_REPORT.md) records the findings; `docs/development/DECISIONS.md` records scope. `docs/research/RELATED_WORK.md` maps
nearby methods. `docs/research/IDEAS.md` contains unselected hypotheses.

The 4D angle study and M5 alternation are implemented. Mixtures, sphere data,
nonlinear constraints, and additional published comparators remain deferred. Historical discrete results are indexed in the archive.
