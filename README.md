# Conditional sampling with frozen flow matching

This project studies how inference-time equality constraints affect samples from
a frozen flow-matching model. Synthetic Gaussian data provide exact conditional
references for measuring feasibility, distributional fidelity and computational cost.

The completed studies cover a 2D Gaussian example, a 4D constraint-angle experiment,
a failure-analysis/repair follow-up and a [source refresh ablation](docs/experiments/renoise/README.md).
The [angle scan](docs/experiments/angle-budget/README.md) measures the sweeps needed to match joint projection.
With both noises and eight sweeps, mean constraint violation fell from 0.946
at 5° to 5.59 × 10⁻⁷ at 60°. Both angles had 0% feasibility at the 10⁻¹⁰ tolerance.
See the [MCV tables](docs/experiments/angle-budget/README.md#mean-constraint-violation-mcv) for all angles.

The [fixed-budget study](docs/experiments/sweep-schedule/README.md) found the
largest distribution change when cutting sweeps on steps 46–54 of 64 at 15°.
Reserving 380 sweeps for the final step while weighting the late steps achieved
100% feasibility and free SW₁ within 0.01 of joint with 1,920 total sweeps.

The [sensitivity curves](docs/experiments/sensitivity/README.md) show how
individual projection errors affect final free coordinates. At 15°, weighting
sweeps by sensitivity and current residual cut the two-noise sampler's
distance to joint by 77% relative to the previous combined schedule.

The [CIFAR-10 pilot](docs/experiments/cifar-ppr/README.md) tests two hard
observations, block averages and known RGB pixels, with a through-denoiser
PPR update. See [reconstructions](docs/experiments/cifar-ppr/reconstructions.png)
and [sweep allocation](docs/experiments/cifar-ppr/scheduling.png).

[CIFAR-10 experiments C and D](docs/experiments/cifar-cd/README.md) compare
shifted averages and blurred measurements with known pixels, including
calibrated sensitivity curves, reconstruction grids and measured costs.

The implementation has 61 passing tests.

## Start here

| Goal | Read |
|---|---|
| Understand the project, results and next steps | [Project report](docs/PROJECT_REPORT.md) |
| Find the right document | [Documentation map](docs/README.md) |
| Inspect tables, plots and experiment records | [Experiment index](docs/experiments/README.md) |
| Install, run or train | [Running guide](docs/development/RUNNING.md) |
| Understand the research contract | [Specification](spec.md) |

## Quick start

Use Python 3.11 or newer from this folder:

```bash
python3 -m venv --system-site-packages local/venv
source local/venv/bin/activate
python -m pip install --no-build-isolation -e .
continuous-constraints smoke --output local/test
```

The oracle experiments use NumPy and Matplotlib on CPU. Learned-model experiments
also use PyTorch. The [running guide](docs/development/RUNNING.md) gives the verified
commands for tests, training and all nine studies.

Source code lives in `src/continuous_constraints/`, numerical tests in `test/`,
configs in `configs/`, and ignored raw runs/checkpoints in `local/`.
