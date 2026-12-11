# Conditional sampling with frozen flow matching

This project studies how inference-time equality constraints affect samples from
a frozen flow-matching model. Synthetic Gaussian data provide exact conditional
references for measuring feasibility, distributional fidelity and computational cost.

The completed studies cover a 2D Gaussian example, a 4D constraint-angle experiment,
and a failure-analysis/repair follow-up. The implementation has 42 passing tests.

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
commands for tests, training and all three studies.

Source code lives in `src/continuous_constraints/`, numerical tests in `test/`,
configs in `configs/`, and ignored raw runs/checkpoints in `local/`.
