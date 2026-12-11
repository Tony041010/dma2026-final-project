# Verified commands

From the independent project root, with the project environment activated.
No training is required; learned confirmation reuses the frozen 4D checkpoint.
Each research command creates a new raw directory and runs samplers sequentially.

```bash
python -m continuous_constraints.repair_study --config configs/repair_validation4d.toml --output local/runs
python -m continuous_constraints.repair_study --config configs/repair_confirmation4d.toml --checkpoint local/runs/20261211T114827936681Z-train-a93d152d/checkpoint.pt --output local/runs
```

The validation command is oracle-only. Confirmation first runs both Gaussian
oracle controls, then the learned rho=.9 cases. The checkpoint must be the
compatible 4D model; optional CPU PyTorch must be installed for learned inference.
All device/dtype/batch/thread/seed settings are explicit in the TOML files.
Other angles/targets can be configured, but the extrapolation supports exactly
two independent affine hyperplanes and guards near-parallel normals.

Regenerate the curated CSV/JSON/figures from the retained runs:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib python -m continuous_constraints.repair_report --validation local/runs/20261211T121333176393Z-split-repair-a1475834 --confirmation local/runs/20261211T121526455721Z-split-repair-5c95f77a --output docs/experiments/split-repair
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib python -m unittest discover -s test -v
```

Final verification: 42 tests pass without skips, log
`local/test/repair-final-tests.log`. Research confirmation contains twelve cases
and no nonfinite outputs or failed linear solves. Capped adaptive projection
failures remain visible in metrics/costs. In this WSL session, the existing ignored
CPU dependency installation was placed on PYTHONPATH to reduce third-party symlink
import overhead. This does not import the enclosing project, its package or weights;
a normal installed environment can use the commands above directly.
