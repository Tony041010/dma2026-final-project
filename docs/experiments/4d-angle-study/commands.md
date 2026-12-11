# Verified commands

From the project root with the independent environment activated and optional
CPU PyTorch available. The research commands ran sequentially; each creates a
new raw directory and never overwrites an existing run. Full dependency/runtime
information and source hashes are saved in each run's provenance.json.

```bash
python -m continuous_constraints check-angle-config --config configs/angle_gaussian4d.toml
python -m continuous_constraints angles --config configs/angle_gaussian4d.toml --output local/runs
python -m continuous_constraints train --config configs/train_gaussian4d.toml --output local/runs
```

The retained screen used the recorded earlier rho-index stream convention.
Repeating the screen with the final code uses stable rho tokens, so its random
references/F0 streams differ from that earlier screen. Exact configurations and
source hashes for both versions are retained; screen data are not held-out data.

After inspecting only training/validation and freezing the selected checkpoint:

```bash
python -m continuous_constraints angles --config configs/confirm_gaussian4d.toml --output local/runs
python -m continuous_constraints angles --config configs/learned_gaussian4d.toml --checkpoint local/runs/20261211T114827936681Z-train-a93d152d/checkpoint.pt --output local/runs
```

Regenerate the curated CSV/JSON/figures from the saved runs:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib python -m continuous_constraints.angle_comparison --oracle local/runs/20261211T114907470172Z-angles-oracle-87331e6b --learned local/runs/20261211T115058827620Z-angles-learned-b37f3a8d --training local/runs/20261211T114827936681Z-train-a93d152d --screen local/runs/20261211T114402790652Z-angles-oracle-5cfa0722 --output docs/experiments/4d-angle-study
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib python -m unittest discover -s test -v
```

In this session only, missing third-party dependency files were restored from
local cached wheels under /tmp and exposed through the existing ignored environment.
Research training/testing used that third-party directory on PYTHONPATH to reduce
WSL symlink import overhead. No enclosing package/checkpoint was imported. The
standard install procedure in README is sufficient in a normal environment.
