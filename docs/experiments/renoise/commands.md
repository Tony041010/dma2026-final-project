# Reproducing the source refresh ablation

Run from the project root with Python 3.11+, NumPy, PyTorch and Matplotlib.
Each run prints a new directory. Substitute those paths for the three recorded
paths below. The bundled checkpoint can also be reused without training.
Use a fresh report output directory when keeping the curated files unchanged.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/local/cache/matplotlib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -s test -v
python3 -m continuous_constraints train --config configs/train_gaussian4d.toml --output local/runs
python3 -m continuous_constraints.repair_study --renoise --config configs/renoise_validation4d.toml --output local/runs
python3 -m continuous_constraints.repair_study --renoise --config configs/renoise_confirmation4d.toml --checkpoint local/runs/20261214T122411931830Z-train-e1aa73ee/checkpoint.pt --output local/runs
python3 -m continuous_constraints.renoise_report --validation local/runs/20261214T122521619469Z-renoise-ed464f3d --confirmation local/runs/20261214T122619326980Z-renoise-57021d5a --output docs/experiments/renoise
```

The recorded run used CPU, one numerical thread, NumPy 2.4.3 and PyTorch
2.10.0+cu128. Raw runs include environment metadata, resolved configurations,
costs, reference arrays and hashes, traces, pre/post outputs and failure records.
Only the study invoked with `--renoise` enables the factorial grid. The older
repair study remains available via the default command.
