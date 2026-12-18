# Reproduce Experiments A and B

Run sequentially at the repository root. Reuse the matching frozen model
from the [previous study](../sweep-schedule/commands.md). Replace the paths
below with the newly printed directories and use a fresh report destination
if keeping the curated copy unchanged.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/local/cache/matplotlib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -s test
python3 -m continuous_constraints.sensitivity --config configs/sensitivity.toml --checkpoint local/runs/20261215T035323861194Z-train-e563885c/checkpoint.pt
python3 -m continuous_constraints.sweep_schedule --config configs/sensitivity.toml --checkpoint local/runs/20261215T035323861194Z-train-e563885c/checkpoint.pt --validation local/runs/20261215T054645758820Z-sensitivity-5590e0db
python3 -m continuous_constraints.sensitivity_report --validation local/runs/20261215T054645758820Z-sensitivity-5590e0db --study local/runs/20261215T054746991476Z-schedule-db088763 --output docs/experiments/sensitivity
```

The last command audits the saved populations and regenerates both figures,
curve data, per-pool metrics, summary and run index. The narrative is maintained
separately. All raw runs use new directories.
