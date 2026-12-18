# Reproduce the angle and sweep study

Run from the project root on Linux with NumPy, PyTorch and Matplotlib.
Use the checkpoint included in the experiment archive, or train it with
the [earlier training command](../renoise/commands.md) and substitute its path.
Each of the first two study commands prints a fresh directory. Substitute
those directories in the later commands. Use a fresh output directory for
a separate copy of the curated tables. Omit `--update-readme` for an empty
directory. This flag replaces only the two marked tables in the existing study
README. Review the accompanying narrative and timing values after each run.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/local/cache/matplotlib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -s test -v
python3 -m continuous_constraints.angle_budget --config configs/angle_budget.toml --checkpoint local/runs/20261214T122411931830Z-train-e1aa73ee/checkpoint.pt --workers 6
python3 -m continuous_constraints.angle_budget_check --path local/runs/20261215T034139167411Z-angle-budget-13d443f1 --checkpoint local/runs/20261214T122411931830Z-train-e1aa73ee/checkpoint.pt --workers 6
python3 -m continuous_constraints.angle_budget_report --path local/runs/20261215T034139167411Z-angle-budget-13d443f1 --check local/runs/20261215T034250585545Z-angle-check-43b13ba6 --output docs/experiments/angle-budget --update-readme
```

The angle runner times the literal baseline sequentially and then forks
six CPU workers for the grid. Each worker uses a single numerical thread.
The boundary checker independently reruns the crossing points and predecessors.
The report command checks input completeness, comparable metrics, finite counts,
costs and terminal feasibility before exporting evidence.
