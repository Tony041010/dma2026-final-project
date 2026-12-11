# Experiment evidence

[Documentation map](../README.md) · [Project report](../PROJECT_REPORT.md)

The studies build on one another:

| Order | Study | Main question | Result |
|---|---|---|---|
| 1 | [2D Gaussian](first-gaussian-study/README.md) | Does feasibility preserve the conditional distribution? | Feasible methods return different conditional means and variances. |
| 2 | [4D angle study](4d-angle-study/README.md) | How does finite splitting affect later model queries? | Residual normal error feeds into free-coordinate bias when the data correlate. |
| 3 | [Failure analysis and repair](split-repair/README.md) | Can we repair the split error? | Two-sweep acceleration recovers joint projection for two hyperplanes; the F0 update further improves fidelity. |

For each study:

- `README.md`: results, plots, settings, interpretation and scope.
- `commands.md`: verified commands.
- `metrics.csv`: pre/post measurements and costs.
- `run-index.json`: locations of retained raw runs.

The repair study also has a [mathematical derivation](split-repair/analysis.md).
Raw arrays, checkpoints, provenance, detailed traces and failure records are kept
under ignored `local/runs/` directories.

Earlier protocols and implementation smoke records are in the
[archive](../archive/README.md).
