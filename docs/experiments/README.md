# Experiment evidence

[Documentation map](../README.md) · [Project report](../PROJECT_REPORT.md)

The studies build on one another:

| Order | Study | Main question | Result |
|---|---|---|---|
| 1 | [2D Gaussian](first-gaussian-study/README.md) | Does feasibility preserve the conditional distribution? | Feasible methods return different conditional means and variances. |
| 2 | [4D angle study](4d-angle-study/README.md) | How does finite splitting affect later model queries? | Residual normal error feeds into free-coordinate bias when the data correlate. |
| 3 | [Failure analysis and repair](split-repair/README.md) | Can we repair the split error? | Two-sweep acceleration recovers joint projection for two hyperplanes; the F0 update further improves fidelity. |
| 4 | [Source refresh and endpoint uncertainty](renoise/README.md) | Which noise choices improve conditional sampling? | Refresh reduced error, endpoint noise restored spread, and finite splitting still biased the result at 5°. |
| 5 | [Angle and sweep budgets](angle-budget/README.md) · [Mean constraint violation](angle-budget/README.md#mean-constraint-violation-mcv) | How many sweeps match joint projection? | Eight sweeps sufficed for free SW₁ from 35° and full feasibility from 80° on the tested grid. |
| 6 | [Fixed sweep allocation](sweep-schedule/README.md) | Which steps need accurate projection? | At 15°, cutting steps 46–54 most affected the free law. Late weighting with a final reserve passed both criteria. |
| 7 | [Sensitivity curves and scheduling](sensitivity/README.md) | Can measured responses guide sweep allocation? | At 15° the online rule reduced Both's distance to joint by 77% versus Combined. A fixed validation schedule captured most of the gain. |
| 8 | [CIFAR-10 reconstruction](cifar-ppr/README.md) | Does the sensitivity rule transfer to PPR image reconstruction? | At 512 sweeps the calibrated rule closely matched joint and achieved 100% feasibility. Offline matched online quality. |
| 9 | [CIFAR-10 C and D](cifar-cd/README.md) | Does sensitivity weighting help on coupled measurements? | It reduced tangent error versus matched flat allocation. At 1,024 sweeps all adaptive draws passed. Joint remained faster. |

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
