# Development handoff

[Documentation map](../README.md) · [Project report](../PROJECT_REPORT.md)

## Current state

Three stages are complete: the 2D Gaussian study, the 4D fixed-intersection angle
study, and the failure-analysis/repair follow-up. The package implements analytic
Gaussian references and unconditional FM oracles, M0/M1/M3/F0, M5 finite splitting,
two-plane acceleration, residual-adaptive splitting, optional MLP training,
metrics, provenance, costs and figures. The final software check has 42 passing
tests: `local/test/repair-final-tests.log`.

Read the [project report](../PROJECT_REPORT.md) for the findings and the
[experiment index](../experiments/README.md) for evidence. The next research
experiment awaits selection. The report proposes larger affine constraint
families as the first computational test.

## Frozen checkpoints

| Setting | Selected update | Run |
|---|---:|---|
| 2D, rho=.9 | 8000 / 10000 | `local/runs/20261211T093341108754Z-train-6d272e62` |
| 4D, rho=.9 | 9800 / 10000 | `local/runs/20261211T114827936681Z-train-a93d152d` |

Both were selected by independent validation velocity MSE and frozen before
learned steering. The repair study reuses the 4D checkpoint.

2D checkpoint SHA256:
`df8826270291771b842bca65356cfaee48e395882ef036ab42eb3356f14c8689`.

4D checkpoint SHA256:
`bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15`.

## Latest result

Fresh confirmation at rho=.9, x1=x2=2, 5 degrees and 64 steps gives learned free
sliced W1 of 1.19403 for eight-sweep M5, .52105 for accelerated M5, and .05787
for accelerated F0. Both accelerated variants are feasible and agree with their
joint counterparts to about 1.1e-13. Acceleration uses four family projections per
endpoint. The direct joint solve remains cheaper in this small affine setting.

The two-plane derivation and feedback recurrence are in
[the repair analysis](../experiments/split-repair/analysis.md).

| Raw evidence | Location |
|---|---|
| 4D angle oracle confirmation | `local/runs/20261211T114907470172Z-angles-oracle-87331e6b` |
| 4D angle learned confirmation | `local/runs/20261211T115058827620Z-angles-learned-b37f3a8d` |
| Repair validation | `local/runs/20261211T121333176393Z-split-repair-a1475834` |
| Repair confirmation | `local/runs/20261211T121526455721Z-split-repair-5c95f77a` |

Study `run-index.json` files locate the other runs. Each run retains its resolved
configuration, seed streams, source/reference/checkpoint hashes, costs, failures,
outputs and provenance. Metadata errata are stored alongside the affected runs.
All inspected confirmation pools now belong to the historical evidence. Select
fresh pools for future confirmation.

## Working conventions

- Work in this independent package with explicit CPU/device, dtype, threads, batch
  and seeds. Existing experiments use CPU.
- Keep one frozen checkpoint per training setting/seed and share sources across
  compatible methods. Use validation for tuning.
- Record changes to research scope in [DECISIONS.md](DECISIONS.md).
- Retain raw runs under fresh ignored `local/` directories and curate reports in
  `docs/experiments/`.
- Write findings directly. Keep method definitions, information access and measured
  limitations precise. Consolidate interpretation limits in the relevant report.
- Proceed within the selected task scope. Training and execution of the completed
  Gaussian studies were authorized; future proposals await selection.

## Reading order for further work

1. [AGENTS.md](../../AGENTS.md) and [spec.md](../../spec.md).
2. [Project report](../PROJECT_REPORT.md) and [decisions](DECISIONS.md).
3. [Implementation guide](IMPLEMENTATION.md) and [running guide](RUNNING.md).
4. [Reference math](../research/REFERENCE_MATH.md) and relevant primary algorithms
   from [related work](../research/RELATED_WORK.md).
5. The selected study's protocol, commands and raw provenance.
