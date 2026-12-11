# Documentation map

Start with the [project report](PROJECT_REPORT.md). It covers the data, methods,
results, conclusions and possible next steps in one place.

## Reading paths

| What you want to do | Reading order |
|---|---|
| Understand the project | [Project report](PROJECT_REPORT.md) → [experiment evidence](experiments/README.md) |
| Reproduce a result | [Running guide](development/RUNNING.md) → the study's `commands.md` |
| Understand the mathematics | [Specification](../spec.md) → [reference mathematics](research/REFERENCE_MATH.md) → [repair derivation](experiments/split-repair/analysis.md) |
| Extend the implementation | [Handoff](development/HANDOFF.md) → [implementation guide](development/IMPLEMENTATION.md) → [decisions](development/DECISIONS.md) |
| Explore a research direction | [Report's future steps](PROJECT_REPORT.md#4-what-are-possible-future-steps) → [related work](research/RELATED_WORK.md) → [candidate ideas](research/IDEAS.md) |
| Trace earlier project choices | [Archive index](archive/README.md) |

## Directory hierarchy

```text
docs/
  README.md                 Navigation and reading paths
  PROJECT_REPORT.md         Main account of the completed work
  experiments/              Study reports, figures, metrics and commands
    first-gaussian-study/   2D feasibility and conditional-fidelity study
    4d-angle-study/         Fixed-intersection angle experiment
    split-repair/           Failure analysis and geometric repair
  research/                 Mathematical and literature references
  development/              Installation, implementation, handoff and decisions
  archive/                  Earlier protocols, plans and historical records
```

Each study's `README.md` explains its result. Its `commands.md` gives reproduction
commands, and `run-index.json` locates the raw artifacts. Read those files as needed
when checking a specific result.
