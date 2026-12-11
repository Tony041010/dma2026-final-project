# Discrete-project lessons retained for the continuous project

These are historical observations from the enclosing `alternating_constraints`
project. They are not continuous-FM results. This summary is self-contained so
moving the new folder does not erase the reasoning behind the decision.

## Original question and evidence

The discrete state machine alternated count protection, count release to seek
connectivity, and connectivity protection while restoring count. Tests/traces
confirmed actual constraint release and protected-support invariants. That was
mechanical correctness, not evidence of an inference advantage.

On the connected-grid mechanics track, generous budgets gave both fixed count
and alternation nearly perfect validity. Tighter budgets produced mixed rankings.
The cave track added an unconditional learned style prior and stronger controls.

At target count 96 on 16x16 caves:

| Historical setting | Fixed-count DFM | Alternating DFM | Alternating Ising | Source rejection |
|---|---:|---:|---:|---:|
| Nominal 50ms attempt budget | 28.1% | 26.6% | 45.3% | 42.2% |
| Later 24-round screen | 39.1% | 25.0% | 21.9% | 4.7% |

Each table entry repeats 32 shared drafts over two repair seeds, not 64 independent
starting samples. The settings differ in phase budgets and timing; they cannot be
pooled or attributed to one change. Nominal time limits allow atomic overruns.
In the fixed-round screen source rejection used about 5.0ms per attempt versus
60.6ms alternating DFM and 64.1ms fixed count. Equal rounds were not equal compute.
The honest conclusion was no consistent alternation advantage, and cheap strong
baselines mattered.

## Why validity/fidelity became the main question

The four-task discrete screen found exact count easy with the known DP operator,
but local pattern avoidance unexpectedly difficult on dense caves. Forbidding
occupied 2x2 squares conflicted with the source's morphology. Nine source-rejection
outputs were locally valid; four were empty and all had at most ten occupied
cells. This may reflect the genuine conditional source distribution rather than
algorithmic collapse; validity alone did not resolve the question.

Conditional held-out pools were only 1 local, 3 count, 233 connectivity, and 1
paired-task references at the selected count. Reliable fidelity conclusions were
unavailable for the sparse pools. The new continuous project chooses analytic
conditional references and oracle endpoints to make that ambiguity measurable.
The discrete experiments do not imply that a continuous variant will improve.

## Archive locations (historical project root)

```text
spec.md
docs/REPORT.md
docs/cave-pilot.md
docs/experiments/constraint-screen16/README.md
docs/experiments/constraint-screen16/analysis.md
docs/experiments/constraint-screen16/constraint-screen16.json
local/runs/train-cave16-pilot/best.pt
```

These are archival file places, not dependencies to import/copy. The new project
has no usable continuous checkpoint. Source document hashes are in
`source-index.json`; the original continuous draft is preserved verbatim as
`continuous-draft.md`. Do not silently rewrite history to make V3 look validated.
