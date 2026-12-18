# Where should 1,920 projection sweeps go?

[Project report](../../PROJECT_REPORT.md) · [Commands](commands.md) · [Summary](summary.csv) · [Per-pool metrics and schedules](metrics.csv) · [Run index](run-index.json)

**Spend more on steps 46–54 to preserve the free distribution, and reserve
work for step 64 if strict feasibility matters.** At 15°, these choices
together passed both tests in all three fresh pools for both samplers.
Among the five original schedules, increasing the sweep count was closest
to joint in all 18 comparisons across angles, samplers and seeds.

![Effect of reallocating each window's sweeps and the observed schedules at 15 degrees](windows.png)

## Main comparison at 15°

Each entry averages three paired pools of 2,000 samples before any extra
correction. Both uses endpoint uncertainty and fresh source noise. Original
uses the fixed initial source with no endpoint noise. SW₁ uses 16 directions
in the two free coordinates. **To joint** compares each split law with the
corresponding joint sampler on matched inputs. **To truth** compares with
10,000 independent true conditional samples. Lower is better for both.
MCV is mean Euclidean distance to the intersection. Pass requires both
canonical distance and supplied residual norm ≤ 10⁻¹⁰ per attempt.

| Both | SW₁ to joint | SW₁ to truth | MCV | Pass |
|---|---:|---:|---:|---:|
| Uniform | 0.01231 | 0.07582 | 2.48e-3 | 0% |
| Increasing | 0.00345 | 0.07342 | 5.89e-4 | 0% |
| Decreasing | 0.08103 | 0.11828 | 2.01e-2 | 0% |
| Middle-heavy | 0.07926 | 0.11684 | 2.01e-2 | 0% |
| Adaptive | 0.01946 | 0.07864 | 5.90e-4 | 0% |
| Reserve | 0.01231 | 0.07582 | 8.10e-13 | 100% |
| Joint control | 0 | 0.07276 | 8.65e-16 | 100% |

| Original | SW₁ to joint | SW₁ to truth | MCV | Pass |
|---|---:|---:|---:|---:|
| Uniform | 0.01414 | 0.53083 | 3.17e-3 | 0% |
| Increasing | 0.00390 | 0.52417 | 6.36e-4 | 0% |
| Decreasing | 0.09478 | 0.58736 | 4.16e-2 | 0% |
| Middle-heavy | 0.09338 | 0.58675 | 4.16e-2 | 0% |
| Adaptive | 0.01859 | 0.53220 | 6.50e-4 | 0% |
| Reserve | 0.01414 | 0.53083 | 1.04e-12 | 100% |
| Joint control | 0 | 0.52215 | 8.58e-16 | 100% |

For Both, increasing reduced distance to joint by 72% relative to uniform.
The improvement against truth was smaller, 0.00146–0.00345 across the
three paired pools. Original retains substantial bias even with exact projection.

## Which steps matter?

Each window experiment reduces nine steps from 30 to 18, adds two sweeps to
each of the other 54 nonterminal steps and keeps step 64 at 30. Each row
moves the same 108 sweeps. The figure shows changes relative to uniform.
Thin lines show individual pools. The table gives absolute distances.

| Steps cut | Both to joint | Original to joint | Both to truth |
|---|---:|---:|---:|
| 1–9 | 0.01051 | 0.01213 | 0.07522 |
| 10–18 | 0.01051 | 0.01213 | 0.07522 |
| 19–27 | 0.01051 | 0.01213 | 0.07522 |
| 28–36 | 0.01055 | 0.01215 | 0.07523 |
| 37–45 | 0.01414 | 0.01480 | 0.07664 |
| 46–54 | 0.02588 | 0.02776 | 0.08143 |
| 55–63 | 0.01499 | 0.02007 | 0.07663 |

The 46–54 cut caused the greatest departure from joint in all six paired
comparisons. Cutting the first 27 steps one window at a time freed work for
later queries. These interventions measure the net effect of reallocating work.
They do not identify a unique optimal step or establish zero early influence.

The fixed-endpoint [affine identity](../../research/REFERENCE_MATH.md#7-what-terminal-split-projection-can-change-in-the-affine-case)
explains the special role of step 64. Its sweeps only change normal coordinates.
Earlier residuals can affect free coordinates through subsequent model calls.
Adaptive spent just 22.4 sweeps per step on average over 46–54 with Both.
Its final MCV nearly matched Increasing, yet its distance to joint was 5.6 times larger.

## Independent follow-up at 15°

After seeing the first results we froze a combined allocation of **10, 15,
50 and 380** sweeps on steps **1–21, 22–43, 44–63 and 64**. We repeated
four controls on three new pools. Success requires a worst-pool SW₁ to joint
≤ 0.01 and a 100% pass rate in every pool before terminal repair.

| Sampler | Schedule | Mean to joint | Worst to joint | Mean to truth | MCV | Pass |
|---|---|---:|---:|---:|---:|---:|
| Both | Uniform | 0.01234 | 0.01256 | 0.07445 | 2.49e-3 | 0% |
| Both | Increasing | 0.00345 | 0.00351 | 0.07244 | 5.94e-4 | 0% |
| Both | Reserve | 0.01234 | 0.01256 | 0.07445 | 8.15e-13 | 100% |
| Both | **Combined** | **0.00574** | **0.00579** | **0.07306** | **6.88e-14** | **100%** |
| Original | Uniform | 0.01432 | 0.01459 | 0.53533 | 3.18e-3 | 0% |
| Original | Increasing | 0.00394 | 0.00400 | 0.52856 | 6.39e-4 | 0% |
| Original | Reserve | 0.01432 | 0.01459 | 0.53533 | 1.04e-12 | 100% |
| Original | **Combined** | **0.00558** | **0.00570** | **0.52887** | **7.41e-14** | **100%** |

Joint truth scores were 0.07193 and 0.52650 respectively. Combined traded
some distribution accuracy relative to Increasing for strict feasibility.
The maximum canonical distance across its 12,000 attempts was 3.70e-13 or less.

## Protocol and costs

- Frozen 4D learned model, ρ = 0.9, paired coordinates (1,3) and (2,4).
  The supplied residual is (x₁−2, cos θ (x₁−2) + sin θ (x₂−2)).
  Each matrix has rank two. In the zero-width Euclidean residual tube limit,
  the true Gaussian conditional has free law N((1.8,1.8), 0.19 I).
  Ambient support is full. Conditional support is the plane x₁=x₂=2.
- Main seeds 20261910/20/30, follow-up 20261940/50/60. Sources, references
  and compatible noise streams are paired within each pool. Independent
  reference checks ranged from 0.01058 to 0.01930. These measure sampling
  variability against truth. The paired joint comparison shares random paths.
- Split schedules use 21/22/21 steps. Uniform uses 30 throughout, Increasing
  10/30/50 and Decreasing 50/30/10. Middle-heavy uses 10 outside the middle
  block, 50 at its two edges and 70 on the inner 20 steps. Reserve uses
  15 on steps 1–21, 30 on 22–63 and 345 at step 64.
- Adaptive measures the batch mean supplied residual norm after one paid
  sweep. Divide by the geometric mean of past measurements, flooring each
  at 10⁻¹⁵. Use ratio one initially. Add 15 times the natural log ratio to
  the remaining average budget including this step, round and clamp to
  10–50 while keeping that range attainable for every future step.
  The first sweep counts toward this allocation. No future inputs are used.
- Each split run executed 1,920 literal ordered sweeps, 3,840 batched family
  solves, 64 network calls and 128,000 model examples. Adaptive added 64
  residual evaluations. No oracle calls, VJPs or JVPs. Joint uses 64 stacked
  solves. Single-threaded CPU, full batch, float64 states, float32 network.
  Median Both times pooled over available cases were 0.240 s uniform,
  0.241 s increasing, 0.249 s adaptive and 0.079 s joint. Timings include
  traces and exclude setup, metrics, reference generation and optional repair.
- All 198 runs retained every attempt. No nonfinite outputs or failed solves.
  A separately timed extra joint solve made every output feasible, preserving
  free coordinates exactly. The export checks saved coordinates, costs,
  hashes, rank and both SW₁ scores. See the per-pool CSV for all 64 counts.

## Scope

The concentration of sensitivity was measured at 15° with one checkpoint
and 64 steps. For Both, Increasing reduced mean distance to joint from
0.05761 to 0.02588 at 10° and from 0.00218 to 0.00033 at 20°. At 10° even
Reserve had 0% feasibility. Combined was only tested at 15°. These results
cover one adaptive rule and three sampling repeats per setting. Joint remains
faster on these two planes.
