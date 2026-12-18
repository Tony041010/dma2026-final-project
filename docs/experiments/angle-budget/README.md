# How many alternating sweeps are enough?

[Project report](../../PROJECT_REPORT.md) · [Commands](commands.md) · [Summary](summary.csv) · [All runs](metrics.csv) · [Independent checks](boundaries.csv) · [Run index](run-index.json)

**For these two planes, use joint projection when it is available.** It was
faster at the eight-sweep baseline, met the equality tolerances for every
sample and avoided large conditional errors at small angles. With both
noise sources enabled, eight alternating sweeps matched the free distribution
within 0.01 from 35° onward. Full feasibility at eight sweeps started at 80°.

![Conditional error by angle and convergence of the free-coordinate output distributions](comparison.png)

The 2026-12-15 rerun used the previous checkpoint and the same three sampling
seeds. All previously reported distances, feasibility rates and sweep thresholds
were reproduced. The tables now include mean constraint violation (MCV).

## How to read the comparison

- The frozen 4D model uses ρ = 0.9 and 64 steps. All angles keep x₁ = x₂ = 2.
  The zero-width Euclidean residual tube gives the same true Gaussian conditional
  on this plane, with free mean (1.8, 1.8) and covariance 0.19 I. Ambient support
  is all of 4D space. The conditional support is the plane.
- Each of three independent pools has 2,000 source samples and 10,000 true
  conditional references. Each pool shares inputs and role-specific random draws
  across compatible methods and angles. The independent reference checks scored
  0.0144–0.0167. The same checkpoint was used throughout. These are sampling
  repeats with a single training seed. We used a full batch of 2,000.
- **Error to truth** is mean 16-direction free SW₁ to the matched conditional
  reference, averaged across the three pools. Lower is better. Joint error stays
  at 0.077235 with both noises and 0.526582 with fixed source across all angles.
- **Close to joint** means the direct free SW₁ between alternating and joint
  outputs is at most 0.01 in each pool. This measures agreement between output
  laws. Similar scores against a third distribution can hide differences.
  The 0.01 margin is a chosen practical tolerance. At 5° with both noises,
  margins 0.02, 0.01 and 0.005 give 220, 300 and 380 sweeps.
- **Strict** adds both canonical distance and supplied residual norm ≤ 1e−10
  for every sample before any terminal repair. A terminal joint projection
  made every sample feasible and preserved every free-coordinate SW₁ score.
  All finite attempts enter the metrics. No nonfinite samples or failed solves occurred.

## Mean Constraint Violation (MCV)

MCV measures how far the generated points lie from the intersection in the
original coordinate system. For each angle and method we average the final
distances across all 6,000 samples (three equal pools), before terminal repair.

$$
\mathrm{MCV}=\frac{1}{N}\sum_{i=1}^{N}\sqrt{(x_{i,1}-2)^2+(x_{i,2}-2)^2}.
$$

Lower is better. Each point contributes its own Euclidean distance. The same
plane defines zero distance for all angles. **Feasible** gives the fraction of
points with distance at most $10^{-10}$. The mean and the fraction answer
different questions. For example, at 75° the mean is below this tolerance
even though 38 of the 6,000 samples still exceed it.

## Results across all angles

### Experiment 1. Eight alternating sweeps per step

**Both** enables endpoint uncertainty and fresh source noise. **Fixed** uses
the original source without endpoint noise. SW₁ measures free-coordinate error
to the true reference. **Direct, both** gives the largest free SW₁ to joint
across the three pools. The two MCV columns and feasibility refer to alternating
projection. Across all angles, the largest joint MCV was 1.52 × 10⁻¹⁵ with
both noises and 1.55 × 10⁻¹⁵ with fixed source. [Summary](summary.csv) gives
each joint value.

<!-- baseline:start -->

| Angle | Both SW₁ | Fixed SW₁ | Direct, both | Feasible, both | MCV, both | MCV, fixed |
|---:|---:|---:|---:|---:|---:|---:|
| 5° | 0.769676 | 1.178006 | 0.7443 | 0.00% | 9.455e-01 | 1.380e+00 |
| 10° | 0.336083 | 0.782156 | 0.3122 | 0.00% | 1.596e-01 | 3.088e-01 |
| 15° | 0.155848 | 0.619731 | 0.1257 | 0.00% | 3.160e-02 | 6.750e-02 |
| 20° | 0.097485 | 0.564295 | 0.05502 | 0.00% | 1.085e-02 | 1.958e-02 |
| 25° | 0.080925 | 0.542728 | 0.02513 | 0.00% | 4.804e-03 | 6.954e-03 |
| 30° | 0.077027 | 0.533335 | 0.0111 | 0.00% | 2.207e-03 | 2.677e-03 |
| 35° | 0.076638 | 0.529170 | 0.004532 | 0.00% | 9.298e-04 | 1.013e-03 |
| 40° | 0.076875 | 0.527447 | 0.001621 | 0.00% | 3.375e-04 | 3.492e-04 |
| 45° | 0.077091 | 0.526823 | 0.0004868 | 0.00% | 1.013e-04 | 1.028e-04 |
| 50° | 0.077193 | 0.526635 | 0.0001172 | 0.00% | 2.422e-05 | 2.443e-05 |
| 55° | 0.077226 | 0.526591 | 2.119e-05 | 0.00% | 4.386e-06 | 4.416e-06 |
| 60° | 0.077234 | 0.526583 | 2.698e-06 | 0.00% | 5.594e-07 | 5.631e-07 |
| 65° | 0.077235 | 0.526582 | 2.209e-07 | 0.13% | 4.491e-08 | 4.521e-08 |
| 70° | 0.077235 | 0.526582 | 2.316e-08 | 3.33% | 1.879e-09 | 1.892e-09 |
| 75° | 0.077235 | 0.526582 | 1.443e-09 | 99.37% | 2.871e-11 | 2.891e-11 |
| 80° | 0.077235 | 0.526582 | 1.651e-12 | 100.00% | 7.215e-14 | 7.263e-14 |
| 85° | 0.077235 | 0.526582 | 0 | 100.00% | 0.000e+00 | 0.000e+00 |
| 90° | 0.077235 | 0.526582 | 0 | 100.00% | 1.259e-16 | 1.245e-16 |

<!-- baseline:end -->

![Mean distance by angle before terminal correction](mcv.png)

From 5° through 60° every two-noise sample failed the per-sample tolerance.
Over that range MCV fell from 0.946 to 5.59 × 10⁻⁷. The 0% feasibility rate
alone hides this reduction. At 85° the saved coordinates equal the target
exactly. The small value at 90° is floating-point roundoff.

At 30° the two-noise alternating sampler had a slightly lower mean reference
error than joint (0.077027 vs 0.077235). One pool favored joint and two favored
alternating. At 40° the tiny reduction held in all three pools, yet none of the
eight-sweep outputs met strict feasibility there. These small changes do not
establish a general advantage. With a fixed source the eight-sweep sampler
had higher reference error at the smaller angles. Matching joint still leaves
the underlying sampler's conditional bias.

### Experiment 2. First passing sweep budgets

**Close** and **Strict** count sweeps per step on the 10, 20, … grid.
The first grid value is 10 even if eight sweeps already work. Close requires
direct free SW₁ ≤ 0.01 in all three pools. Strict adds the two per-sample
feasibility tests and yielded the same budget for both sampling methods.
MCV at each budget comes from the independent boundary runs, which evaluate
all three pools at that common sweep count.

<!-- budgets:start -->

| Angle | Close, both | MCV at close, both | Close, fixed | MCV at close, fixed | Strict | MCV at strict, both | MCV at strict, fixed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5° | 300 | 1.947e-03 | 310 | 2.152e-03 | 2710 | 1.952e-11 | 1.965e-11 |
| 10° | 80 | 1.659e-03 | 80 | 1.963e-03 | 680 | 1.690e-11 | 1.701e-11 |
| 15° | 40 | 1.208e-03 | 40 | 1.370e-03 | 300 | 1.756e-11 | 1.767e-11 |
| 20° | 20 | 1.670e-03 | 20 | 1.965e-03 | 170 | 1.275e-11 | 1.283e-11 |
| 25° | 20 | 3.970e-04 | 20 | 4.151e-04 | 110 | 8.064e-12 | 8.117e-12 |
| 30° | 10 | 1.212e-03 | 10 | 1.359e-03 | 80 | 2.141e-12 | 2.155e-12 |
| 35° | 10 | 4.158e-04 | 10 | 4.339e-04 | 60 | 8.985e-13 | 9.045e-13 |
| 40° | 10 | 1.160e-04 | 10 | 1.179e-04 | 40 | 1.316e-11 | 1.325e-11 |
| 45° | 10 | 2.532e-05 | 10 | 2.554e-05 | 40 | 2.358e-14 | 2.373e-14 |
| 50° | 10 | 4.135e-06 | 10 | 4.163e-06 | 30 | 8.692e-14 | 8.750e-14 |
| 55° | 10 | 4.747e-07 | 10 | 4.778e-07 | 20 | 7.050e-12 | 7.097e-12 |
| 60° | 10 | 3.496e-08 | 10 | 3.519e-08 | 20 | 3.334e-14 | 3.357e-14 |
| 65° | 10 | 1.433e-09 | 10 | 1.442e-09 | 20 | 2.813e-18 | 2.257e-18 |
| 70° | 10 | 2.571e-11 | 10 | 2.588e-11 | 20 | 0.000e+00 | 0.000e+00 |
| 75° | 10 | 1.289e-13 | 10 | 1.297e-13 | 10 | 1.289e-13 | 1.297e-13 |
| 80° | 10 | 1.517e-17 | 10 | 1.606e-17 | 10 | 1.517e-17 | 1.606e-17 |
| 85° | 10 | 0.000e+00 | 10 | 0.000e+00 | 10 | 0.000e+00 | 0.000e+00 |
| 90° | 10 | 0.000e+00 | 10 | 0.000e+00 | 10 | 0.000e+00 | 0.000e+00 |

<!-- budgets:end -->

At 5° with both noises, MCV drops from 0.946 at eight sweeps to 0.00195
at 300 sweeps and 1.95 × 10⁻¹¹ at 2,710 sweeps. Matching the free-coordinate
law leaves a measurable distance to the constraint plane.

## Why the two budgets differ

Each sweep applies the first family projector then the second. With fixed input
each additional sweep shrinks the remaining normal error by cos²(θ). At 5° this
factor is 0.992404. The model sees these residuals at later steps, so we reran
the full 64-step trajectory for every budget. At 5° with both noises, the worst
direct free SW₁ changed from 0.010109 at 290 sweeps to 0.009274 at 300, where
the maximum distance to the plane was still 0.009632. At 2,700 and 2,710 sweeps
the worst distances were 1.0405e−10 and 9.6408e−11 respectively.

The grid uses the finite ordered product (P₂P₁) raised to the requested integer
power in centered normal coordinates. This retains the residual after exactly
that many sweeps. Unit tests compare against the repository's literal projections
through 3,000 sweeps. Each pool stops at its first strict pass. A separate
explicit centered-coordinate recurrence reruns the common threshold and
previous grid point for both criteria in every pool. A lower common strict
budget is excluded by the last pool to pass. There were 216 baseline trajectories,
2,592 grid trajectories and 282 boundary checks. Maximum coordinate difference
on overlapping grid and boundary runs was 4.45e−16 or less.

## Cost and files

Single-threaded median sampler times for 2,000 samples with both noises
were 0.074 s for joint and 0.112 s for eight literal sweeps. Fixed-source
times were 0.061 s and 0.100 s respectively. Each trajectory used 128,000
velocity examples and 64 calls with zero VJPs/JVPs or oracle calls. Joint
used 64 batched solves and eight sweeps used 1,024 family solves. Optional
terminal correction cost one extra solve. Timings include tracing and exclude
setup, references, metrics and terminal repair. Powered grid maps cost one
batched map per step with setup charged separately in the raw data. Concurrent
grid and boundary timings cannot estimate sequential literal sweep cost.

In metrics.csv and boundaries.csv, `mean_distance` is pre-repair MCV and
`post_mean_distance` is post-repair MCV. In summary.csv, `joint_mcv`,
`alt8_mcv`, `first_close_mcv` and `first_strict_mcv` refer to the four
pre-repair settings. In metrics.csv, sweeps = 0 denotes joint. The cost fields count executed
operations. The sweeps field denotes the requested equivalent per-step budget.
The summary includes a secondary 4D distance using the separate ambient
directions from the angle study, alongside the primary free-coordinate metric.
The reference checks and exact seeds appear in run-index.json. The raw
directories retain inputs, outputs, provenance and costs. The [two-plane
derivation](../split-repair/analysis.md) explains why this contraction law
depends on the chosen geometry.
