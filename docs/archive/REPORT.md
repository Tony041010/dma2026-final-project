# Continuous-project report

For a consolidated narrative organized by data, methods, findings and possible
next steps, see [PROJECT_REPORT.md](../PROJECT_REPORT.md). This file retains the
chronological technical evidence.

## Status

The user-requested failure-analysis/repair follow-up is complete. See the
[repair report](../experiments/split-repair/README.md) and
[derivation](../experiments/split-repair/analysis.md). Current software validation:
42 tests pass without skips (`local/test/repair-final-tests.log`).

## Follow-up: repair geometry and sampler bias separately

Near-parallel splitting retains normal error by a factor cos²(theta) per further
sweep. At 5 degrees that factor is .992404. Later Gaussian endpoint queries mix
that error into tangent coordinates when rho>0; terminal projection cannot undo
it. A classical two-sweep extrapolation cancels the sole nontrivial normal
contraction for two affine hyperplanes. It uses constraint geometry only, no
true covariance, extra model queries or hidden joint solve. Testing the repair
inside M3 recovers joint M3; testing it inside the declared F0 uncertainty/refresh
loop recovers joint F0. These are distinct sources of error and distinct repairs.

Fresh 2,000-source/10,000-reference confirmation at rho=.9, 5 degrees, 64 steps:

| Method | Oracle free sliced W1 | Learned free sliced W1 | Learned feasible |
|---|---:|---:|---:|
| M5 eight sweeps | 1.48384 | 1.19403 | 0% |
| M5 residual-adaptive, cap=256 | .68725 | .53059 | 0% |
| M5 two-sweep accelerated | .67487 | .52105 | 100% |
| F0 finite eight sweeps | .77862 | .74547 | 0% |
| F0 two-sweep accelerated | .08098 | .05787 | 100% |

Reference floor=.01597. No nonfinite outputs or failed linear solves across twelve
confirmation cases. Accelerated M3/F0 match their joint counterparts samplewise
to about 1.1e-13. Learned paired intervals versus fixed M5-S8 are [-.69870,-.63518]
for accelerated M3 and [-1.16803,-1.09478] for accelerated F0, conditional on the
saved reference/F0 paths and excluding training uncertainty.
All learned rows reuse the same frozen 4D checkpoint from the second study.

Acceleration uses 4,096 batched family solves versus 16,384 for fixed eight sweeps,
plus 64 population extrapolations. The capped adaptive baseline uses 524,288 family
solves and exhausts all 128,000 endpoint examples at 5 degrees; its converged
fixed-input limit is separately verified with 4096 sweeps. This is a bounded
baseline outcome. The direct joint
method still uses only 1,024 small solves and is cheaper here. More accurate split
geometry improves M5, but does not repair M3's own conditional bias; the stronger
F0 result uses its established uncertainty/refresh update.

Validation adds rho=.5 and target=(1,-1); all settings and fresh confirmation seeds
were frozen before evaluation. Confirmation seed=20261611, CPU float64 states/
projections, float32 MLP, batch=128, one thread. Single training seed, Gaussian data,
two hyperplanes and roundoff amplification at tiny angles limit generality.
No adaptive novelty rule, mixture or nonlinear study is selected.

Raw validation: `local/runs/20261211T121333176393Z-split-repair-a1475834`.
Raw confirmation: `local/runs/20261211T121526455721Z-split-repair-5c95f77a`.

## Previous study status

The selected 4D angle study is also complete. It extends the first Gaussian
study below; [full second-study evidence](../experiments/4d-angle-study/README.md).
36 tests now pass without skips, including 4D geometry, split convergence,
feedback/population checks, and 2D/4D train/reload/inference. Final test log:
`local/test/angle-final-tests.log`.

## Second study: finite split feedback

Hold x1=x2=2 fixed in 4D, correlate (1,3)/(2,4) at rho=.9, rotate supplied
normals through 90/45/15/5 degrees, and compare M5 sweeps 1/2/4/8 with
M0/M1/M3/F0 and R0/R1. Independence control and exact population recurrences
separate classical projection convergence from normal-to-tangent model feedback.
One new 4D checkpoint is validation-selected and frozen before confirmation.

At 5 degrees/64 steps, 2,000 fresh sources and 10,000 references:

| Method | Oracle free sliced W1 | Learned free sliced W1 | Learned normal distance |
|---|---:|---:|---:|
| M1 | 1.6667 | 1.6474 | <1e-13 |
| M3-base | .6735 | .5187 | <1e-13 |
| M5-S1 | 1.8172 | 1.4483 | 2.4381 |
| M5-S8 | 1.4749 | 1.1823 | 1.3774 |
| F0 | .0882 | .0668 | <1e-13 |

M1/M3/F0 are 100% feasible; uncorrected M5 is 0% feasible at this angle and
1e-10 tolerance. Joint terminal correction makes M5 feasible without changing
its free discrepancy. Learned M5-S8 minus M3 sliced-W1 interval is [.6416,.6942],
conditional on saved reference/F0 streams. Reference floor=.01282. No nonfinite
confirmation output or failed solve occurs. At 90 degrees M5=M3; rho=0 gives
identical M3/M5 free outputs across angles despite their shared sampler bias.
The fixed-endpoint terminal identity holds to 1.56e-14 and the oracle query
Jacobian feedback identity to 1.78e-15. This is a controlled negative example,
with one learned seed.

64->128 steps reduces oracle M0 integration error .03822->.01921, while oracle
M5-S8 sliced W1 worsens 1.4749->1.6904; learned M5-S8 worsens 1.1823->1.2022.
F0 changes oracle .0882->.0576 and learned .0668->.0645; learned free variances
fall to .1396/.1485 versus target .19. Step refinement does not guarantee a better
steering law. The new metrics use both free dimensions and differ from first-study 1D W1.

The 4,804-parameter MLP selects update 9800 from 10,000 by validation MSE,
oracle excess=.012014, unconditional coordinate W1=.0387 to .0588; all methods
reuse it. Training costs 1.28M examples and 5.1116 optimization seconds excluding
startup. At 64 steps all methods use 128,000 velocity examples, but M5-S8 adds
16,384 batched family solves versus M3's 1,024 joint solves. Full timing,
reference/diagnostic/post costs, covariance tables and limits are in the study.

Selected training: `local/runs/20261211T114827936681Z-train-a93d152d`.
Oracle confirmation: `local/runs/20261211T114907470172Z-angles-oracle-87331e6b`.
Learned confirmation: `local/runs/20261211T115058827620Z-angles-learned-b37f3a8d`.
Checkpoint SHA256: `bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15`.

## First study status

The initial Gaussian oracle-to-learned study is complete on 2026-12-11. It includes
one training seed, validation-selected frozen weights, paired oracle/learned
pilots, and independent 2,000-source confirmation. There is no new algorithm or
general method-superiority claim. Historical discrete evidence remains separate.

Full tables, plots, commands, exact variants, costs and limits:
[first Gaussian study](../experiments/first-gaussian-study/README.md).
Software validation: 29 passing numerical/unit/integration tests, including tiny
training, save/reload, all selected learned samplers, accounting, and affine
oracle-moment diagnostics. Log: `local/test/learned-final-tests.log`.

## Main observations

For rho=0.9 and equality U=2 the true conditional is V ~ N(1.8,0.19).
Held-out results below use 2,000 samples, 10,000 independent references, 64 steps,
float64 states/projection and float32 learned velocities. All attempts are retained.

| Velocity source | Method | Feasible | Mean V | Var V | Empirical W1 |
|---|---|---:|---:|---:|---:|
| Oracle | M1 | 100% | 0.0156 | 0.9750 | 1.7857 |
| Oracle | M3-base | 100% | 1.7128 | 1.6530 | 0.6825 |
| Oracle | F0 | 100% | 1.6889 | 0.2297 | 0.1131 |
| Learned | M1 | 100% | 0.0135 | 0.9740 | 1.7878 |
| Learned | M3-base | 100% | 1.8674 | 0.9875 | 0.4774 |
| Learned | F0 | 100% | 1.8130 | 0.1632 | 0.0231 |

M0 is 0% feasible at the 1e-10 tolerance and has the same V marginal as M1.
R0/R1 W1 values are 0.0157/0.0102; the matched-to-full-reference floor is 0.0100.
No main-row output is nonfinite in the recorded confirmations/refinement.

Terminal Euclidean projection retains the wrong conditional law. The specified
simplified M3 improves the rare-target mean while retaining excessive variance;
at U=0 it is worse than M1. F0 is closest among the four main methods at this
fixed learned/64-step setting, although its variance is still about 14% too low.
These statements concern the declared simplified M3 and FLOWER-noiseless-affine,
with the updates defined in their protocols.

Refinement matters: at U=2, increasing steps from 64 to 128 improves oracle F0
W1 from 0.1131 to 0.0567, but worsens learned F0 from 0.0231 to 0.1506. The same
frozen checkpoint is used throughout. Thus learning error can change—and at one
setting apparently compensate for—sampler bias. There is no additive error
claim or proof of the compensation mechanism. M3 overdispersion also grows with
steps in the oracle; exact affine moment recurrences corroborate it beyond
Monte Carlo noise. M3-unsteered exposes distortion from the sampler change.

## Model, cost and provenance

The 4,546-parameter unconditional MLP has two width-64 SiLU layers. It trains by
ordinary independent-linear-path velocity regression with Adam lr=0.001,
batch=128, one seed, CPU. A 2,000-update training pilot was extended based only
on validation. The final 10,000-update run selects update 8000 by minimum
independent validation regression MSE, before learned steering or held-out data.
Oracle-excess validation MSE is 0.01486; unconditional validation coordinate W1
is 0.02539/0.01696. No constraint is a training input.

The final optimization loop took 5.167 seconds (1,280,000 training examples),
excluding framework/import/optimizer startup, reference preparation, I/O and
plots; the initial 2,000-update attempt is additionally retained and charged.
Single sequential held-out learned U=2 sampler times for 2,000 samples were
M0 74.1 ms, M1 including M0 74.3 ms, M3 93.3 ms, F0 102.7 ms. All use 64 NFE
per sample; F0 additionally draws 512,000 scalar standard normals. These are
single-run timings including tracing.
Reference/setup/post-correction and pipeline costs are separately labeled.

Selected training: `local/runs/20261211T093341108754Z-train-6d272e62`.
Full paired study: `local/runs/20261211T093639474567Z-paired-study-dd9867e7`.
Original oracle pilot: `local/runs/20261211T092738636725Z-pilot-d78fe3ad`.
Checkpoint SHA256: `df8826270291771b842bca65356cfaee48e395882ef036ab42eb3356f14c8689`.
Run artifacts retain resolved configs, all seeds, versions/build/device/dtype/
threads, source hashes, reference/checkpoint hashes, costs/failures, and outputs.

## Limits and next work

The primary result is a controlled explanation of projection and steering effects.
Only one training seed and a 2D Gaussian setting are learned. Paired confidence
intervals fix reference/F0 streams and exclude training-seed variation. Analytic
R1 samples this conditional using the true covariance.

Before claiming a learned-method ranking, repeat selected comparisons across
training seeds and independent reference/F0 streams. The selected [4D fixed-intersection/M5 study](../experiments/4d-angle-study/README.md)
is now complete, as recorded above. A mixture remains unselected. No nonlinear,
sphere, PDE, or real-data experiment has been added.
