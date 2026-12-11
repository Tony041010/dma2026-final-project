# Failure analysis and repair of alternating endpoint correction

[Documentation map](../../README.md)

The repair improves finite alternating correction on fresh oracle and learned
samples. Two issues must be fixed separately: slow geometric convergence, and
the surrounding fixed-source sampler’s distributional bias. The improved
uncertainty-and-refresh variant recovers the existing joint F0 comparator;
direct joint projection is cheaper in this setting.

## Fresh confirmation

rho=.9, fixed x1=x2=2, 5 degrees, 64 steps, 2,000 new sources, 10,000 new
reference draws. These are fresh pools; numbers differ from the earlier study.
All learned rows reuse the previous frozen 4D checkpoint without training.

| Method | Oracle free sliced W1 | Learned free sliced W1 | Learned mean normal distance | Learned feasible |
|---|---:|---:|---:|---:|
| M3-base | 0.67487 | 0.52105 | 1.51e-15 | 100% |
| M5-S8 | 1.48384 | 1.19403 | 1.392 | 0% |
| M5-adaptive | 0.68725 | 0.53059 | 0.003619 | 0% |
| M5-accelerated | 0.67487 | 0.52105 | 2.92e-14 | 100% |
| F0-split8 | 0.77862 | 0.74547 | 0.9249 | 0% |
| F0-accelerated | 0.08098 | 0.05787 | 2.841e-14 | 100% |
| F0 | 0.08098 | 0.05787 | 1.519e-15 | 100% |

Feasibility tolerance is 1e-10. The matched-size-to-full-reference floor is
0.01597. Every confirmation sample is finite, and no linear solve fails.
Common terminal projection makes the finite/adaptive variants feasible while
preserving their free-coordinate errors. All pre/post outputs remain saved.

Compared with fixed eight-sweep M5, accelerated M3 reduces learned sliced W1
about 56%, with one quarter as many family projections. Its 95% paired difference
interval is [-.69870,-.63518]. Acceleration plus the existing F0 uncertainty/refresh
loop reduces it about 95%; interval [-1.16803,-1.09478]. These intervals fix the
reference and F0 paths, exclude training-seed variation and have no multiplicity
correction. They target the prespecified rho=.9/5-degree case. Full covariance
and sample metrics accompany the scalar distances.

![Repair comparison](repair-comparison.png)

![Paired learned samples](learned-paired.png)

The scatter plots use the first 512 indices with the first eight numbered across
methods, alongside independent target draws in gray. Axes include all displayed
tails. F0 variants use paired additional random paths.

## Why it failed and what improved

1. **Geometry:** at 5 degrees a sweep contracts the remaining fixed-input normal
   error by cos²(5°)=.992404. Eight sweeps barely reduce the error left by the first.
2. **Feedback:** a later endpoint query mixes normal errors into free coordinates
   when constrained and free data coordinates correlate. Joint terminal correction
   cannot remove that accumulated tangent error. The rho=0 oracle control removes
   the coupling while retaining the same projection geometry.
3. **Geometric repair:** with z1=F(d), z2=F(z1), compute
   `z_acc=z1+(z2-z1)/sin²(theta)`. For these two affine hyperplanes, it equals the
   joint projector in exact arithmetic. The implementation uses two family sweeps,
   computes the angle from supplied normals and extrapolates the two sweep outputs.
4. **Sampler repair:** acceleration alone recovers M3 and its remaining bias.
   Projecting `d+nu*eta` with the same operator, then interpolating with fresh
   epsilon, recovers the declared F0 uncertainty/refresh loop. Those two stochastic
   changes are evaluated together.

Across confirmation, accelerated M3 agrees with joint M3 and accelerated F0 with
joint F0 sample by sample to about 1.1e-13. At 90 degrees splitting already solves
the geometry. At rho=0, splitting introduces no extra oracle tangent error, but
fixed-source reinterpolation remains overdispersed. The exact identities,
independence controls, intermediate rho=.5 validation, new offset=(1,-1), and
existing Gaussian population recurrences support the failure explanation.

![Contraction, feedback coefficient, and variance distortion](mechanism.png)

The derivation, recurrence, two-plane proof, numerical guards and source overlap
are in [analysis.md](analysis.md). The source comparison
relates the repair to classical accelerated projection. The surrounding
uncertainty/refresh update uses the declared affine limit of FLOWER.

## Cost and baseline limits

All full methods use 64 velocity evaluations per sample: 1,024 batched calls and
128,000 model/oracle examples at batch=128. Analytic oracle evaluations additionally
require one Gaussian solve per batch. The frozen 4D model is reused.

| Method | Batched projection solves | Learned sampler time at 5° |
|---|---:|---:|
| M3-base | 1,024 | 173.5 ms |
| M5-S8 | 16,384 | 434.5 ms |
| M5-adaptive | 524,288 | 11377.1 ms |
| M5-accelerated | 4,096 | 217.8 ms |
| F0 | 1,024 | 159.3 ms |
| F0-accelerated | 4,096 | 209.2 ms |

Times are single sequential observations including traces, excluding separately
recorded reference/setup/metrics/I/O/post correction. Accelerated variants charge 64 population extrapolations
and 128,000 extrapolation examples as well as four family projections per endpoint.
F0 variants draw 1,024,000 additional scalar normals. Residual-adaptive projection
charges every residual check/active example; at 5 degrees it exhausts its
256-sweep cap for all 128,000 endpoint examples and remains infeasible. A fixed-input
4096-sweep unit check confirms convergence when enough work is allowed.

A direct joint 2x2 solve remains cheaper than the two-sweep family repair and
matches its output here. Hence the useful result is a transparent mechanism and
a repair using family projectors. The combined F0 repair equals joint F0 and inherits its approximation
error. Terminal diagnostics separately cost 16 joint solves / 2,000 examples per
method. Reference construction, analytic controls, setup SVDs/solves, population
diagnostics and logical output bytes are recorded separately. Output bytes measure stored arrays.

## Protocol, software and retained evidence

- Validation: seed 20261601, n=128, references=1000, 32 steps, rho={0,.5,.9},
  target=(1,-1), angles={45,5}. Settings frozen before validation.
- Confirmation: seed 20261611, n=2000, references=10000, 64 steps, rho={0,.9},
  target=(2,2), angles={90,45,15,5}; oracle for both rhos, learned only .9.
  No confirmation-based tuning. This confirmation pool has now been read.
- CPU, float64 sampler/projection, float32 frozen MLP, batch=128, one numerical
  thread; original source arrays shared across methods, references and fresh-noise
  paths paired across compatible cases and velocity sources.
- Source stream is seed; reference/R0/floor/eta/epsilon streams use
  SeedSequence([seed+1..5,round((rho+1)*1e8)]). Paired bootstrap uses seed+6
  directly. The target is the true Gaussian conditional under the supplied
  Euclidean residual-tube zero-width limit. Supplied residual and canonical
  distance are separately retained. SPD Gaussian support is full ambient space;
  conditional support is the fixed affine plane.
- The checkpoint is the existing validation-selected 4D update-9800 model, SHA256
  `bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15`.
  It is approximate; no learned conditional reference or true-covariance information
  is inserted into a candidate. R0/R1 are explicitly privileged analytic controls.
- `metrics.csv` retains every pre/post row, all attempts/finite counts, both free
  means/full covariance, fixed 16-direction free sliced W1/energy, ambient sliced
  W1, Gaussian moment W2, costs and terminal costs. Moment W2 describes a fitted Gaussian
  for adaptive/learned outputs.
- `summary.json` retains controls, floors, paired intervals, exact-equivalence errors,
  setup/caps/costs and reference/source/checkpoint hashes. `run-index.json` locates
  raw configs, provenance/source hashes, arrays, saved traces and oracle populations.
  Raw output stays in fresh ignored local/runs directories. No independent Git
  revision exists, so source hashes are authoritative.

Validation reference setup originally counted only the canonical Affine object;
its helper actually constructs four affine objects. `metadata-errata.json` retains
the correction (three additional SVDs/setup solves). Confirmation metadata already
counts all four. Samples, intervals, sampler costs and conclusions are unchanged.

## Remaining limits

This repair is exact for two independent affine hyperplanes. Extrapolation amplifies roundoff by
1/sin²(theta); the implementation guards nearly parallel normals. 42 tests pass without skips (`local/test/repair-final-tests.log`). Tests cover
row scaling, rotated planes, angle 1 degree, invalid/rank
cases, nonfinite retention, capped/converged adaptive limits, explicit contraction
and feedback formulas, paired RNG and sampler equivalence. Experiments use
float64 projection states.

The scope is one learned seed, two confirmation covariances, one target offset
and finite directions/budgets. The repaired F0 output retains the frozen model
and local Gaussian approximation errors.

Verified commands are in [commands.md](commands.md).
