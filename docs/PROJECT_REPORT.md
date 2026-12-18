# Constraint splitting and conditional sampling: project report

[Documentation map](README.md)

**Status: completed experiments and proposed next steps, 2026-12-17.**

We studied whether a frozen flow-matching model can generate the correct
conditional distribution when equality constraints are imposed at inference.
The experiments show that satisfying constraints is insufficient: a sampler can
return only feasible points while getting their distribution wrong. Finite
alternating corrections introduce an additional error through later model queries.
We diagnosed that mechanism and repaired it for two affine hyperplanes. The repair
recovers existing joint-projection baselines. Direct joint projection is cheaper
in these experiments.

## 1. What data did we try?

The first seven studies use synthetic Gaussian data. Their conditional distributions
are known analytically, allowing us to distinguish geometric feasibility from
conditional-distribution accuracy. The [CIFAR-10 study](experiments/cifar-ppr/protocol.md)
adds real images with known measurements. Each test observation has one
held-out original. We can evaluate reconstruction and agreement with joint,
while the full true conditional distribution remains unknown.

| Study | Data and constraints | Purpose |
|---|---|---|
| First study | Zero-mean 2D Gaussian (U,V), unit variances, correlation rho=0 or .9; impose U=b with b=0 or 2 | Test whether feasible samples have the right conditional mean and variance |
| Second study | Zero-mean 4D Gaussian, unit variances, correlation rho in pairs (x1,x3) and (x2,x4), rho=0 or .9; impose x1=x2=2 | Test constraint-family angle while preserving two free dimensions and the same conditional target |
| Repair validation | Same 4D covariance family, rho=0/.5/.9; impose (x1,x2)=(1,-1); angles 45° and 5° | Check the proposed repair at an intermediate correlation and a different offset |
| Repair confirmation | Same 4D family, rho=0 or .9; impose x1=x2=2; angles 90°/45°/15°/5° | Confirm the repair on fresh oracle and learned-model samples |
| CIFAR-10 C/D | Two shifted grids of means or blurred samples with known pixels | Measure allocation with coupled constraints and multiple convergence rates |
| CIFAR-10 | 32×32 RGB, 8×8 block means and 12 known positions per 4×4 block | Evaluate sensitivity allocation with a learned nonlinear image denoiser |

For the 2D data,

```text
V | U=b ~ Normal(rho*b, 1-rho^2).
```

Thus rho=.9, U=2 gives target mean 1.8 and variance .19. Ordinary Euclidean
projection sets U=2 but leaves the unconditional V marginal unchanged, explaining
the difference between geometric feasibility and conditional fidelity.

For the 4D data, conditioning x1=x2=2 at rho=.9 gives

```text
(x3,x4) | x1=x2=2 ~ Normal((1.8,1.8), .19 I).
```

The supplied constraint normals are e1 and cos(theta)e1+sin(theta)e2, with rhs
transformed accordingly. Every tested angle defines the same affine plane and
conditional law. Smaller angles make the split representation harder to solve;
the conditional target stays fixed. At rho=0, normal and free coordinates are independent, providing a control for model-mediated feedback.

The target throughout is the **true data conditional**, defined by the limit of
conditioning on the Euclidean residual tube ||Ax-b||<=epsilon as epsilon tends
to zero. Constant invertible changes of residual rows preserve this limiting affine conditional.
We report supplied residuals and canonical distance to the fixed plane separately.
Gaussian ambient support is full space; conditional support is the affine plane.


## 2. What methods did we try on these data?

We first used an analytic **unconditional FM velocity oracle**, then repeated
selected comparisons with a small learned unconditional velocity network. The
oracle isolates integration, projection and steering effects from learning error.

| Method | Operation | Where tested |
|---|---|---|
| M0 | Actual Euler integration of the unconditional FM ODE | 2D and 4D |
| M1 | Joint Euclidean projection of exactly the completed M0 samples | 2D and 4D |
| M3-base | Predict an endpoint conditional mean, jointly project it, then interpolate with the original source; repeat | 2D and 4D |
| M3-unsteered | Identity correction in the same reinterpolation loop | Targeted diagnostics |
| M5 | Replace M3's joint projector with 1/2/4/8 ordered alternating family sweeps | 4D angle study |
| F0 | Declared noiseless affine FLOWER variant: local isotropic uncertainty and fresh source noise, gamma=1 | 2D and 4D |
| Residual-adaptive M5 | Continue family sweeps until a geometry-based residual bound meets tolerance, capped at 256 per endpoint | 4D repair study |
| Accelerated M5 | Two complete family sweeps followed by angle-aware extrapolation | 4D repair study |
| Split/accelerated F0 | Apply finite or accelerated family projection to F0's randomized endpoint | 4D repair study |
| Noise ablation | Cross fixed/fresh source with endpoint uncertainty off/on for three projectors and test a same-time repeat | 4D source refresh study |
| PPR adaptation | Euler prediction, one noisy-state gradient update through the denoiser, same-time renoising | CIFAR-10 |
| R0/R1 | Direct analytic conditional draws / true-covariance Gaussian correction of true unconditional draws | Privileged correctness controls |

M3 is the simplified endpoint-reinterpolation update defined in the specification.
Its endpoint predictor returns a conditional mean. F0 uses the affine noiseless
limit documented in the first-check protocol. R0/R1 use true distribution
parameters; the geometric repair uses constraint normals and offsets.

The Gaussian velocity networks have two width-64 SiLU hidden layers: 4,546 parameters in 2D
and 4,804 in 4D. Each trains unconditionally using independent-linear-path velocity
regression on state and time. Each final budget is 10,000 updates;
independent validation selects update 8000 in 2D and 9800 in 4D. The initial
2,000-update 2D training pilot is retained separately. There is one training seed
per dimension. Checkpoints are frozen before learned steering/confirmation and
shared across compatible methods. The repair study reuses the frozen 4D model.

Gaussian studies use CPU, one numerical-library thread, float64 sampler states
and projections, and float32 learned-network computation. Main confirmations use
2,000 source samples and 10,000 independent reference samples, usually at 64
steps. We also ran oracle screens and selected 16/32/64/128-step checks, as
specified in the individual protocols. Compatible methods share initial sources;
F0 additionally uses explicitly seeded independent uncertainty and refresh streams.

We evaluate feasibility, free-coordinate means/covariances, sample fidelity,
ambient discrepancy, failures, and actual cost separately. The first study uses
1D empirical Wasserstein-1; the 4D studies use fixed 16-direction sliced W1 on both
free coordinates. Each metric is interpreted within its study and dimension.
Feasibility uses a 1e-10 tolerance and counts every attempt; nonfinite outputs
are retained as failures. Fidelity uses all finite attempts without filtering for
feasibility. Energy diagnostics, reference noise floors, pre/post terminal correction and
finite-population counts are also retained. Paired intervals condition on saved
references and noise paths.

## 3. What conclusions did we get?

### A. Feasible methods return different conditional distributions

For the first study's rho=.9, U=2, 64-step learned comparison, the target V mean
and variance are 1.8 and .19:

| Method | Feasible | Mean V | Variance V | Empirical W1 ↓ |
|---|---:|---:|---:|---:|
| M1 | 100% | .0135 | .9740 | 1.7878 |
| M3-base | 100% | 1.8674 | .9875 | .4774 |
| F0 | 100% | 1.8130 | .1632 | .0231 |

M1 preserves the wrong free marginal. M3 improves the rare-target mean but remains
overdispersed; at U=0 it is worse than M1. F0 has the smallest error among these
methods at this particular setting but still has low variance. The analytic
reference floor is about .0100. Oracle controls exhibit the same basic distinction
between feasibility and fidelity.

Step refinement changes sampler and learning effects. In this
2D case, 64->128 steps improves oracle F0 W1 from .1131 to .0567, while learned
F0 worsens from .0231 to .1506 with the same checkpoint. Model and sampler errors
interact across the two step counts.

### B. Finite alternation can cause additional distributional error

In the 4D angle study, M5 equals joint M3 at 90°. At smaller angles, finite sweeps
leave normal residuals. Later endpoint queries can mix those residuals into free
coordinates when the Gaussian coordinates correlate. A final joint projection
removes the remaining normal error but preserves the accumulated tangent error.

This mechanism is supported by the rho=0 control, exact Gaussian moment
recurrences, and query-Jacobian checks. With the oracle and rho=0, M3/M5 have
identical free outputs despite different normal residuals. With rho=.9, additional
free-coordinate error appears.

### C. We can repair the split error, while the surrounding sampler still matters

For a fixed endpoint and two hyperplanes, each sweep after the first contracts
the normal error by q=cos²(theta). At 5°, q=.992404, so convergence is slow.
With z1=F(d) and z2=F(z1), the extrapolation

```text
z_acc = z1 + (z2-z1)/sin²(theta)
```

recovers the joint Euclidean projection in exact arithmetic. This uses supplied
constraint geometry and four family projections. It is classical acceleration
specialized to two hyperplanes.
The derivation, source overlap and numerical guards are in the linked analysis.

Fresh repair confirmation at rho=.9, 5°, 64 steps gives:

| Method | Oracle free sliced W1 ↓ | Learned free sliced W1 ↓ | Learned feasible |
|---|---:|---:|---:|
| Fixed eight-sweep M5 | 1.48384 | 1.19403 | 0% |
| Residual-adaptive M5, cap=256 | .68725 | .53059 | 0% |
| Accelerated M5 | .67487 | .52105 | 100% |
| F0 with finite eight-sweep projection | .77862 | .74547 | 0% |
| F0 with accelerated projection | .08098 | .05787 | 100% |
| Joint F0 | .08098 | .05787 | 100% |

The reference floor is .01597. These are new pools, so the numbers differ from
the earlier angle study. Every confirmation sample is finite and no linear solve
fails. At this angle the adaptive solver exhausts its cap; a separate converged
fixed-input check verifies that enough sweeps do reach the joint projection.

Accelerated M5 and accelerated F0 match their joint counterparts sample by sample
to about 1.1e-13. Geometric repair reduces learned M5 error by about 56%; adding
the existing F0 uncertainty/refresh construction reduces it by about 95% relative
to fixed eight-sweep M5. The result measures the combined contribution of uncertainty and source refresh.

![Failure mechanism and repair](experiments/split-repair/mechanism.png)

![Fresh learned samples after repair](experiments/split-repair/learned-paired.png)

### D. Direct joint projection has the lowest projection cost here

At 2,000 samples and 64 steps, fixed eight-sweep M5 uses 16,384 batched family
projection solves; the accelerated version uses 4,096 plus extrapolation work.
Joint M3/F0 need only 1,024 small joint solves. All full samplers have the same
128,000 velocity examples, but their actual compute differs. F0 additionally draws
1,024,000 scalar normals in 4D. Setup, residual checks, terminal corrections,
references, and diagnostics are separately charged.

Acceleration reduces the work of finite splitting. The small direct joint solve
is cheaper and returns the same repaired outputs here. Single sequential timings
include tracing and Python overhead. R1 samples this Gaussian conditional using
the true covariance.

**The project provides a controlled failure analysis and a verified two-plane repair.**

For the initial studies the main limitations are Gaussian data, small dimension, one learned seed per
dimension, a restricted set of targets/angles, conditional bootstrap uncertainty,
and a repair restricted to two affine hyperplanes. Tiny angles amplify roundoff.
### E. Source refresh lowers error and endpoint uncertainty restores spread

A [paired ablation](experiments/renoise/README.md) on a fresh pool separated
the two noise choices in F0. With the same frozen 4D model at 5°, joint free
SW₁ fell from 0.51397 with a fixed source to 0.14487 when refreshing the source.
Mean marginal variance fell to 0.0803 against a target of 0.19. Adding endpoint
uncertainty brought variance to 0.1788 and SW₁ to 0.07560. Endpoint noise alone
scored 0.53927. With both noises, eight sweeps still scored 0.76049 and left
all samples infeasible before the terminal correction.

A PPR-inspired same-time repeat gave 0.07754 for 32 intervals with two queries
each versus 0.07560 for 64 intervals with one query each. This single-seed
experiment uses direct endpoint projection. The later CIFAR-10 pilot includes a through-denoiser update.

### F. Small angles require much larger sweep budgets

The [5° angle scan](experiments/angle-budget/README.md) tested 18 angles
with both F0 and fixed-source interpolation. At eight sweeps, direct free
SW₁ to joint was at most 0.01 across three sampling pools from 35° onward.
All samples passed the equality tolerances from 80° onward. At 5°, matching
the free-coordinate distribution needed 300 sweeps with both noises and
310 with fixed source. Adding strict feasibility required 2,710 sweeps for
both, measured on a grid spaced by ten sweeps per step.

The 2026-12-15 rerun reproduced these thresholds. With both noises and eight
sweeps, mean constraint violation (MCV) fell from 0.946 at 5° to 5.59 × 10⁻⁷ at
60°, while feasibility remained 0% at both angles. The [MCV tables](experiments/angle-budget/README.md#mean-constraint-violation-mcv)
give the average distance to the intersection before terminal repair.

### G. Projection timing separates distribution accuracy from feasibility

The [scheduling study](experiments/sweep-schedule/README.md) fixed 1,920
literal sweeps over 64 steps. At 15° cutting steps 46–54 changed the free
law most among seven equal-sized windows. With both noises, direct SW₁
to joint was 0.01231 for uniform, 0.00345 for increasing and 0.01946 for
residual-adaptive allocation. Increasing and adaptive had similar MCV near
0.00059. Neither passed strict feasibility.

On three fresh 15° pools, spending 10/15/50/380 sweeps on steps
1–21/22–43/44–63/64 made every attempt feasible before repair. The worst
direct SW₁ was 0.00579 or less for either sampler. Mean SW₁ to truth was
0.07306 with both noises and 0.52887 with fixed source. The underlying
sampler still determines much of the bias. Joint remains cheaper here.

### H. A measured sensitivity curve guides sweep allocation

The [paired perturbation study](experiments/sensitivity/README.md) injected a
single normal error after each of 64 projections. At 15°, the final free
coordinates were most sensitive at step 54 with both noises and step 56 with
fixed source. Weighting by one-sweep errors shifted both peaks to step 53.

On three fresh pools with both noises, a schedule based on sensitivity and
live residuals reduced mean free SW₁ to joint from 0.005725 for Combined to
0.001300. Both passed strict feasibility. The change against truth was smaller,
from 0.071156 to 0.070385. A fixed validation schedule gave 0.001370 to joint
and 0.070412 to truth at lower sampler cost. These schedules used 380 of the
1,920 sweeps at the last step. At 10° the online rule missed both criteria.

### I. CIFAR-10 sensitivity shifted later and offline allocation sufficed

The [CIFAR-10 PPR study](experiments/cifar-ppr/README.md) tested a frozen
CNN on 36 images, two draws each, observing RGB block averages and 75% of
pixel positions. The measured response peaked at step 61. With 512 sweeps
including 112 at the final step, online allocation reduced paired tangent
RMSE to joint from 5.70e-4 for uniform to 3.22e-5. All 72 draws met both
hard constraints before repair. Missing-pixel PSNR rose just 0.021 dB.
Offline achieved essentially the same quality. Joint was faster in a warmed
replay. These are paired reconstruction metrics with no conditional-law
reference for the real images.

### J. Coupled image measurements require a larger final reserve

In [experiments C and D](experiments/cifar-cd/README.md), the same CNN
reconstructed 36 new images from two shifted average grids or a blurred
image and known pixels. Sensitivity peaked at steps 55 and 60 respectively.
At 512 sweeps adaptive passed both tolerances on 1/72 and 67/72 attempts.
At 1,024 it passed all attempts and came within 0.001 dB of joint on each
task. Relative to flat allocation with the same final reserve, tangent
RMSE fell 77% and 92%. The frozen offline schedule performed similarly.
Joint took 1.20–1.22 seconds per 24 draws versus 1.50 seconds for adaptive,
before its separate calibration cost.

There are currently 61 passing software/numerical tests covering the implementation.

## 4. What are possible future steps?

The following directions are proposed for future work.

| Priority | Proposed work | Question and success criterion |
|---|---|---|
| 1 | Larger affine constraint families with cheap individual projections | Can splitting match joint/F0 feasibility and true-conditional fidelity at lower measured wall time or peak memory? |
| 2 | More training seeds and independent reference/F0 streams for selected comparisons | Do the observed fidelity and cost differences survive model and sampling variability? |
| 3 | A small Gaussian mixture with exact conditional component weights, if a candidate remains promising | Does the candidate preserve conditional mode probabilities as well as moments and feasibility? |

The most plausible advantage to investigate is **computation when the joint
projection is expensive**. A useful test would use higher-dimensional Gaussian
data and two affine families containing multiple equations, while retaining an
analytic conditional reference. Individual family projections should be cheap
for a declared structural reason. The joint baseline must be competent: include
cached factorizations or suitable iterative solves, and charge setup/amortization
consistently. Compare fixed splitting, residual-adaptive splitting, the proposed
repair or extension, joint projection, and the corresponding F0 control at actual
cost and equal accuracy requirements.

Larger affine families can have multiple normal contraction rates. Extending the
present scalar extrapolation requires an algorithm for those rates, stability checks and validation. A
feedback-sensitive budget rule could allocate projection work according to its
effect on later queries. Compare it with residual stopping and charge all
derivatives and extra queries.

Freeze validation and fresh confirmation settings before running that test. A
positive result would require a clear cost improvement while preserving feasibility,
conditional fidelity and diversity. If competent joint methods retain the advantage,
use the explanatory result as the project outcome. A course report or poster can
present the feasibility counterexample, the feedback mechanism and the two-stage repair.

## Evidence and reproducibility

Detailed protocols, seed streams, metrics, cost tables, source/checkpoint/reference
hashes, numerical checks and verified commands are retained in:

- [First 2D Gaussian study](experiments/first-gaussian-study/README.md).
- [4D fixed-intersection angle study](experiments/4d-angle-study/README.md).
- [Fresh failure-analysis and repair study](experiments/split-repair/README.md).
- [CIFAR-10 C and D](experiments/cifar-cd/README.md).
- [CIFAR-10 reconstruction protocol](experiments/cifar-ppr/protocol.md).
- [Sensitivity curves and allocation](experiments/sensitivity/README.md).
- [Fixed-budget sweep scheduling](experiments/sweep-schedule/README.md).
- [Angle and sweep budgets](experiments/angle-budget/README.md).
- [Source refresh and endpoint uncertainty](experiments/renoise/README.md).
- [Mathematical derivation and related-method overlap](experiments/split-repair/analysis.md).
- [Chronological technical record](archive/REPORT.md) and [scope/selection decisions](development/DECISIONS.md).

Raw arrays, checkpoints, configs, provenance and failure records remain in ignored
local/runs directories referenced by each study's run index. Confirmation pools
already inspected in these studies remain part of the experiment record. Future
confirmation studies use fresh pools.
