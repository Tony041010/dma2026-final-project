# Does sensitivity-based scheduling transfer to CIFAR-10?

[Project report](../../PROJECT_REPORT.md) · [Protocol and equations](protocol.md) · [Commands](commands.md) · [Summary](summary.csv) · [Per-group metrics](metrics.csv) · [Paired differences](paired.csv) · [Timing replay](timing.csv) · [Run index](run-index.json)

**Sensitivity weighting helped match joint projection at low sweep budgets.**
With 512 sweeps, online scheduling reduced the paired tangent error by 94.4%
relative to uniform and passed both hard constraints on all 72 draws. The
gain in missing-pixel PSNR was only 0.021 dB. The fixed offline schedule
matched this reconstruction quality. The direct joint solver remained
faster in a balanced replay.

![First four test images and reconstructions](reconstructions.png)

First draw for test images 0–3. Gray marks unknown pixels in the third
column. The numbers in the method labels denote average sweeps per step.
Only the display is clipped. At eight sweeps per step the three rightmost
columns look very similar even though uniform fails the strict tolerance.

## What changed from 4D?

One small frozen CNN learned unconditional FM velocities from 9,500 CIFAR-10
training images. We used a [PPR Algorithm 2](https://arxiv.org/html/2601.21033v3)
adaptation with one noisy-state gradient step through the denoiser and a
fresh same-time noise draw. All methods observe the same 8×8 RGB block
means and 12 of 16 pixels per block. We used 36 held-out images with two
paired draws each. Budget counts split sweeps inside target construction.
Joint computes the exact affine target in one pass. Both use the same finite
gradient update at noisy times.

The paired tangent RMSE measures disagreement with joint after removing
differences that a final exact projection can fix. PSNR measures error on
the hidden pixels against the original. Both use the [0,1] scale without
clipping. MCV is the mean distance to the measurement plane on [−1,1].
Pass requires both that distance and the supplied residual norm ≤ 1e-10.
These image metrics cannot establish conditional distribution fidelity.

## Uniform sweep scan

| Sweeps per step | Total | Tangent RMSE to joint ↓ | Hidden PSNR (dB) ↑ | MCV ↓ | Pass |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 5.43e-3 | 24.804 | 1.317 | 0% |
| 2 | 128 | 3.78e-3 | 25.203 | 0.851 | 0% |
| 4 | 256 | 1.94e-3 | 25.473 | 0.401 | 0% |
| 8 | 512 | 5.70e-4 | 25.573 | 0.110 | 0% |
| 16 | 1,024 | 5.54e-5 | 25.593 | 1.04e-2 | 0% |
| 30 | 1,920 | 9.86e-7 | 25.595 | 1.85e-4 | 0% |
| 64 | 4,096 | 2.93e-8 | 25.595 | 1.04e-8 | 0% |
| 80 | 5,120 | 2.96e-8 | 25.595 | 1.04e-10 | 44.4% |
| 90 | 5,760 | 2.95e-8 | 25.595 | 5.88e-12 | 100% |
| Joint | — | 0 | 25.595 | 4.11e-15 | 100% |

Two sweeps per step first met the descriptive tangent RMSE threshold of
1/255 in each group. The first tested uniform count also passing strict
feasibility was 90. Counts 81–89 were not tested. The [full grid](summary.csv)
includes every multiple of ten through 100. A separately charged final
joint repair raised one-sweep PSNR to 25.400 dB and eight-sweep PSNR to
25.578 dB. All repairs met tolerance and preserved the tangent differences.
Filling every missing pixel with the block's remaining mean scored 20.824 dB.

## Sensitivity and equal budgets

![Normalized validation curves, measured allocations and discrepancy to joint](scheduling.png)

The [calibration data](sensitivity.csv) show a sensitivity peak at step 61
for both perturbation sizes. Maximum curve change was 3.00e-6 or less.
Multiplication by one-sweep error moved the peak to 59. The earlier 4D
Both curve peaked at 54. Data, model, sampler and perturbation location
all changed. The transfer control isolates the choice of curve within
this CIFAR-10 experiment. The offline and online points almost overlap.

| 512 sweeps unless joint | Tangent RMSE ↓ | Hidden PSNR (dB) ↑ | MCV ↓ | Pass |
|---|---:|---:|---:|---:|
| Uniform | 5.702e-4 | 25.5733 | 1.10e-1 | 0% |
| Increasing | 1.331e-4 | 25.5908 | 2.49e-2 | 0% |
| Flat + reserve | 1.041e-3 | 25.5634 | 1.20e-14 | 100% |
| Increasing + reserve | 2.718e-4 | 25.5870 | 1.11e-14 | 100% |
| Error only | 2.870e-3 | 25.4977 | 1.62e-14 | 100% |
| Transfer 4D curve | 9.374e-5 | 25.5921 | 1.12e-14 | 100% |
| S only | 3.661e-5 | 25.5943 | 1.09e-14 | 100% |
| Offline | 3.206e-5 | 25.5943 | 1.09e-14 | 100% |
| S adaptive | 3.219e-5 | 25.5943 | 1.08e-14 | 100% |
| Joint | 0 | 25.5949 | 4.11e-15 | 100% |

All reserved methods in this table used 112 sweeps at step 64. S adaptive
spent just 32 on steps 1–32 and 282–284 on steps 49–63. All 36 image means
had smaller tangent error than increasing with the same reserve and than
transfer. The calibrated curve reduced mean error by 65.7% versus transfer.
Relative to uniform, the paired PSNR gain was 0.02096 dB with a descriptive
95% image bootstrap interval of [0.01834, 0.02385]. Relative to Offline the
gain was 0.0000025 dB with interval [−0.0000011, 0.0000068]. There is little
evidence of added reconstruction value from live feedback.

At **1,920 sweeps**, uniform still failed strict feasibility. Combined,
increasing with reserve, Offline and S adaptive all passed and scored
25.5949 dB. Tangent RMSE was 5.16e-7, 3.12e-8, 3.70e-8 and 3.79e-8,
respectively. Differences around 1e-8 are near float32 network precision.
The online rule has no consistent edge here.

## Costs and limits

- The 105 group trajectories retained all 2,520 attempts. No nonfinite
  outputs occurred. All maps use explicit block arithmetic. S adaptive at
  512 had two-draw tangent spread 0.04273 versus 0.04272 for joint. About
  0.36% and 0.32% of scalar values respectively fell outside the image cube.
  Matching the measurements leaves pixel range violations possible.
- Training took 81.0 s. Calibration took 28.3 s including both perturbation
  sizes, 99,312 forward examples and 4,095 batched VJPs. Each 24-draw test
  run used 190 forward calls, 63 VJPs and either 64 joint targets or twice
  the budget in individual family maps. S adaptive adds 63 residual checks.
- Fixed-order timing varied, especially for joint. We warmed all four
  methods on the first group and rotated their order across four measured
  rounds. The [replay](timing.csv) reproduced every output exactly. Median
  times were 0.726 s joint, 0.753 s uniform, 0.740 s Offline and 0.764 s
  S adaptive at 512 sweeps. Calibration is extra. This small affine problem
  gives no runtime advantage over direct joint projection.
- This pilot covers one training seed, one measurement geometry, eight
  calibration images, a fixed 64-step grid and a small held-out sample.
  The measurements reveal 75% of pixel positions and the block means.
  The results do not establish performance on harder masks, full CIFAR-10,
  different PPR optimizers or a general conditional sampler.
