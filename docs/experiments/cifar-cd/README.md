# CIFAR-10 C and D · How many sweeps does PPR need?

[Project report](../../PROJECT_REPORT.md) · [Protocol](protocol.md) · [Commands](commands.md) · [Summary](summary.csv) · [Raw metrics by group](metrics.csv) · [Paired comparisons](paired.csv) · [Curve data](sensitivity.csv) · [Run index](run-index.json)

**Joint was fastest on both tasks.** At 1,024 sweeps, the first tested
adaptive budget with every draw feasible on both tasks, PSNR was within
0.001 dB of joint. Adaptive took about 1.50 s per 24 draws against
1.20–1.22 s for joint. Offline matched the quality with lower overhead.
Sensitivity allocation helped most when compared with spreading the
same nonterminal budget evenly.

We reused the [original CIFAR-10 PPR model](../cifar-ppr/README.md) and
64-step sampler on 36 new images, two matched draws each. C observes
two shifted average grids. D observes 75% of pixel positions and blurred,
downsampled RGB measurements. Every row below uses the raw output before
optional repair. RMSE to joint measures the tangent component of paired
differences. PSNR compares with the actual image, on all pixels in C and
hidden pixels in D. Compare methods within a task. MCV is mean distance
to the constraint plane. Pass requires both distance and supplied residual
norm ≤ 1e-10. Full conditional fidelity is unknown.

## Sensitivity

![Paired tangent sensitivity under two perturbation sizes](sensitivity.png)

Each curve uses eight independent calibration images, with the same noise
for the original and perturbed paths. The peak shifted from **55 in C**
to **60 in D**, versus 61 in the earlier block-average and known-pixel
experiment. Halving the injected RMS kept both peaks unchanged. The largest
change was 7.71e-6 in C and 3.17e-6 in D. The two lines almost coincide.
The product of sensitivity and calibration error peaked at 51 and 58.
The experiment measures the effect of changing a split projection target
inside the noisy-state gradient step. It does not directly measure PSNR.

## C · Overlapping averages

![First four held-out originals, both measurements and C reconstructions](reconstruction-C.png)

The aligned grid is 8×8. Shifting both axes by two pixels and keeping
only complete windows gives a 7×7 grid. There are 2,733 free dimensions.
Only coarse averages are observed. Fine edges remain blurred even for joint.

| Method | Sweeps | Tangent RMSE ↓ | PSNR (dB) ↑ | MCV ↓ | Pass | Target time (ms) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint | — | 0 | 21.8859 | 5.45e-15 | 100% | 22 | 1.203 |
| Adaptive | 256 | 1.79e-3 | 21.8743 | 1.99e-5 | 0% | 91 | 1.282 |
| Adaptive | 512 | 7.35e-4 | 21.8826 | 7.41e-10 | 1.39% | 163 | 1.393 |
| Adaptive | 1,024 | 1.17e-4 | 21.8858 | 1.63e-13 | 100% | 302 | 1.499 |
| Adaptive | 1,920 | 9.19e-6 | 21.8859 | 1.36e-13 | 100% | 556 | 1.766 |

C has a slowest additional-sweep contraction of 0.92533. The adaptive
terminal reserve is 128, 256, 358 and 358 respectively. At 256 and 512
total sweeps, allocating half to the last step cut MCV considerably but
left a larger tangent error than uniform (1.45e-3 and 6.71e-4). At 1,024
sweeps adaptive reduced that error by 53% versus uniform and by 77% versus
flat with the same reserve. At 512 only one of 72 draws passed.

## D · Gaussian blur and known pixels

![First four held-out originals, both measurements and D reconstructions](reconstruction-D.png)

A separable Gaussian with σ=1.5 pixels is sampled every four pixels.
The known-pixel mask leaves 576 free dimensions after conditioning. Gray
marks unknown positions. Both grids show the first draw for test images
36–39 without selection. Display values alone are clipped.

| Method | Sweeps | Tangent RMSE ↓ | PSNR (dB) ↑ | MCV ↓ | Pass | Target time (ms) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint | — | 0 | 25.5043 | 1.23e-14 | 100% | 37 | 1.217 |
| Adaptive | 256 | 1.61e-3 | 25.4722 | 1.39e-6 | 0% | 94 | 1.280 |
| Adaptive | 512 | 5.07e-4 | 25.4989 | 2.71e-11 | 93.06% | 162 | 1.346 |
| Adaptive | 1,024 | 5.46e-5 | 25.5040 | 8.80e-15 | 100% | 305 | 1.501 |
| Adaptive | 1,920 | 1.99e-6 | 25.5043 | 8.60e-15 | 100% | 555 | 1.754 |

The slowest contraction ranged from 0.92117 to 0.92685 across masks
grouped by batch. At 512 sweeps MCV fell below the tolerance but five
individual draws failed. At 1,024 the last step received 338, 365 or 358
sweeps. Adaptive reduced tangent error by 80% versus uniform and by 92%
versus flat with the same reserve.

## What did live feedback add?

![Budget, feasibility and cost across both tasks](budget.png)

Dots in the MCV panels mark the per-attempt tolerance for scale. The
plotted means alone cannot establish a pass. Offline and adaptive curves
nearly coincide. At 1,024 sweeps all reserved approaches below were feasible.
Uniform failed for every draw at every tested budget.

| Task | Method at 1,024 | Tangent RMSE | PSNR (dB) | Total (s) |
|---|---|---:|---:|---:|
| C | Uniform | 2.51e-4 | 21.8852 | 1.471 |
| C | Flat + reserve | 5.03e-4 | 21.8846 | 1.462 |
| C | Offline | 1.14e-4 | 21.8858 | 1.470 |
| C | Adaptive | 1.17e-4 | 21.8858 | 1.499 |
| D | Uniform | 2.77e-4 | 25.4990 | 1.460 |
| D | Flat + reserve | 6.74e-4 | 25.4922 | 1.458 |
| D | Offline | 5.40e-5 | 25.5040 | 1.458 |
| D | Adaptive | 5.46e-5 | 25.5040 | 1.501 |

Adaptive improved on flat with the same reserve for all 36 paired image
means on both tasks at 1,024. Mean error was slightly higher than offline.
A fixed 112-sweep final step, imported from the previous pilot, failed on
every draw in both tasks at 512 and 1,920. An additional charged joint
repair made all attempts feasible without removing tangent error. Its
median cost across methods was 0.55 ms for C and 0.67 ms for D per batch.

## Compute and scope

- Totals are median sampler times for 24 draws over three warmed, rotated
  groups. Target time is the measured part spent in target construction
  including live allocation. Joint uses 64 cached targets. A 1,024-sweep
  split uses 2,048 family projections. Each group uses 190 model calls,
  4,560 forward examples and 63 VJPs. Adaptive adds 63 first-family
  residual checks. Timings exclude setup, measurement generation and scoring.
- Median joint factor setup was 0.58 ms in C and 4.29 ms in D. Split
  setup was 0.14 and 0.53 ms. Computing the scheduling spectrum took
  another 0.41 and 4.42 ms. Plan setup for all methods took about 2 ms.
  Calibration took 47.0 s in C and 46.8 s in D, including both perturbation
  sizes, 99,312 forward examples and 4,095 VJPs per problem. Reusing the
  curve amortizes this cost. Joint requires no calibration.
- All 2,736 scored outputs were finite. An independent QR audit reproduced
  the stored distances, pass counts, PSNR and sensitivity curves. The
  [per-group file](metrics.csv) also reports residuals by family, out-of-range
  values, two-draw spread, actual schedules and post-repair metrics.
- These are small CPU pilots with one checkpoint, two geometries, one
  sample count and a finite PPR optimization step. The tested grid does
  not establish a minimum possible budget. The cheap cached joint solution
  makes splitting unattractive for runtime on these particular operators.
