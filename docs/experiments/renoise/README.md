# What does refreshing the noise contribute?

[Experiment index](../README.md) · [Reproduce](commands.md) · [Metrics](metrics.csv) · [Controls and intervals](checks.json) · [Run index](run-index.json)

**Resampling the source lowered conditional error but concentrated the samples too
tightly. Adding endpoint uncertainty restored much of the lost spread.** Eight
alternating sweeps still left a large bias at 5°. We saw no clear advantage for
spending half the model calls on same-time corrections.

## Learned model at 5°

The two constraints fix x₁ = x₂ = 2. At correlation 0.9 the true free coordinates
(x₃, x₄) have mean (1.8, 1.8) and covariance 0.19 I. The table gives the mean of
the two marginal variances and 16-direction sliced Wasserstein-1 distance (SW₁)
to 10,000 conditional draws. Lower SW₁ is better. Each cell uses all 2,000 samples,
including infeasible points, before any terminal correction. The independent
conditional sample control scores 0.01068.

| Update | Joint SW₁ | Joint variance | 8 sweeps SW₁ | 8 sweeps variance | Accelerated SW₁ |
|---|---:|---:|---:|---:|---:|
| Fixed source | 0.51397 | 1.1136 | 1.20869 | 2.9190 | 0.51397 |
| Endpoint noise only | 0.53927 | 1.1814 | 1.22506 | 3.0305 | 0.53927 |
| Fresh source only | 0.14487 | 0.0803 | 0.77571 | 0.1682 | 0.14487 |
| Both | **0.07560** | **0.1788** | **0.76049** | 0.3546 | **0.07560** |

![Free-coordinate samples before terminal correction with the true conditional 95% contour](learned.png)

The largest reduction came from refreshing the source. Joint projection with
both noises retained some mean bias at (1.695, 1.747). With eight sweeps the
mean was (1.873, 0.607), even though noise refresh reduced the error. A variance
near 0.19 alone can therefore be misleading.

The direct SW₁ distance between the joint and eight-sweep output distributions
was 0.82318, 0.82021, 0.73733 and 0.73426 in table order. For both noises this
distance grew from 0 at 90° to 0.00048 at 45°, 0.12316 at 15° and 0.73426 at 5°.
The uncoupled oracle (ρ = 0) showed no free-coordinate discrepancy. The coupled
unconditional Gaussian FM oracle at 5° also benefited from refresh. Joint SW₁
was 0.67084, 0.71233, 0.13068 and 0.09725 in table order. These oracle runs
retain the same endpoint update and discretization as the learned model.

### Feasibility, support and controls

The Gaussian has full ambient support. Its conditional support is the affine
plane. At 5° all joint and accelerated samples met both the supplied residual
and canonical distance tolerance of 1e-10. No eight-sweep sample did. With
both noises, mean canonical distance was 0.93263 after eight sweeps per query.
An extra terminal joint projection brought all samples onto the plane without
changing x₃ or x₄. Thus it leaves the free-coordinate errors above unchanged.
Across all confirmation cases, accelerated and joint samples agreed within
1.13e-13 in maximum absolute coordinate difference. There were no nonfinite
samples or failed solves. M0 (Euler) and M1 (the same outputs projected at the
end) both scored 1.66138 on free SW₁ in the learned 5° case.

### Paired effects on SW₁

Each contrast subtracts the score with a fixed source from the score with a
fresh source. The interaction subtracts the first contrast from the second.

| Learned, 5° | No endpoint noise | With endpoint noise | Interaction |
|---|---:|---:|---:|
| Joint | −0.36910 | −0.46368 | −0.09458 |
| 95% interval | [−0.38527, −0.34896] | [−0.48333, −0.44015] | [−0.10687, −0.07860] |
| 8 sweeps | −0.43298 | −0.46457 | −0.03159 |
| 95% interval | [−0.46927, −0.39459] | [−0.50231, −0.42746] | [−0.04363, −0.01993] |

Intervals use 256 paired percentile bootstrap draws of sample indices shared
by all four cells, with a fixed reference and checkpoint. They omit training
and reference variability and have no multiple-comparison adjustment.

## Using the same number of model evaluations

For the secondary comparison, 32 × 2 reevaluates the model after one same-time
project–renoise update per interval. At t = 0 this first update simply redraws
the source. At each later time the corrected endpoint contributes to the state.
The first column costs half as many evaluations as the last two.

| Learned SW₁ at 5° | 32 × 1 | 32 × 2 | 64 × 1 |
|---|---:|---:|---:|
| Joint, fresh source | 0.21313 | 0.14505 | 0.14487 |
| Joint, both | 0.19568 | 0.07754 | 0.07560 |
| 8 sweeps, fresh source | 0.89986 | 0.77484 | 0.77571 |
| 8 sweeps, both | 0.91001 | 0.76002 | 0.76049 |

Repeating improved over 32 × 1. The small differences at equal evaluation
counts do not establish superiority or equivalence. Only one training seed and
one confirmation pool were used.

## Intervention and scope

We adapt the forward resampling idea in [Predict-Project-Renoise, Algorithm 2](https://arxiv.org/abs/2601.21033)
to the repository's straight-line FM path. PPR optimizes the noisy input through
the denoiser and repeats corrections at the current noise level. Here we project
the predicted endpoint directly and separately test a same-time repeat. The
experiment isolates noise choices and does not reproduce the full PPR algorithm.

At time t predict d = x + (1−t)v(x,t). For an endpoint noise switch u in {0,1}
and independent standard Gaussian draws η and ε, use

$$
z = P\left(d+u\frac{1-t}{\sqrt{t^2+(1-t)^2}}\eta\right),\qquad
x_s = (1-s)\epsilon + s z.
$$

The fixed-source cells reuse the initial source for ε. Refresh cells redraw ε
at every evaluation. The usual s is the next grid point. A same-time update
uses s = t before advancing. Each role has an independent stream restarted
across compatible cells, so disabling one draw preserves pairing of the other.
The final ε draw is counted even though its coefficient vanishes.

P is joint Euclidean projection, eight ordered two-family sweeps, or the
[two-sweep extrapolation](../split-repair/analysis.md). For joint affine
projection the noise can equivalently be added in the tangent space after
projection. With finite sweeps we perturb before projection so normal residuals
can persist. The fixed joint and split cells recover M3 and M5. The joint cell
with both switches on recovers the project's [FLOWER](https://arxiv.org/abs/2509.26287)
noiseless affine baseline F0. The contribution here is the paired comparison.

### Protocol and costs

- Centered 4D Gaussian with unit variances and correlations ρ between (1,3)
  and (2,4). The target is the true-data conditional defined by shrinking
  the Euclidean tube around Ax = b. Rotating constraint normals preserves the
  intersection. The model has access only to the unconditional velocity.
- Six oracle validation cases used seed 20261701, offset (1,−1), 128 samples,
  1,000 references and 32 steps. Twelve confirmation cases used seed 20261711,
  offset (2,2), four angles, oracle ρ = 0 and 0.9, and learned ρ = 0.9.
  The frozen float32 MLP at update 9,800 matches the previous study's SHA-256.
  Sampling arrays use float64. Compare methods within this fresh pool.
- The 64-evaluation runs used 1,024 batch calls (128,000 model or oracle
  examples), zero VJPs/JVPs, and 0, 512,000 or 1,024,000 additional scalar
  normal draws. Joint, eight-sweep and accelerated runs used 1,024, 16,384
  and 4,096 batched projection solves respectively. The terminal diagnostic
  adds 16 solves, recorded separately.
- For the learned 5° case with both noises, measured sampler times in the same
  order were 0.261, 0.482 and 0.258 seconds on one CPU thread. These single
  timings include tracing and exclude setup, reference generation, metrics and
  terminal diagnostics. See the CSV for per-method costs, checks for reference
  controls and the raw run summaries for setup and reference times.
