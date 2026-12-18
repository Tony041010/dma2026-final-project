# Which projection errors survive to the final sample?

[Project report](../../PROJECT_REPORT.md) · [Curve data](curves.csv) · [Summary](summary.csv) · [All schedules and costs](metrics.csv) · [Run index](run-index.json) · [Commands](commands.md)

**Late errors have the largest effect on the free coordinates.** At 15°,
sensitivity peaked at step 54 for Both and 56 for Original. Weighting it by
the one-sweep error moved both peaks to step 53. With the same 1,920 sweeps
as [Combined](../sweep-schedule/README.md), the online rule cut Both's
distance to joint by 77% and retained 100% feasibility. A fixed schedule
computed on validation data captured most of that gain.

## Experiment A · Paired perturbations

![Sensitivity of final free coordinates at all three angles](sensitivity.png)

The shaded band marks steps 46–54, the most consequential nine-step cut in
the earlier 15° reallocation experiment. Here we inject an error at one
step while holding all other sweep counts constant. Both uses endpoint
uncertainty and fresh interpolation noise. Original reuses the initial
source without endpoint noise.

We ran the frozen 4D model on 256 validation sources (seed 20262000).
Each baseline used 30 ordered sweeps per step, evaluated through the exact
finite matrix power. At step i, immediately after projection and before
interpolation, add h times the unit vector along that sample's remaining
normal error. After projecting onto plane two the normal error is parallel
to (−sin θ, cos θ, 0, 0). Its sign comes from the projected point relative
to the intersection, with positive sign at a tie. Use h = 0.01 and replay
the entire trajectory with identical source and noise draws.

For each step we average the Euclidean displacement of the final (x₃,x₄)
pair divided by h over matched samples. This is a directional sample
response. We measure distribution changes separately in Experiment B.
At 15° with Both, a 0.01 error on step 54 moved the final free coordinates
by 0.000763 on average. Step 64 had exactly zero effect on these coordinates
because no later network query can transfer normal error into them.

| Angle | Both peak step | Both peak S | Original peak step | Original peak S | Peak of S × error, Both / Original |
|---|---:|---:|---:|---:|---:|
| 10° | 54 | 0.10411 | 55 | 0.10560 | 52 / 53 |
| 15° | 54 | 0.07626 | 56 | 0.07804 | 53 / 53 |
| 20° | 54 | 0.06983 | 56 | 0.07149 | 53 / 53 |

Halving h to 0.005 kept every peak step unchanged. Maximum absolute change
in the mean curves was below 1.18e-5. Very small early responses can fall
below the float32 network's resolution. An independent-coordinate Gaussian
oracle test verified zero free response. The correlated oracle produced a
nonzero response and a zero final-step response.

## Experiment B · Fixed-budget allocation

![Validation signals and observed sweep allocations](allocation.png)

Left, the mean supplied residual after one sweep is largest early, when the
final response is small. Each line is normalized to its own maximum. Right,
the budget shifts toward the late steps. With Both at 15° the online method
spent 636–637 sweeps on steps 46–54 and 51 total on steps 1–36. The plot
omits step 64, which received 380 in all three displayed schedules.

### How we assigned sweeps

We kept the previous uniform, increasing, residual-adaptive and Combined
controls unchanged. Combined uses 10/15/50/380 sweeps on steps
1–21/22–43/44–63/64. Each new allocation also reserves 380 for step 64,
leaving 1,540 for steps 1–63. Each of these steps gets one sweep initially.
For a fixed endpoint, each extra sweep contracts the remaining error by
q = cos² θ. Greedily give the next sweep to the largest remaining score
wᵢ q^(kᵢ−1), where kᵢ is the current allocation. Break ties by step order.
This minimizes a separable proxy for error with fixed weights. Subsequent
model inputs can change, so we test the resulting schedules empirically.

| Method | Weight wᵢ for the first 63 steps |
|---|---|
| Flat + reserve | 1, yielding 24 or 25 sweeps per step |
| S only | Validation sensitivity Sᵢ |
| Offline | Sᵢ × validation mean one-sweep residual |
| Error only | Current mean one-sweep residual, validation forecast for future steps |
| S adaptive | Sᵢ × current mean one-sweep residual, validation forecast for future steps |

The two online rules reallocate the remaining prefix budget before committing
each step. Only the first sweep at the current step is observed and charged
before that decision. The forecast is the validation baseline's mean supplied
residual norm after one sweep at each future step. At a fixed angle this norm
is proportional to canonical distance on plane two. S always comes from
the 0.01 probes for the corresponding angle and sampler. No test trajectories
or true conditional references are used for calibration.

### Results at 15°

Each row averages three fresh paired pools of 2,000 attempts. Both SW₁
columns use 16 free-coordinate directions and all finite samples before
any extra repair. To joint measures the discrepancy from the matched joint
sampler. To truth uses independent true conditional samples. Pass requires
both supplied residual norm and canonical distance ≤ 10⁻¹⁰ per attempt.
MCV is mean canonical distance. Time is median sampler seconds per pool.

| Both | To joint ↓ | To truth ↓ | MCV ↓ | Pass | Time (s) |
|---|---:|---:|---:|---:|---:|
| Joint | 0 | 0.070198 | 8.62e-16 | 100% | 0.075 |
| Uniform | 0.012166 | 0.072303 | 2.51e-3 | 0% | 0.241 |
| Increasing | 0.003421 | 0.070629 | 5.98e-4 | 0% | 0.236 |
| Previous residual adaptive | 0.019272 | 0.074604 | 5.99e-4 | 0% | 0.245 |
| Combined | 0.005725 | 0.071156 | 6.92e-14 | 100% | 0.236 |
| Flat + reserve | 0.020074 | 0.074738 | 7.71e-14 | 100% | 0.232 |
| Error only | 0.141570 | 0.162920 | 1.37e-12 | 100% | 0.255 |
| S only | 0.002562 | 0.070708 | 6.93e-14 | 100% | 0.235 |
| Offline | 0.001370 | 0.070412 | 8.26e-14 | 100% | 0.237 |
| **S adaptive** | **0.001300** | **0.070385** | **8.26e-14** | **100%** | **0.264** |

For Both, the paired distance to joint fell from 0.00570–0.00574 for
Combined to 0.00129–0.00131 with S adaptive. Mean improvement against
truth was only 0.00077. Online feedback improved on Offline by about
0.00007 to joint and 0.000027 to truth, at roughly 12% more sampler time.

For Original, Combined, Offline and S adaptive scored 0.00560, 0.00164 and
0.00162 to joint. Their truth scores were 0.53425, 0.53266 and 0.53267.
Joint itself scored 0.53205. Improving agreement with a biased sampler
leaves substantial conditional error.

### Angle checks and limitations

| Angle | Sampler | Combined to joint | S adaptive to joint | Worst pool to joint | S adaptive MCV | S adaptive pass |
|---|---|---:|---:|---:|---:|---:|
| 10° | Both | 0.03076 | 0.01250 | 0.01259 | 5.82e-7 | 0% |
| 10° | Original | 0.03256 | 0.01512 | 0.01516 | 4.98e-7 | 0.017% |
| 15° | Both | 0.00572 | 0.00130 | 0.00131 | 8.26e-14 | 100% |
| 15° | Original | 0.00560 | 0.00162 | 0.00163 | 9.00e-14 | 100% |
| 20° | Both | 0.00134 | 0.000089 | 0.000089 | 1.19e-15 | 100% |
| 20° | Original | 0.00118 | 0.000112 | 0.000113 | 1.17e-15 | 100% |

S adaptive beat Combined on both distances in all 18 paired comparisons.
It beat Offline on distance to joint in 18/18 and on truth in 12/18.
These comparisons share three sampling pools and one trained model. At
10° the same budget and reserve failed both the ≤ 0.01 direct-distance
test and strict feasibility. Each angle has its own calibrated curve. We
have not tested transfer of a single curve to other geometries or step counts.

## Target, checks and cost

- The [same 4D Gaussian](../../PROJECT_REPORT.md) has ρ = 0.9, full ambient
  support and rank-two residual (x₁−2, cos θ (x₁−2) + sin θ (x₂−2)).
  In the zero-width Euclidean tube limit the true conditional lies on
  x₁=x₂=2 with free law N((1.8,1.8), 0.19 I). Seeds 20262010, 20262020
  and 20262030 each use 10,000 references. Independent reference checks
  ranged from 0.01187 to 0.01746. Shared paths reduce noise in comparisons
  with joint. Source, reference, control, endpoint noise and refresh noise
  use seed offsets 0, 1, 2, 4 and 5.
- A used 129 trajectories per angle and mode including the baseline and
  stability check. All six sets took 11.35 s in total including output
  storage, 49,536 network calls and 12,681,216 examples. Each set used
  8,256 powered maps plus 64 diagnostic one-sweep maps. For Both at 15°
  the baseline and primary probes alone took 1.03 s of sampler time.
- B ran 180 trajectories sequentially on single-thread CPU with float64
  states and float32 network. Each split trajectory used 1,920 literal
  sweeps, 3,840 batched family solves, 64 network calls and 128,000 examples.
  Joint used 64 stacked solves. Online feedback used 63 extra residual checks
  versus 64 in the previous adaptive rule. Zero oracle calls, JVPs or VJPs.
  Time includes tracing and online allocation, excluding calibration,
  controller setup (median 0.0011 s across all methods per case), references,
  metrics and terminal repair. Joint remains fastest on this problem.
- No nonfinite outputs or failed solves. A separately timed terminal solve
  made all B samples feasible with unchanged free coordinates. Saved-sample
  checks recomputed both SW₁ scores and canonical distances, checked hashes,
  rank, budgets, final perturbation size and all six paired curves.
