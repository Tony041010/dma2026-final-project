# CIFAR-10 reconstruction protocol

[Results](README.md) · [Commands](commands.md) · [Previous Gaussian study](../sensitivity/README.md)

## Data and target

Use the [official binary CIFAR-10 release](https://www.cs.toronto.edu/~kriz/cifar.html).
The model only sees the first 9,500 images of training batch 1 during
optimization. The following 256 choose a checkpoint by velocity MSE with
fixed times and noise. The next eight calibrate sensitivity. Test images
0–35 form three disjoint groups of 12 with seeds 20262120, 20262130 and
20262140. The two draws per image share its mask. Each group shares source
arrays and refresh noise across all methods. No labels enter the study.

We observe 12 random RGB positions in every nonoverlapping 4×4 block and
the block's per-channel mean. Both observations are noiseless. With M
selecting known pixels and D averaging, the residual is the concatenation
(Mx−y, Dx−b). The target is the true image law given these measurements,
using a Euclidean tube in that residual as its radius tends to zero.
Images are mapped from bytes to [−1,1]. Each of the 192 block/channel
systems has rank 13 in dimension 16. Together they leave 576 tangent
dimensions in 3,072 coordinates. The affine plane extends outside the
image cube. We report the fraction of channels outside [−1,1] separately.
Only figure rendering clips values. We impose no third range constraint.

The empirical dataset provides one held-out original for each observation.
It cannot identify a full conditional law for these masks. We use hidden
pixel reconstruction, paired agreement with joint, and two-draw spread as
distinct diagnostics. Joint denotes the same learned sampler with exact
geometric targets. Neither the model law nor joint is the true conditional.

## Model

Train an unconditional 63,308-parameter CNN by independent linear path
velocity regression. A 2× pixel unshuffle, time channels (t, sin πt, cos πt),
three width-32 residual blocks and pixel shuffle map 32×32 RGB to velocity.
AdamW uses a cosine schedule from 0.001 to 0.0001 over 5,000 updates of
32 images. The minimum validation MSE 0.26054 was at update 4,750. All
samplers and validation probes share that frozen model. Training used seed
20262100 and a separate validation generator at seed +1. The model is
a small CPU pilot with no claim of benchmark image quality.

## PPR adaptation

We follow the predictor, through-denoiser optimization and same-time refresh
order of [Predict-Project-Renoise §3.2, Algorithm 2](https://arxiv.org/html/2601.21033v3).
We use FM time from noise to clean, M=1 and one gradient update per Project.
The previous [source refresh ablation](../renoise/README.md) corrected
endpoints directly. Here the optimization variable is the noisy state.

For step i = 1,…,64 set t=(i−1)/64, u=i/64 and Dᵤ(z)=z+(1−u)v(z,u).

1. Euler predictor y = x + v(x,t)/64.
2. Form d = Dᵤ(y) and a detached target p = P(d) using either the exact
   joint projector or k complete sweeps. One sweep replaces known values
   and then shifts the entire block to its observed mean.
3. For u < 1 take y* = y − 0.25u J_Dᵤ(y)ᵀ(d−p). Compute the vector-Jacobian
   product through the frozen denoiser. Re-evaluate Dᵤ(y*) and draw
   x' = u Dᵤ(y*) + (1−u)ε with independent standard Gaussian ε.
4. At u=1, D₁ is the identity. Take a unit step to p and zero refresh
   variance. This yields the raw output. An optional extra exact projection
   is timed and evaluated separately for every method.

For joint, the gradient in step 3 is the gradient of half the squared
distance to the feasible plane composed with Dᵤ. For a split target we
use a surrogate direction with p held fixed. The split sweeps compute
one target per step. They never add denoiser calls or extra PPR rounds.
This is a finite optimization variant of PPR. Even an exact joint target
does not solve the nonlinear through-denoiser optimization to convergence.

## Geometry and budgets

Joint fixes the known values and distributes the remaining sum discrepancy
uniformly over the four unknown pixels. It takes linear work. Starting
after the first sweep, the normal error contracts by q=12/16=0.75 per
additional sweep. To see this, a common shift a on the known positions
requires an opposite shift −3a on the unknown positions to preserve the
mean. Resetting the known positions and restoring the mean leaves 0.75a
on the known positions. Thus after one sweep the RMS plane distance can
be recovered from the known residual norm divided by √(3072(1−q)).

Uniform uses the union of {1,2,4,8,16,30,64} and {10,20,…,100}. Compare
512 and 1,920 total literal sweeps per draw. Increasing uses 3/8/13 or
10/30/50 over 21/22/21 steps. At 1,920, Combined uses 10/15/50/380 over
21/22/20/1 steps. Legacy residual uses the [earlier controller](../sweep-schedule/README.md).
Each new schedule keeps 112 sweeps for the final step, leaving 400 or
1,808 in the prefix. This choice makes q¹¹¹ less than 1.4e-14 in exact
arithmetic. Actual success is checked from saved images.

| Prefix | Decision |
|---|---|
| Flat + reserve | Split the prefix evenly, assigning remainders to earlier steps |
| Increasing + reserve | Distribute in a 1:3:5 ratio over three equal windows with cumulative rounding |
| Error only | Weight steps by live error at the current step and calibrated error at future steps |
| S only | Use calibrated CIFAR-10 sensitivity as weight |
| Offline | Use calibrated sensitivity times calibrated error |
| Transfer | Use the 4D 15° Both sensitivity in place of CIFAR-10 sensitivity, retaining CIFAR-10 error forecasts and live updates |
| S adaptive | Use CIFAR-10 sensitivity times live or forecast error |

After one minimum sweep per prefix step, allocate each additional sweep
by largest remaining wᵢ q^(kᵢ−1). Online rules measure batch mean plane
RMS after the first paid sweep and recompute the remaining allocation.
Unknown future errors use the calibration baseline. This greedy allocation
optimizes a fixed-weight proxy. It has no guarantee for the complete sampler.

## Sensitivity and evaluation

Cache the baseline path at eight sweeps per step. At each step perturb
the split target p along the unit RMS direction p−P_joint(d), adding RMS
0.01 per image. Repeat the suffix with identical noise. Use the mean
final tangent RMS change over all 3,072 coordinates divided by 0.01 as S.
Repeat with 0.005 for stability. This measures sensitivity to the target
used in a VJP. The Gaussian study perturbed the corrected endpoint directly.
Only calibration uses a joint projector to construct these probe directions.

For reconstruction, convert differences to the [0,1] scale and average
per-draw PSNR and RMSE over the 768 unobserved channel values. Tangent RMSE
to joint first zeros known positions and removes each unknown block mean
from paired output differences. This isolates error surviving exact repair.
Two-draw spread uses the same tangent RMSE between draws. A descriptive
match requires mean tangent RMSE ≤ 1/255 in each group. MCV is the mean
Euclidean distance to the plane on the model scale. Strict feasibility
requires that distance and the supplied residual norm each ≤ 1e-10 per
image. Raw and repaired metrics count every attempt. Paired intervals
resample 36 image means with replacement 2,000 times, conditional on the
saved masks and noise. Batch-wide schedules couple draws, so intervals
are descriptive and do not capture retraining or recalibration variation.

The runs use four PyTorch CPU threads, float32 CNN and float64 states,
statistics and projections. Each draw uses 190 network evaluations and
63 VJPs. The final identity denoiser requires no network. Each batch of
24 draws uses 4,560 forward examples. Each sweep runs two batched family
maps. No linear solves, JVPs or oracle calls are needed. Model training,
curve estimation, loading, measurement generation, plan setup, terminal
repair and metric computation are outside sampler times. Online decisions
are inside sampler times. Each group runs methods sequentially in fixed
order. Median times summarize three groups, with no speed guarantee.
