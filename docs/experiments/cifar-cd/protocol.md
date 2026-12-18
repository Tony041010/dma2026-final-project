# Two coupled RGB measurement problems

[Results](README.md) · [Commands](commands.md) · [Original CIFAR-10 PPR protocol](../cifar-ppr/protocol.md)

## Measurements and conditional target

C observes the mean of each 4×4 block on two stride-four grids. The
upper-left corners of the first grid use coordinates 0,4,…,28 on each
axis. The second uses 2,6,…,26 so that all windows fit. This gives 8×8
and 7×7 RGB images. Rank is 339 and 2,733 dimensions remain free.

D first observes 12 random pixel locations per 4×4 block in all channels.
The other sensor blurs the whole image with a normalized separable Gaussian,
σ=1.5 pixels, sampled at 1.5,5.5,…,29.5 on each axis. Each axis uses ten
weights at offsets ±0.5 through ±4.5 and reflection without repeating the
edge. Rank is 2,496 with 576 dimensions free. The mask changes per image
and is shared by both draws.

For first operator A and second H, residual is (Ax−a,Hx−b) on [−1,1].
The desired law conditions CIFAR-10 on these exact observations, defined
by the Euclidean residual tube as its radius tends to zero. We have one
original per observation. Neither joint nor any reconstruction metric
identifies the full true conditional law. Values outside the image cube
are counted. Only displays clip. There is no range projection.

## Projectors and scheduling

Let N be the orthogonal projector onto ker A. P₁ fixes the first observation
by shifting block means (C) or restoring observed pixels (D). The Euclidean
joint target at raw estimate d is

    y = P₁(d)
    P(d) = y + N Hᵀ (H N Hᵀ)⁻¹ (b − H y).

Cache the correction matrix with a Cholesky solve. Each repeated draw
shares its mask factorization. A split sweep applies P₁ then the orthogonal
projection onto Hx=b. For C the second rows are disjoint and HHᵀ=I/16.
For D the rows overlap. Cache a solve with HHᵀ. We execute literal sweeps.
No iterative tolerance, damping or extrapolation enters either geometric
target. Successful Cholesky of the Schur complement verifies independence.
For independent checks the export rebuilds measurements in raster order
and removes the joint normal component by QR, using each original as a
feasible origin. The sampler sees only measurement values and geometry.

The [same FM adaptation of PPR](../cifar-ppr/protocol.md#ppr-adaptation)
uses the frozen 63,308-parameter CNN at update 4,750. Each of 64 steps
predicts with Euler. At noisy times one gradient update through the
denoiser points toward a detached joint or finite-sweep target, followed
by a fresh same-time noise draw. The last step uses the identity denoiser.
Joint denotes exact geometry inside this finite sampler.

The two families now have multiple contraction rates. With L the Cholesky
factor of HHᵀ, use q = 1 − λ_min(L⁻¹ H N Hᵀ L⁻ᵀ), the largest squared
principal cosine across the batch. This is a worst-direction bound on
additional sweeps after the first. The primary adaptive rule uses the
following fixed choices.

1. Reserve min(floor(B/2), 1 + ceil(log(1e−12)/log(q))) sweeps for step
   64. This targets relative contraction when affordable. The cap leaves
   half the work for earlier predictions. It cannot guarantee feasibility.
2. Estimate S on a uniform eight-sweep validation path. Inject a 0.01 RMS
   perturbation parallel to the actual split-minus-joint target separately
   at each step. Replay each suffix with shared noise. Average final tangent
   RMS displacement over all 3,072 coordinates divided by the injected RMS.
   Repeat at 0.005 to check stability. Joint calls for these directions
   are calibration diagnostics.
3. At the first paid sweep on step i measure the batch mean RMS correction
   needed to restore family one. This observable proxy can miss slow
   directions. Forecast future errors from validation. Give each remaining
   prefix step one sweep and allocate extras to the largest Sᵢ Eᵢ q^(kᵢ−1).
   Commit the current count only. No true test image enters that decision.

Uniform splits B equally across 64 steps. Flat splits the prefix evenly
with the same reserve as adaptive. Offline freezes the sensitivity and
error product on validation. Fixed112 runs online with the previous
112-sweep reserve. All controlled schedules keep the exact declared total.

## Evaluation and timing

Use training batch 1 indices 9764–9771 for calibration (seed 20262210).
Test indices 36–71 form three disjoint groups of 12 images with two draws
per image and seeds 20262220/30/40. Mask, source, and refresh use offsets
0/1/2. C and D use the same images and noise paths. Masks affect D only.

C scores full RGB images. D scores the 768 hidden color values. Convert
differences to [0,1] units without clipping. Average per-draw PSNR to the
original. Tangent RMSE measures paired disagreement with joint after
removing correctable normal differences. Two-draw spread uses the same
tangent metric. Bootstrap intervals use 2,000 resamples of paired means
over the 36 images, seed 20262250, conditional on the saved paths and
batch decisions. They are descriptive. MCV is mean Euclidean distance
to the plane in model units. Each attempt must pass both canonical distance
and supplied residual norm at 1e−10. A final extra joint correction is
timed separately and excluded from primary comparisons.

PyTorch uses four CPU threads, float32 network and float64 geometry. Each
group warms joint and adaptive before rotating method order across groups.
Timing includes all 190 model forward calls, 63 VJPs, 64 geometric targets,
and any online decisions. Projection time includes allocation and residual
checks in the target builder. Remaining sampler time includes model work,
noise mixing and bookkeeping. Setup, validation, scoring, terminal repair
and storage are separate. No oracle calls or JVPs occur. Uniform requires
no spectrum computation. Online and offline use the group spectrum.
Timing includes no competing project runs. The shared setup also verifies
the solves. The recorded component timers exclude those diagnostic checks.
