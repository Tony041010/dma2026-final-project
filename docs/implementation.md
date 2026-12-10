# Practical implementation guide

Sections 1–3 of [spec.md](../spec.md) define the research method. This guide describes the implemented workflow. The current primary protocol replaces the earlier hand-designed morphology mixture with a declared connected-grid sampling target. The old generators remain controls.

## 1. Define the task and probability distribution

For a grid of `L = H*W` cells and a requested black-cell count `m`, valid layouts have exactly `m` occupied cells in one four-neighbor component. No wraparound, visual-style preference, or hole prohibition is imposed.

The clean-data target at each count is uniform over all valid **placed grids inside that box**. This differs from uniform sampling of abstract shapes up to translation. Choose counts with equal frequency in the training data; conditional on each count, aim to explore the valid-grid distribution. The normalizing count is unknown at realistic resolutions.

The current data are finite MCMC draws with a uniform stationary target. They are approximate; diagnostics do not prove exact uniformity or independence. This limitation is recorded with the artifacts.

## 2. Generate connected fixed-count data

Implementation: `connected.py` (`GridSpace`, `ConnectedChain`, `ConnectedDataConfig`, `save_connected_dataset`). Existing `data.py` loads the common dataset format and still implements legacy procedural controls.

One local proposal:

1. Choose an occupied cell uniformly and remove it, leaving a temporary set `R`.
2. Choose uniformly from empty cells adjacent to `R`, clipped to the finite box. For a one-cell target, choose anywhere in the box.
3. Insert that cell and keep the result only if the completed grid is connected. Otherwise stay at the old state.
4. Keep rejection/self-transition steps in the chain; do not resample until a move succeeds.

Forward and reverse moves share the same `R`, so their proposal probabilities agree. This particular boundary proposal needs no Metropolis degree correction. Choosing uniformly among only currently legal final moves would be a different proposal and generally require a correction.

The kernel mixes local swaps with symmetric rotations/reflections, single-cell translations that stay inside the box, and lazy holds. Bitboard flood fill checks connectivity. Every retained state has the original count and is connected.

Current production settings:

| Setting | Value |
| --- | --- |
| Resolution | 8×8 or 16×16 |
| Training counts | Every integer 16–32 or 64–128 |
| Draws per count | 64 train, 32 validation, 32 test |
| Chains per split/count | 2, independently seeded |
| Warm-up | 256 sweeps |
| Sample spacing | 8 sweeps |
| Sweep definition | `m` kernel steps, including holds/rejections |

Use independent split/count seeds. Keep repeated observations and different placements/orientations because they are legitimate probability mass. Record observed duplicates and split overlaps. Do not silently deduplicate, rebalance morphology families, or discard boundary-touching grids: those actions change the target.

Save arrays, hashes, per-sample chain IDs, initialization, exact schedules, kernel settings, counters, environment metadata, and a sampling-status disclaimer. Atomic `parts/` checkpoints permit interruption/resume; `generation.json` records progress. See root README for `--resume-data` and `--max-groups`.

## 3. Validate the generator before using its samples

Exact validation enumerates all valid states on tiny grids, constructs the implemented transition matrix, checks row sums, detailed balance, uniform stationarity, and state-graph reachability. Exact finite-time total-variation traces are available for those tiny cases.

At larger resolutions, compare independent starts (scan, compact, snake, growth), record warm-up and retained traces, and compute rank-normalized folded split-Rhat and bulk ESS for several observables. Check perimeter, holes, thin-cell fraction, bottlenecks, and centroids. Constant observables are marked as uninformative. A preferred Rhat guide is 1.01; passing it is not a certificate for the full high-dimensional distribution.

`connected_study.py` provides the empirical matrix and plots; `mixing.py` implements the diagnostics. `data_audit.py` provides broader connected-shape descriptors. Judge their distributions against independent target samples, not arbitrary aesthetic quotas.

## 4. Train one masked FM denoiser per resolution

Use a Transformer with token embeddings for `0`, `1`, and `MASK`, row/column positions, and a generation-time embedding. Main settings remain four layers, width 128, four heads. Output shape is `[batch, H*W, 2]`.

One update:

1. Draw a batch of clean connected layouts spanning the configured count range.
2. Sample one `t` uniformly from `[0,1)` per example.
3. Reveal each cell independently with probability `t`; mask the rest.
4. Predict each original binary value using the corrupted grid and `t`.
5. Sum cross-entropy over masked positions per example, then average examples. An all-visible example contributes zero.
6. Optimize with AdamW; validate and checkpoint. No connectivity or area loss is added.

The model learns clean-token posterior marginals for the linear mask-source DFM path. It is not a continuous velocity network. The requested inference count is not a model input. Freeze one selected checkpoint and reuse it across all repair methods and counts at that resolution.

Training stores model/optimizer/random states, configuration, dataset identity, and validation loss/accuracy by mask fraction. Resume must keep the dataset/model/training settings except the extended step budget. Full convergence and generation quality require later experiments; the current validation only uses two-update smoke runs.

## 5. Base generation and common initialization

Start all `H*W` cells masked. For `T` generation steps, evaluate the current grid at `t = j/T`. Independently reveal each remaining mask with probability `1/(T-j)` and sample its value from the model. Previously revealed cells stay fixed. The final step reveals all remaining masks; never evaluate a singular endpoint rate.

Record each cell's probability of value one when assigned. Reuse complete drafts and those scores across repair variants.

For target `m`, shared count adjustment removes the lowest-score occupied cells if there are too many, or fills the highest-score empty cells if there are too few. Randomize ties reproducibly and save the resulting initialized grid once. Baseline count corrections later reuse the original draft scores.

## 6. Repair and baselines

The selected block contains empty cells on a shortest path between occupied components and occupied donor cells. Begin with a maximum of eight selected cells. Mask the block and evaluate the frozen model once at `t = 1 - selected_block_size/L`.

For our method, enumerate only assignments with the block's existing occupied count. Score each with model log probabilities minus `beta` times the resulting connectivity penalty, normalize stably, and sample categorically. The count remains exact. Connectivity is encouraged, not guaranteed to improve per draw. Stop when connected or the round budget is exhausted and keep failures in all attempt counts.

Controls share the checkpoint, initial drafts, count adjustment, and selection rule:

- `raw`: return the base draft.
- `count_only`: return shared initialization.
- `independent`: independently reconstruct selected cells, then correct count.
- `weighted_free`: enumerate all assignments using the same model/connectivity scores, then correct count.
- `count_preserving`: our restricted-support operator.
- `uniform_weights`: our operator with uniform probabilities and no model call.
- `random_blocks`: our operator using random cells at the directed block's size.

The primary mechanism comparison is `count_preserving` versus `weighted_free`. Do not label `weighted_free` independent. The correction-damage trace measures whether restoring count destroys connectivity. Rejection sampling remains a planned baseline.

## 7. Diversity and distribution fit

Implementation: `diversity.py`; reused by the dataset study and FM evaluation.

First filter outputs by joint validity at a fixed requested count. Report the number of valid outputs; do not hide failures by reporting only valid-sample quality.

Report:

- Exact-grid unique fraction and unique valid throughput.
- Mean pairwise normalized Hamming distance, including repeated observations, for both outputs and same-count references.
- Pixel-kernel Vendi score: effective sample diversity using an RBF of normalized Hamming distance.
- Shape-kernel Vendi score: effective diversity using ten interpretable geometry/topology descriptors, excluding placement/orientation.
- Pixel/shape MMD-squared estimates and reference kNN coverage: distribution-fit diagnostics relative to the target reference.

Both kernels are positive semidefinite Gaussian kernels. Fit bandwidths and shape standardization on connected validation references at the requested count, then save them in `diversity_calibration.json`. Reuse them for test evaluation. References are sampled with a separate RNG stream, so every method sees the same reference subset.

The matched comparison defaults to 32 outputs and references. Insufficient valid outputs or references make it unavailable; never silently shrink the requested sample size for an unsuccessful method. Vendi depends on sample size and kernel. High Vendi alone can reward outputs far from the intended distribution. Retain slightly negative unbiased MMD estimates; they are finite-sample fluctuations, not negative population distances. Coverage uses closed kNN balls because grid distances have ties, and needs reference-versus-reference calibration.

Current shape features are normalized perimeter, compactness, thin/interior-cell fractions, articulation fraction, bottleneck severity, hole count/area, largest-hole area/area, bounding-box fill, and log covariance aspect ratio. They are incomplete structural summaries, so retain raw-grid comparisons as well.

## 8. Experiment matrix and limitations

Main evaluation counts: 64/80/96/112/128 at 16×16; 16/20/24/28/32 at 8×8. Reuse one frozen model and draft pool per resolution. Counts are varied between evaluations and fixed exactly within each requested output.

Sweep repair budgets 4/8/16/32. Compare block size eight primarily and twelve as a checker-cost ablation. Later check base-generation steps 32/64/128: at equal step count, larger grids reveal more cells simultaneously, so resolution and discretization error can be confounded.

Match maximum model-evaluation budgets across model-guided repairs and report actual model calls, checker calls, and wall time including initialization, enumeration, and selection. Uniform-weight repair reports its actual zero repair-model-call cost. Timing excludes offline metrics/serialization; GPU timing synchronizes operations.

Choose settings using validation, then freeze them for final testing. The primary target has changed explicitly from mixed connected/disconnected procedural clean training to connected approximate-uniform clean training. Natural disconnected FM drafts still supply inference failures; controlled corruption banks remain secondary debugging tests.

See [connected sampling results](experiments/connected-sampling.md) for exact checks, data artifacts, plots, kernel controls, and scientific limitations. All commands are documented in the [root README](../README.md).
