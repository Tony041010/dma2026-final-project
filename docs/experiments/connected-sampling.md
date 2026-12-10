# Connected-grid sampling and diversity study

Date: 2026-12-10. This is the current primary data/evaluation protocol. It replaces the v2 morphology-mixture recommendation, while preserving v2 as a control. No full FM training or learned-model repair-performance experiment was run.

The main comparison scores and exact validation results are also retained in [machine-readable form](connected-sampling-results.json).

## Current decision and where to find everything

Use the connected fixed-count MCMC generator as the primary data source. Keep the old growth/walk generator as a distribution control. Train one model per resolution on a balanced mixture of every integer occupied count from 25% to 50%; compare inference methods at the same requested count using the same frozen model and shared starting drafts. The initial five evaluation counts per resolution are listed below.

The evaluation conclusion is to report **validity together with distribution fit and diversity**, rather than maximize a single diversity score:

- Constraint success: exact occupied count and one four-neighbor component, over all attempts.
- Reference fit: pixel and shape MMD² (lower discrepancy) and kNN reference coverage, compared with independent reference-versus-reference results.
- Diversity: pixel and shape Vendi relative to the same-count reference; also report exact uniqueness and normalized Hamming distance. A larger Vendi score is not automatically better.
- Compare equal sample counts, freeze feature scaling/kernel choices on validation, and report unavailable if there are too few valid outputs. Report model/checker calls and time alongside quality for inference comparisons.

| Item | Location / setting |
| --- | --- |
| Generation algorithm and provenance | [connected.py](../../src/block_repair/connected.py): `ConnectedChain`, `ConnectedDataConfig`, `save_connected_dataset` |
| Shared diversity implementations | [diversity.py](../../src/block_repair/diversity.py); integrated through [evaluation.py](../../src/block_repair/evaluation.py) |
| Analysis and visualization entry point | [connected_study.py](../../src/block_repair/connected_study.py) |
| Mixing diagnostics | [mixing.py](../../src/block_repair/mixing.py) |
| 8×8 production config | [data-connected8.toml](../../configs/data-connected8.toml), all counts 16–32 |
| 16×16 production config | [data-connected16.toml](../../configs/data-connected16.toml), all counts 64–128 |
| Saved 8×8 data | `local/data/connected8-v3/` |
| Saved 16×16 data | `local/data/connected16-v3/` |
| Data files within either directory | `grids.npz` contains train/validation/test arrays; `manifest.json` records configuration, provenance, hashes, overlap; `parts/` holds resumable split/count chunks |
| Production schedule | Seed 100; two chains per split/count; 256 warm-up sweeps; eight sweeps between saved draws; a sweep is `m` proposals |
| Saved main analysis | `local/runs/connected-study-002/` |
| Saved longer mixing checks | `local/runs/connected-longcheck-001/` |
| Saved final dataset audit | `local/runs/connected-production-001/` |
| Shareable figures | [figures/connected-sampling/](figures/connected-sampling/) |

All paths are relative to the repository root unless linked relative to this document. Generated data and full run artifacts under `local/` are Git-ignored; this report, the condensed results JSON, code/configs, and the figure copies under `docs/` can be shared through Git. The sampler targets a uniform stationary distribution, but its saved finite-chain draws are approximate. Commands to reproduce generation, analysis, and the smoke check appear in the Reproduction section.

## Objective and target law

We generate binary layouts inside a fixed box with exactly `m` black cells in one four-neighbor component. Every valid placed arrangement is acceptable; there is no additional shape-style objective.

The intended conditional distribution is uniform over those valid placed grids. Counts are balanced in training, so the joint target first chooses a count uniformly and then chooses a valid grid at that count. This is not uniform over the union of all counts, nor uniform over abstract shapes up to translation. The fixed-count normalizer is unknown at realistic grid sizes.

This choice makes data generation and evaluation compatible. Independent samples from the same target define reference diversity and distribution fit. High diversity from a different shape prior is not automatically better, and an uncommon visual category is not automatically a defect of the target distribution.

## Implemented sampler and its guarantee boundary

Code: `src/block_repair/connected.py`. The design is motivated by [fixed-size polyomino sampling](https://doi.org/10.1007/s11009-025-10236-9), but adapts to finite **placed** grids. It does not inherit the paper's translation-quotient mixing bound.

For one local move, remove a uniformly chosen occupied cell `i`, leaving `R`. Uniformly choose an empty neighbor `j` of `R` inside the box. Insert `j`; accept if the completed grid is connected, otherwise retain the old grid. `R` itself is allowed to be disconnected. With a singleton, choose a replacement anywhere in the box.

Forward/reverse states share exactly the same `R`. Both proposals therefore have probability `1/(m * number_of_empty_neighbors(R))`. This establishes symmetry for this specific proposal. Simply choosing uniformly among currently legal final neighbors would instead require a proposal correction. Rejections and self moves are retained, not resampled away.

Default step mixture: 80% local proposals, 10% holds, 5% uniformly sampled square symmetries, 5% symmetric one-cell translations with out-of-box proposals rejected. All kernels preserve the fixed-count uniform stationary law. Connectivity checks use bitboard flood fill without wrapped edges.

**Uniform stationarity is established by the kernel construction; finite samples are approximate MCMC draws.** We do not claim certified total-variation accuracy or independence at 8×8/16×16. Empirical checks below constrain that uncertainty but cannot remove it.

## Exact tiny-grid validation

All valid states and the complete implemented transition matrix were enumerated:

| Grid / area | Valid placed states | Target probability per state | Maximum detailed-balance error | Reachable states |
| --- | --- | --- | --- | --- |
| 3×3 / 4 | 36 | 1/36 | 0 numerically | 36/36 |
| 3×4 / 5 | 116 | 1/116 | 0 numerically | 116/116 |

Maximum row-sum error was below `5e-16`; uniform-stationarity error was below `2e-17`. Starting at one state, exact total-variation error after 64 steps was `3.28e-6` and `1.95e-4`; after 256 steps both were below `5e-15`. These are exact finite-state calculations for these two examples, not predictions for a 16×16 grid.

Tests also cover 2×3, singleton/full occupancy cases, bitboard/grid connectivity agreement, empirical tiny-grid frequencies, preserved counts, and resume equivalence.

## Main diagnostic matrix

Study arrays: `local/runs/connected-study-001/`. Final metric comparisons/plots: `local/runs/connected-study-002/`.

`002` reuses the same saved chains and recalculates scores with separate sample/reference RNG streams, ensuring the **same reference subset for every compared generator**. It is not a second independent Monte Carlo replicate. Original chain timing and mixing values are unchanged.

Conditions:

- 8×8 counts 16/20/24/28/32; 16×16 counts 64/80/96/112/128.
- Dense easy controls at 60/64 and 240/256.
- Four independent starts per condition: scan, compact, snake, frontier growth.
- 256 warm-up sweeps, 128 retained draws per chain, four sweeps between draws. One sweep is `m` kernel steps, including rejected/hold steps.
- An additional independently seeded chain supplies 128 calibration draws per condition.
- Chain groups 0–1 and 2–3 form separate sample/reference ensembles. The metric comparison uses 128 observations from each; retained samples within chains can still be correlated.

All 6,144 main retained-chain grids and all calibration grids satisfied count/connectivity checks. The visible example sheets show first retained examples, not quality-selected shapes.

## Mixing diagnostics and longer checks

Code: `mixing.py`. We compute rank-normalized folded split-Rhat and initial-positive/monotone-sequence bulk ESS, following [Vehtari et al.](https://arxiv.org/abs/1903.08008), for perimeter, holes, thin-cell fraction, bottlenecks, and centroids. Constant observables are explicitly uninformative.

| Grid / area | Worst Rhat, short study | Minimum observable ESS / 512 |
| --- | --- | --- |
| 8×8 / 16 | 1.0117 | 419 |
| 8×8 / 20 | 1.0101 | 434 |
| 8×8 / 24 | 1.0084 | 482 |
| 8×8 / 28 | 1.0161 | 381 |
| 8×8 / 32 | 1.0051 | 452 |
| 16×16 / 64 | 1.0185 | 402 |
| 16×16 / 80 | 1.0094 | 500 |
| 16×16 / 96 | 1.0081 | 431 |
| 16×16 / 112 | 1.0117 | 485 |
| 16×16 / 128 | 1.0100 | 461 |

Some short-run Rhat values exceed the preferred 1.01 guide. We therefore ran a separate longer check with seed 2027, 512 warm-up sweeps, 512 draws per chain, and eight-sweep spacing on representative conditions:

| Grid / area | Worst Rhat | Minimum ESS / 2,048 |
| --- | --- | --- |
| 8×8 / 28 | 1.00344 | 1,920 |
| 16×16 / 64 | 1.00115 | 1,873 |
| 16×16 / 96 | 1.00371 | 1,918 |

Long-check arrays, observable traces, and metadata are in `local/runs/connected-longcheck-001/`. These results support the practical sampler choice on the examined observables. They do not prove that every state-space mode was explored, and longer checks were not performed at every intermediate integer count.

## Metrics implemented and reused by FM evaluation

Code: `diversity.py`, integrated into `evaluation.py`.

| Metric | Interpretation | Important limitation |
| --- | --- | --- |
| Exact-grid unique fraction | Repetition among valid outputs | Most random datasets can have all-unique arrays |
| Pairwise normalized Hamming | Positional variation | Changes of placement can look diverse |
| Pixel Vendi | Effective diversity under raw-grid similarity | Depends on kernel and sample count |
| Shape Vendi | Effective diversity under ten geometry/topology features | Features are incomplete; far-outlier sets can score high |
| Pixel/shape MMD² | Discrepancy from independent reference samples | Kernel/sample dependent; unbiased estimator can be negative |
| Pixel/shape kNN coverage | Fraction of reference neighborhoods reached | Discrete ties and feature choices matter |

Sources: [Vendi](https://arxiv.org/abs/2210.02410), [MMD](https://jmlr.org/papers/v13/gretton12a.html), [density/coverage](https://proceedings.mlr.press/v119/naeem20a.html).

Pixel similarity is a PSD Gaussian kernel on normalized Hamming distance. Shape similarity is a PSD Gaussian kernel on standardized normalized perimeter, compactness, thin/interior fractions, articulation fraction, bottleneck severity, holes/area, largest-hole area/area, bounding-box fill, and log covariance aspect ratio. Shape descriptors exclude absolute position/orientation; raw-grid metrics keep them.

Bandwidths/scaling are frozen from an independent calibration chain for the study, and from connected validation references for FM evaluation. Default FM matched sample size is 32; study comparisons use 128. If fewer valid outputs or references exist, the standardized comparison is unavailable. We do not shrink sample count to make a weak method appear diverse.

Coverage uses closed five-nearest-neighbor balls because grid distances have ties. It is an explicitly documented adaptation of reference coverage, not an invocation of continuous-data guarantees. Independent reference-versus-reference results calibrate its expected scale. The MMD expression is the conventional unbiased estimator under independent sampling; MCMC autocorrelation can affect that property, so these are descriptive scores, not calibrated hypothesis-test p-values.

## Metric-control results

At 16×16 with 96 occupied cells, all comparisons below use 128 samples, one common reference subset, and the same calibration. The independent reference's shape Vendi score is 11.53.

| Generator/control | Hamming diversity | Shape Vendi | Shape MMD² | Shape coverage |
| --- | --- | --- | --- | --- |
| Independent MCMC ensemble | 0.4378 | 11.71 | -0.0009 | 96.9% |
| Frontier growth | 0.4393 | 92.26 | 0.4251 | 0% |
| Old growth/walk recipes | 0.4652 | 117.24 | 0.4087 | 0.8% |
| Repeat one grid | 0 | 1 | 0.7281 | 2.3% |
| Reposition/rotate one shape | 0.3673 | 1 | 1.4036 | 0% |

The old control uses an equal mixture of the growth/walk recipes without the mostly disconnected field family. It is not exactly the old full dataset conditioned on connectivity, since rare connected field cases are omitted.

This table demonstrates why **higher diversity alone is not the objective**. The old procedural prior spans feature values far from the uniform-target calibration; its pairwise similarities can be tiny and its Vendi score near the sample count. That does not make it a better sample of the chosen target. Conversely, simply moving one shape has substantial pixel Hamming diversity but shape Vendi remains one.

Across main densities:

| Grid / count | MCMC shape coverage | Old growth/walk coverage | MCMC shape MMD² | Old growth/walk MMD² |
| --- | --- | --- | --- | --- |
| 8×8 / 16 | 96.1% | 50.8% | 0.0123 | 0.1694 |
| 8×8 / 20 | 96.9% | 35.2% | 0.0135 | 0.3100 |
| 8×8 / 24 | 98.4% | 30.5% | 0.0018 | 0.3265 |
| 8×8 / 28 | 98.4% | 40.6% | -0.0038 | 0.3164 |
| 8×8 / 32 | 100% | 29.7% | -0.0034 | 0.3502 |
| 16×16 / 64 | 97.7% | 6.2% | approximately 0 | 0.3750 |
| 16×16 / 80 | 96.9% | 2.3% | -0.0010 | 0.3880 |
| 16×16 / 96 | 96.9% | 0.8% | -0.0009 | 0.4087 |
| 16×16 / 112 | 92.2% | 0% | -0.0031 | 0.4058 |
| 16×16 / 128 | 96.9% | 0% | -0.0006 | 0.4087 |

These differences show that the procedural recipes and approximate-uniform target represent different distributions. They do not establish that one is universally more useful or visually better. MCMC/reference agreement is conditional on the sampler's empirical mixing, and no independent exact reference is available at 16×16.

## Interpreting the previous audit correctly

Under the new target, most grids can naturally touch boundaries. In the study, 100% of retained 96-cell 16×16 grids touch a border, just as in the old dataset. The earlier audit's border statistic alone therefore did **not** establish bad data.

Other differences are real: the new 96-cell reference averages about 68% locally thin occupied cells versus medians around 22%/32% for old growth/walk recipes. Its mean hole count is about 0.43. A different target changes which structures are typical. We now judge data against the declared sampling law and reference diagnostics, not an aesthetic requirement for interior blobs or balanced shape labels.

## Training datasets and clean-target protocol

| Dataset | Count range | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| `local/data/connected8-v3/` | Every integer 16–32 | 1,088 | 544 | 544 |
| `local/data/connected16-v3/` | Every integer 64–128 | 4,160 | 2,080 | 2,080 |

Both use seed 100, two chains per split/count, 256 warm-up sweeps, and eight sweeps between retained draws. Training uses 64 observations per count; held-out splits use 32 each. Sampling is with replacement; repeats and placements are retained rather than silently deduplicated. Each sample's chain ID, initialization, counters, schedule, hashes, and observed overlaps are recorded. The independent split seeds do not mathematically guarantee zero duplicate overlap; actual overlap is audited.

`local/runs/connected-production-001/` validates the final saved arrays at all counts and compares train/validation diversity with matched sample size 32. Its production image sheets show the actual first six stored training examples per displayed count. Final-test arrays receive only integrity/constraint checks, not descriptor tuning or hyperparameter selection.

The completed integrity audit found every saved grid connected, every requested count represented at its configured frequency, every split internally unique, and zero exact overlap between splits at both resolutions. These are observed outcomes, not a deduplication rule. All 41 automated tests passed in 6.42 seconds. The 16×16 CPU integration smoke completed its two updates and inference variants; its untrained outputs are not a model-quality result. Each final analysis run contains `requirements.freeze.txt` alongside software/environment metadata.

## Saved visualizations

These copies live outside ignored `local/` so the report and figures can be shared through Git. The two dataset sheets show the first six saved examples at each displayed count.

![Actual 8×8 training examples](figures/connected-sampling/production_8_examples.png)

![Actual 16×16 training examples](figures/connected-sampling/production_16_examples.png)

![Diversity and reference-fit comparison](figures/connected-sampling/diversity_comparison.png)

[Short-study mixing diagnostics](figures/connected-sampling/mixing_diagnostics.png) and [longer-check observable traces](figures/connected-sampling/chain_traces.png) provide the remaining diagnostic figures.

The primary clean targets are now connected. This explicitly changes the original mixed-validity proposal. A frozen FM model is still not guaranteed to generate connected/count-correct layouts under finite-step sampling; its actual failures provide inference repair inputs. Controlled disconnected corruptions remain secondary tests. The requested count is controlled by the inference algorithm, while one unconditional model learns the balanced count mixture.

## Reproduction

```bash
python -m pip install -e '.[dev,plots]'
python -m pytest test -q

# Full data/metric diagnostic matrix; no model training.
python -m block_repair.connected_study --output local/runs/my-study --plots

# Recompute metric comparisons from saved draws without repeating MCMC.
python -m block_repair.connected_study --rescore-from local/runs/connected-study-001 --output local/runs/my-rescored-study --plots

# Production datasets.
python -m block_repair.cli generate-data --config configs/data-connected8.toml --output local/data/my-connected8
python -m block_repair.cli generate-data --config configs/data-connected16.toml --output local/data/my-connected16

# For an interrupted data run, use its same config/output plus --resume-data.
python -m block_repair.cli generate-data --config configs/data-connected16.toml --output local/data/my-connected16 --resume-data

# Audit/visualize all count bins, using train/validation for metrics.
python -m block_repair.connected_study --audit-datasets local/data/my-connected8 local/data/my-connected16 --output local/runs/my-production-check --plots

# Tiny integration check of the new sampler, training, and inference.
python -m block_repair.cli smoke --size 16 --output local/test/my-connected-smoke16
```

Use new output paths except when resuming incomplete generation. `--max-groups N` can checkpoint and return after N additional split/count groups. Resumed and uninterrupted output arrays are tested for equality. Production generation was interrupted once in this environment; per-count checkpoints were added and the work resumed without discarding completed groups.

Longer-check API (seed 2027) for reproducing the exact three checked conditions:

```python
from block_repair.connected_study import condition, plot_traces
from block_repair.utils import new_run, write_json

out = new_run('local/runs/my-long-check')
rows = [condition(size, area, out, 2027, 512, 512, 8, 128)
        for size, area in ((8, 28), (16, 64), (16, 96))]
write_json(out / 'results.json', {'conditions': rows})
plot_traces(out, rows)
```

## What remains uncertain

- Finite MCMC uniformity/independence at realistic sizes is not certified; observable agreement can miss hidden modes.
- The large-grid reference uses the same sampler family. Exact validation is restricted to tiny cases.
- Geometry kernels omit structural information, while raw-pixel distances have their own limitations. Results depend on frozen feature/kernel choices.
- Production references have only 32 observations per count. Increase them for stable final reporting; matched metrics are unavailable if there are too few valid FM outputs.
- No full FM training, learned-model quality result, or proof that count-preserving repair outperforms the baselines is supplied by this study.

The code and data now support that comparison with a declared target distribution, shared metrics, and independent held-out chain seeds. The next research stage is training feasibility and matched-budget inference evaluation, not a claim of a completed experimental result.
