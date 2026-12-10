# Data design: bounded occupancy and multiple shape families

Historical v2 report. The current target distribution, sampler, and metrics are documented in [connected-grid sampling and diversity](connected-sampling.md). In particular, border contact alone does not establish poor coverage; see that report’s correction of this audit.

Date: 2026-12-10. Recommendation: use **16×16** grids with **64, 96, or 128 occupied cells** as the main task, retain 8×8 as a resolution control, and keep constraint-only repair in every main comparison. These checks motivate an experimental setting; they do not establish that a trained FM model needs steering or that our method wins.

Follow-up: the [connected-shape quality audit](data-quality-audit.md) found substantial placement and thin-path coverage gaps. The grid size/count recommendation remains useful, but the current three-family generator should be treated as a v2 baseline rather than the final broad-diversity distribution.

## What the original generator did

Each example selected rectangle unions or multi-seed frontier growth with probability one half. Rectangle dimensions were sampled from the space remaining below/right of a random corner. Blob area was sampled uniformly from 1 to `H*W - 1`; starting from one to four seeds, the generator repeatedly occupied a uniformly chosen frontier cell. Seeds could merge as growth continued.

This gives many simple patches and dense blobs, includes almost-full cases where connectivity is easy, and introduces positional asymmetry through the rectangle placement rule. Exact-array uniqueness was already enforced, so the visual concern was about structural variety, not simply repeated identical arrays.

## Implemented replacement

The main version selects family/count pairs equally, up to rounding:

| Family | Procedure | Connectivity |
| --- | --- | --- |
| Growth | Start at a random seed; choose frontier additions using a correlated random field and a variable compactness preference | Connected by construction |
| Walk | Persistent self-avoiding growth; when trapped, restart at a frontier cell attached to the existing shape | Connected by construction |
| Field | Smooth Gaussian noise with varied anisotropy and reflected boundaries; select the top `m` cells | Measured, not enforced |

Each sample contains exactly its selected occupied count. Orientations are randomized. There is no connectivity-based acceptance filter. The resulting dataset includes both feasible and infeasible layouts, rather than training only on solutions.

Use three counts instead of every integer between 64 and 128 initially: this gives useful validation/test reference coverage at every evaluation count without requiring a separate reference bank. Intermediate counts such as 80 and 112 are a later generalization experiment, not a tested capability of the current data design.

All exact, rotated, and reflected duplicates are removed globally before splitting. Splits are stratified by morphology family and count while retaining the requested overall 80/10/10 sizes. Translation-equivalent shapes are not removed. The manifest records family labels, hashes, counts, retries, and identity policy.

The generated main dataset is `local/data/layouts16-v2/`, with 10,000 examples split into 8,000/1,000/1,000. It required 10,001 proposals. Training counts are 2,667/2,666/2,667 for occupied counts 64/96/128. The validation split has 223/223/225 connected reference examples at those counts. Final test layouts were not used by the design diagnostics or to choose hyperparameters.

## Exploratory study and reproducibility

The final study is `local/runs/datagen-study-003/`. Earlier `001` and `002` directories are intermediate exploratory runs; use `003` for the results below. It generated four variants (legacy/diverse × 8/16), 900 layouts per variant, with seeds 27, 28, and 29: 10,800 prototype layouts total. Only train/validation subsets were analyzed. Main dataset seed 0 is separate from those exploratory seeds.

```bash
python -m pip install -e '.[dev,plots]'
python -m block_repair.diagnostics --output local/runs/datagen-study-new --samples 900 --draws 300 --repair-cases 24 --plots
python -m block_repair.cli generate-data --config configs/data.toml --output local/data/layouts16-new
python -m block_repair.cli smoke --size 16 --output local/test/smoke16-new
python -m pytest test -q
```

Checked on CPU with Python 3.12.3, NumPy 1.26.4, PyTorch 2.15.0+cpu, and pytest 9.2.0. `requirements.freeze.txt` in the study directory records the environment. Git revision was unavailable; run metadata records that limitation.

Study artifacts include per-seed datasets, `results.json`, count distributions and occupation maps, family/count example sheets, simple sampler controls, and saved controlled-corruption arrays. These are local artifacts and ignored by Git. Reusing an output destination is refused.

## Is high occupancy too easy?

For each resolution/density, draw 900 uniform layouts with the exact occupied count (300 draws per seed). Connectivity rates were:

| Occupied fraction | 8×8 | 16×16 |
| --- | --- | --- |
| 25% | 0/900 | 0/900 |
| 37.5% | 0/900 | 0/900 |
| 50% | 2/900 | 0/900 |
| 75% | 370/900 (41.1%) | 114/900 (12.7%) |
| 93.75% | 883/900 (98.1%) | 870/900 (96.7%) |

Thus 60-of-64 and 240-of-256 are easy connectivity controls. Keep them as diagnostics, not primary success cases. Zero observed successes at lower density is not a proof of zero probability and is not an FM result: these controls do not learn spatial correlations.

The study also tests independent empirical cell marginals estimated from training data, followed by the shared count adjustment. Those controls likewise have very low connectivity in the main density range. They help check whether global layout structure is needed beyond per-cell frequencies, but cannot predict the performance of a trained Transformer.

## Did diversity improve?

Across three prototype seeds, the mean train-set rotation-asymmetry gap dropped from 0.0739 to 0.0206 at 8×8, and from 0.0450 to 0.0191 at 16×16. This metric is the mean absolute difference between the occupation-probability map and its 180-degree rotation; lower indicates less arbitrary positional asymmetry.

The new sets have 100% unique rotation/reflection identities by construction. Their examples cover branching bodies, winding paths, and disconnected islands at the same occupied counts. Mean pairwise Hamming distance changes only modestly: approximately 0.460→0.468 at 8×8 and 0.442→0.467 at 16×16. These old/new comparisons combine count-distribution and morphology changes, so they do not isolate the effect of either. Large Hamming distance alone would also reward unstructured noise; it is not proof of better shapes or better generative-model diversity.

## Can the existing repair operator handle 16×16?

Use the first 24 naturally disconnected validation examples from the first prototype seed at each resolution. Run the existing count-preserving operator with **uniform model probabilities**, block maximum eight, and no model calls. Success counts at different round budgets were:

| Grid / penalty strength | 4 rounds | 8 rounds | 16 rounds | 32 rounds |
| --- | --- | --- | --- | --- |
| 8×8 / beta 1 | 13/24 | 21/24 | 23/24 | 24/24 |
| 8×8 / beta 4 | 19/24 | 24/24 | 24/24 | 24/24 |
| 16×16 / beta 1 | 2/24 | 8/24 | 20/24 | 24/24 |
| 16×16 / beta 4 | 8/24 | 16/24 | 23/24 | 24/24 |

Larger grids leave more room for an efficiency comparison at small budgets, but **constraint-only repair saturates at a sufficiently large budget on this small sample**. Merely increasing resolution cannot establish that model guidance adds value. The research comparison must include shape fidelity, output diversity, and compute, not validity alone.

For one selected repair block, an improving assignment existed in 21/24 of the 16×16 cases with a maximum of eight selected cells, versus 23/24 with twelve. Tie-breaking is shared so the larger block contains the smaller one. This is a local capacity diagnostic, not an oracle generation baseline. A balanced eight-cell block has at most 70 count-preserving candidates; twelve has at most 924, so any gain must be weighed against checker cost.

## Controlled repair tests

The study additionally takes connected validation layouts, removes one or four non-articulation cells, and relocates them to isolated empty positions. It preserves area and constructs two or five components respectively. A source is recorded as unavailable when the requested corruption cannot be constructed; construction attempts are included in `results.json`.

At both resolutions, 24 examples of each corruption type were constructed. They are saved with their original layouts and model-free repair outputs in `controlled_corruptions_8.npz` and `controlled_corruptions_16.npz`. These provide reproducible repair/debugging inputs. They are secondary tests, not substitutes for evaluating complete unconditional FM drafts; most were easy for constraint-only repair.

## Recommended experiment matrix

1. **Main setting:** 16×16, counts 64/96/128, with 96 as the starting config. Train once and freeze the same checkpoint across repair methods. Evaluate each count separately, including within-count diversity so area changes cannot inflate diversity scores.
2. **Methods:** raw, count-only, independent reconstruction, unrestricted weighted reconstruction, our count-preserving reconstruction, and uniform-weight repair. Keep the last one in default evaluation. Add random blocks when testing localization.
3. **Repair budget:** 4/8/16/32 rounds. Start at eight; report throughput and the full success curve. Do not report only a saturated budget.
4. **Resolution:** 8×8 with counts 16/24/32 and a separate matching model. Share that model across its repair variants. Avoid mixing checkpoints or claiming a resolution effect when training quality differs.
5. **Sampling discretization:** check 32/64/128 base-generation steps on 16×16 after training. At equal 32 steps, larger grids reveal more cells simultaneously; this can confound resolution with finite-step approximation error.
6. **Block size:** eight primarily; twelve as an explicit checker-cost ablation. Do not increase it automatically just because the grid grows.
7. **Data-family sensitivity:** report diagnostics by known generator family; optionally train growth-only/walk-only/field-only controls using the existing `families` config. Such retraining is optional and has not been performed.

Hold final test evaluation until settings are frozen. A future trained FM may already achieve high validity; measure that honestly rather than assuming steering is necessary. The ideal learned data mixture already contains many connected layouts. The meaningful question is whether the proposed inference operator yields more distinct valid layouts while preserving learned shape statistics at a given cost.

## Validation completed

All 21 automated tests passed, including the added exact-count, family balance, symmetry uniqueness, stratification, deterministic-generation, controlled-corruption, and nested-block checks. The 16×16 CPU smoke run completed two optimizer updates, checkpoint reload, generation, and all five smoke repair comparisons. No full FM training, GPU experiment, or learned-model performance comparison was run.
