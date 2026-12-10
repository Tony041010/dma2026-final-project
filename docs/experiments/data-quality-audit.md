# Current generator quality audit

Historical v2 report. The current target distribution, sampler, and metrics are documented in [connected-grid sampling and diversity](connected-sampling.md). In particular, border contact alone does not establish poor coverage; see that report’s correction of this audit.

Date: 2026-12-10. Dataset: `local/data/layouts16-v2/`. Final audit output: `local/runs/data-audit-002/`; `001` was the preliminary audit before hole sizes and coverage probes were added.

## Verdict

**The current generator is useful for implementation checks and a narrowly defined toy benchmark, but it is not ready to support a broad-diversity connected-component claim.** Its connected shapes show genuine variation, holes, and vulnerable connections. They are not just duplicated templates. However, placement and thin-path coverage are severely biased, and the apparent three-family balance collapses to almost two families once connectivity is required.

This is an assessment against the intended goal of diverse connected components. There is no universal distribution of all good binary shapes, and the descriptive thresholds below are not externally validated quality standards. They make the support gaps concrete rather than defining an automatic acceptance test.

The generator, dataset, training configuration, and checkpoint have not been changed by this audit. No FM model was trained.

## Scope and method

Analyze all 8,000 training layouts and all 1,000 validation layouts; final test descriptors are not analyzed. Separate connected layouts from the rest and report features within each occupied count, so varying area cannot masquerade as shape diversity.

Descriptors include perimeter/compactness, bounding box, covariance aspect ratio, occupied-neighbor degrees, border contact, holes and their areas, and articulation cells. Foreground uses four-neighbor connectivity. Empty-space holes use eight-neighbor connectivity, so a diagonal escape opens a hole. This complementary convention is important for reproducibility.

Articulation cells are computed by a DFS/Tarjan traversal. Bottleneck severity is the maximum fraction of occupied area separated from the largest remaining component by deleting a single occupied cell. It detects vulnerable bridges, not a full geometric neck-width distribution. The implementation was checked against brute-force deletion on random small connected grids.

## 1. Three input families do not produce three balanced valid families

| Training source | Total | Connected | Connected fraction |
| --- | --- | --- | --- |
| Growth | 2,666 | 2,666 | 100% |
| Walk | 2,667 | 2,667 | 100% |
| Field | 2,667 | 54 | 2.0% |
| All | 8,000 | 5,387 | 67.3% |

Only **1.0% of connected training examples come from the field family**. The valid target distribution is therefore approximately half growth and half walk, even though the raw source labels look balanced. Of 671 connected validation examples, only five come from field generation. The field family currently adds disconnected islands much more than it adds valid connected-shape diversity.

Growth and walk are not identical distributions: their median compactness is 0.199 versus 0.112, and median thin-cell fraction is 0.219 versus 0.320. Thus there is some structural variety; family names alone simply overstate how many distinct valid modes are represented.

## 2. Border contact is nearly universal

Of connected training layouts, **99.4% touch a grid boundary**. By count:

| Occupied cells | Connected examples | Touch any border | Entirely interior |
| --- | --- | --- | --- |
| 64 | 1,784 | 98.3% | 31 |
| 96 | 1,786 | 100% | 0 |
| 128 | 1,817 | 99.94% | 1 |

Interior components are feasible at these counts. For example, an 8×12 rectangle containing 96 cells fits comfortably inside a 16×16 grid. Yet the current 96-cell connected training subset has no entirely interior example. This is not an exact-duplicate problem; it is a support/placement problem. An FM model trained on this data would have no direct clean 96-cell interior examples to learn from.

The cause is consistent with the implementation: growth can expand throughout the full canvas, and persistent walks eventually hit boundaries. Random rotations/reflections remove a preferred direction but do not remove boundary contact. A small rotation-asymmetry gap in the earlier study did not establish unbiased placement.

## 3. Thin connected paths are underrepresented

Define a thin occupied cell as one with at most two occupied four-neighbors. This is a local descriptor, not a skeleton or a semantic classification. For a descriptive mostly-thin bucket, require at least 75% of occupied cells to satisfy that condition.

| Occupied cells | Mostly-thin connected layouts | Fraction |
| --- | --- | --- |
| 64 | 95/1,784 | 5.3% |
| 96 | 4/1,786 | 0.22% |
| 128 | 0/1,817 | 0% |

The walk algorithm often becomes a thick, space-filling structure after restarts and neighboring-path contacts. Calling the family winding paths does not guarantee narrow-corridor coverage.

An explicit 96-cell one-cell-wide serpentine component was constructed as a probe. It is connected, entirely interior, and every occupied cell has degree at most two. No 96-cell connected training layout has as high a thin-cell fraction or as low a compactness. This identifies a plausible missing morphology without claiming that every possible path must appear in a finite dataset.

Elongated shapes are also uncommon by a covariance-aspect threshold of three: 2.4%, 0.17%, and 0% of connected training examples at counts 64/96/128. That threshold is descriptive and increasingly constrained by available area at high occupancy; it should not be imposed as a density-independent quota.

## 4. Holes and narrow connections are genuinely present

Some concerns were not confirmed. At count 96:

- **69.3%** of connected layouts contain a hole.
- **13.8%** contain a hole of at least 16 empty cells.
- The largest hole has median area two cells and 90th percentile 23 cells. Many holes are small, but large holes are not absent.
- **30.0%** have a single occupied cell whose deletion separates at least 20% of the remaining occupied area from its largest component.

Across all counts, 66.2% contain holes and 29.7% meet the severe-bottleneck descriptor. The data does provide nontrivial topology and fragile connections. A revision should preserve those strengths rather than replace everything with solid compact blobs.

## 5. This is not mostly duplicated shapes

All **5,387 connected training shapes remain distinct** after cropping translation and comparing rotations/reflections. None of the 671 connected validation shapes is an exact match to a training shape under those operations.

For each connected validation layout, also find the nearest connected training layout with the same occupied count, minimizing Hamming distance over rotations/reflections. This distance does not optimize translations. Express it as changed cells divided by twice the occupied count: the fraction of occupied cells that would need relocation.

- Median nearest distance: **20.3% of occupied cells relocated**.
- 10th–90th percentiles: **10.2%–31.2%**.
- No validation example is within one or two relocated occupied cells of a training example.
- Seven of 671 (1.0%) are within four relocated occupied cells.

This supports genuine array/shape variation and argues against simple memorization by duplicate leakage. It does not establish complete morphology coverage or rule out translated near-duplicates beyond the exact identity check.

## Coverage probes and figures

`coverage_probes.png` shows four hand-constructed connected 96-cell layouts: an interior compact body, a ring with a 48-cell hole, an interior thin serpentine, and two lobes joined by a narrow bridge. They are illustrative support probes, not generator samples, training examples, or a replacement evaluation distribution. Their descriptors and same-count empirical percentiles are in `summary.json`; arrays are in `coverage_probes.npz`.

The interior compact body, ring, and serpentine all have zero border contacts, a property absent from the current 96-cell connected training subset. Large holes and severe bridge bottlenecks themselves are present elsewhere, so the ring/bridge probes should not be presented as wholly unseen topologies.

Other figures are `coverage_dashboard.png` and `coverage_examples.png`. The latter deliberately shows descriptor extremes, not random examples. Per-example measurements are saved in `descriptors.csv`; nearest matches and transforms are in `nearest_shapes.json`.

## Recommended revision before full training

1. Define the primary desired distribution over **connected shapes at each count**, with explicit coverage of compact/irregular bodies, thin paths, branches, joined lobes, and rings. Use constructive family recipes and audit their actual outputs rather than trusting labels.
2. Control placement as well as orientation: include interior and boundary-touching shapes when geometry permits. Do not impose a quota impossible for a particular area/width combination.
3. Add deliberate path-width and hole-size controls. The current walk and field recipes do not provide reliable coverage of those attributes.
4. Keep valid count-conditioned coverage and nearest-shape checks in dataset diagnostics. Check actual family proportions after any connectivity filtering; filtering can dramatically change the intended mixture.
5. Separate clean desired connected targets from controlled disconnected repair inputs. Connected-only primary training plus mixed-training as an ablation is a reasonable next protocol, but it changes the current spec's mixed-training choice and has not been implemented by this audit.

The existing generator can remain a v2 baseline. Producing more samples from it would improve estimation of its current distribution but would not directly fix the identified support biases. The next implementation should target those biases before a full training run.

## Reproduction and verification

```bash
python -m pip install -e '.[dev,plots]'
python -m block_repair.data_audit --data local/data/layouts16-v2 --output local/runs/data-audit-new --plots
python -m pytest test -q
```

The audit verifies the dataset manifest checksum, analyzes train/validation only, saves source identity and environment metadata, and refuses an existing output directory. A dependency snapshot is saved at `local/runs/data-audit-002/requirements.freeze.txt` in this workspace. Five initial audit-specific tests passed, including brute-force checks of graph cut metrics, holes, D4/translation identities, nearest-distance matching, and probe validity; the final suite also covers singleton geometry.
