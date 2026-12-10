# Connected fixed-count grid generation

A course project comparing inference-time repair algorithms for a frozen masked discrete flow-matching model. Each output must contain exactly a requested number of black cells, all in one four-neighbor connected component.

The primary dataset now targets **uniform connected placed grids conditional on occupied count**. It uses an empirically checked finite-box MCMC sampler. Finite outputs are approximate, not certified uniform. The previous procedural generators remain data-distribution controls.

## Linux setup

Use Python 3.11 or newer, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU machines: install a CPU PyTorch build first.
python -m pip install 'torch>=2.2,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,plots]'
```

On GPU servers, install a PyTorch build suitable for the server instead of the CPU command. Runtime dependencies are in [requirements.txt](requirements.txt); editable installation installs them. The optional `dev` extra adds pytest and `plots` adds matplotlib. No API keys or external data services are required.

## Tests and smoke checks

```bash
python -m pytest test -q
python -m block_repair.cli smoke --size 8 --output local/test/my-smoke8
python -m block_repair.cli smoke --size 16 --output local/test/my-smoke16
```

Each smoke command generates 48 connected layouts over three counts, performs **two optimizer updates**, reloads a tiny checkpoint, generates four drafts, and evaluates five repair variants. Its deliberately short data-sampling schedule checks code execution, not mixing or model quality. No full FM training has been run in the recorded data study.

Output destinations must be new directories unless explicitly resuming an incomplete connected-data run.

## Data generation

The configs generate every integer count in the 25–50% occupancy range, with 64 training, 32 validation, and 32 test samples per count:

| Grid | Training counts | Train / validation / test | Config |
| --- | --- | --- | --- |
| 8×8 | 16 through 32 (17 counts) | 1,088 / 544 / 544 | `configs/data-connected8.toml` |
| 16×16 | 64 through 128 (65 counts) | 4,160 / 2,080 / 2,080 | `configs/data-connected16.toml` |

`configs/data.toml` selects the 16×16 setting. Generate fresh datasets with:

```bash
python -m block_repair.cli generate-data --config configs/data-connected8.toml --output local/data/my-connected8
python -m block_repair.cli generate-data --config configs/data-connected16.toml --output local/data/my-connected16
```

For a small data-only check, override the counts and draws:

```bash
python -m block_repair.cli generate-data --config configs/data.toml --occupied-counts 64 96 128 --per-count 8 --output local/data/my-data-check
```

`--per-count` sets training draws; each held-out split receives half, with a minimum of two. Connected data uses these controls instead of the old `--samples` argument.

Generation saves atomic split/count checkpoints. To limit one invocation or resume after interruption:

```bash
python -m block_repair.cli generate-data --config configs/data.toml --output local/data/my-staged-data --max-groups 8
python -m block_repair.cli generate-data --config configs/data.toml --output local/data/my-staged-data --resume-data
```

A complete dataset has `grids.npz` and `manifest.json`; `generation.json` says `complete`. The `parts/` directory retains checkpoint chunks. The configuration must match when resuming. Separate chain seeds are used per split/count. Repeats, rotations, and translations are retained to avoid changing the target distribution; observed exact overlap is recorded. See the [sampling study](docs/experiments/connected-sampling.md) for diagnostics and actual artifact locations.

## Training and inference

These commands are available for later experiments; full training is not part of the current validation:

```bash
python -m block_repair.cli train --config configs/train.toml --data local/data/my-connected16 --output local/runs/train16 --device cuda
python -m block_repair.cli sample-drafts --checkpoint local/runs/train16/best.pt --config configs/eval.toml --output local/runs/drafts16 --device cuda
python -m block_repair.cli evaluate --checkpoint local/runs/train16/best.pt --drafts local/runs/drafts16 --data local/data/my-connected16 --config configs/eval.toml --target 96 --rounds 8 --output local/runs/eval16-m96 --device cuda
```

Use `--device cpu` for CPU execution. For 8×8, use `configs/train8.toml` and `configs/eval8.toml` with the matching dataset/model. `train --steps N` overrides the training budget. `train --resume previous/last.pt` resumes into a new run directory; keep its matching `best.pt` alongside it.

One model is trained per resolution and frozen across repair methods and requested counts. The model learns masked reconstruction for a linear mask-source DFM path; it does not receive the requested count. Base generation produces a complete draft, shared count adjustment enforces the requested area, then repair addresses connectivity.

Initial evaluation counts are 16/20/24/28/32 at 8×8 and 64/80/96/112/128 at 16×16. Evaluate each separately. Use validation for tuning; freeze settings before `evaluate --split test`. GPU execution is supported but has not been checked here.

## Repair variants and metrics

| Variant | Behavior |
| --- | --- |
| `raw` | Complete base draft |
| `count_only` | Shared occupied-count adjustment |
| `independent` | Independent reconstruction, then count correction |
| `weighted_free` | Joint weighted reconstruction, then count correction |
| `count_preserving` | Our weighted reconstruction restricted to the current block count |
| `uniform_weights` | Our constraint-preserving support with uniform model probabilities |
| `random_blocks` | Our operator with random cell selection |

Rejection sampling is still a planned comparison, not an implemented evaluation method. All failures remain in validity denominators. Report model/checker costs and wall time; equal model calls do not imply equal total cost.

Evaluation now includes:

- Validity, exact-grid uniqueness, unique valid throughput, and pairwise Hamming diversity.
- Same-count reference Hamming diversity.
- Matched-size pixel- and shape-kernel Vendi scores, MMD-squared estimates, and reference kNN coverage.
- Validation-fitted kernel bandwidths and shape scaling, saved in `diversity_calibration.json` and reused for test evaluation.

The default matched comparison needs 32 valid outputs and 32 reference samples; otherwise it explicitly reports unavailable. References are subsampled identically across methods. High Vendi alone is not evidence of matching the desired distribution. The unbiased MMD estimator can be slightly negative. Shape descriptors complement raw-pixel comparisons and do not fully characterize every possible shape.

Artifacts include dataset manifests/provenance, training checkpoints/history, a reusable checkpoint-linked draft pool, per-attempt repair traces, `metrics.json`, samples, calibration, and environment metadata. Counts are compared separately so different areas cannot inflate diversity.

## Reproduce data and metric analysis without training

```bash
python -m block_repair.connected_study --output local/runs/my-connected-study --plots
python -m block_repair.data_audit --data local/data/my-connected16 --output local/runs/my-audit --plots
```

The study tests exact tiny-grid stationary probabilities, multiple chain initializations, five main densities at both resolutions, a dense easy control, and repeated/repositioned/old-generator metric controls. Optional `OPENBLAS_NUM_THREADS=1` can reduce overhead on small matrices. A frozen environment can be recorded with `python -m pip freeze > local/runs/my-connected-study/requirements.freeze.txt`.

## Organization and documents

This is a flexible layout: reusable code in `src/block_repair/`, tests in `test/`, configurations in `configs/`, shared reports in `docs/`, and ignored artifacts/notes in `local/`. Split modules into subpackages only when useful.

- [Research spec](spec.md): method and comparison requirements.
- [Implementation guide](docs/implementation.md): empirical steps and module interfaces.
- [Sampling and diversity results](docs/experiments/connected-sampling.md): current primary protocol and results.
- [Repository guide](AGENTS.md): collaboration and reproducibility.
- [Earlier procedural-data audit](docs/experiments/data-quality-audit.md): historical diagnostic, interpreted relative to its old target.

Legacy data configurations are retained as `data-legacy8.toml`, `data-diverse8.toml`, and `data-diverse16.toml`. They define different distributions; their shapes are not intrinsically invalid or bad simply because they differ from the new uniform target.
