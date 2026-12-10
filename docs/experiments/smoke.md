# Initial CPU correctness checks

Date: 2026-12-10. This is an execution and invariant check, not a comparison of trained-model quality. No full training run was performed.

## Environment

- Linux, Python 3.12.3.
- NumPy 1.26.4, PyTorch 2.15.0+cpu, pytest 9.2.0.
- Temporary validation environment: `/tmp/hw2-rma-venv`; the README explains how to create a project-local environment on another machine.
- Git revision was unavailable in this workspace. Run artifacts record `null` for unavailable Git metadata.

## Commands executed

From the repository root, using the temporary environment's Python:

```bash
python -m pytest test -q
python -m block_repair.cli generate-data --config configs/data.toml --samples 100 --output local/data/check-001
python -m block_repair.cli smoke --output local/test/smoke-001
python -m pip freeze > local/test/smoke-001/requirements.freeze.txt
```

Use new destination names when repeating the data or smoke commands.

## Results

- All 16 automated tests passed. Coverage includes four-neighbor connectivity, split uniqueness, dataset/draft checksum rejection, masked-loss reduction, real optimizer updates, checkpoint loading, resumed versus uninterrupted training, deterministic base sampling, the spec's two-cell replacement probabilities, conditioning against the unrestricted distribution, repair count invariants, stopping/failure behavior, metric edge cases, and the individual CLI commands.
- The data command generated 100 unique layouts in 100 attempts, with no split overlap. Split sizes were 80/10/10; connected fractions were 0.725/0.6/0.4 for train/validation/test.
- The standalone smoke command completed two optimizer updates with a one-layer, width-16 Transformer; generated four drafts; and evaluated raw, count-only, independent, unrestricted weighted, and count-preserving methods with at most two repair rounds each.
- All count-adjusted methods retained the requested occupied count. No jointly valid outputs were found in that tiny standalone smoke run. This is expected to be inconclusive for an essentially untrained model and a two-round budget; it is not evidence for or against the repair hypothesis.
- Documentation links, code fences, source whitespace, and TOML configuration parsing were checked.

Artifacts are local and ignored by Git. GPU execution, extended training, convergence, generation quality, scientific performance comparisons, and rejection sampling remain outside this validation. The evaluation saves feature arrays for later distribution plots; no plotting command is implemented yet.
