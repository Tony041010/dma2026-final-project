# Repository guide

## Project authority and scope

- Read `spec.md`, especially Sections 1–3, before changing research behavior. It is the source of truth for the task, method, baselines, and evaluation.
- Read `docs/implementation.md` for the empirical workflow and initial engineering choices. Explicitly labeled starting settings are tunable choices, not research claims.
- Appendices in `spec.md` contain alternatives and fallback ideas. Do not implement them as additional requirements unless the team selects one.
- Preserve the original `Constrained Discrete Flow Matching Project Spec.md` as historical context. Do not silently rewrite the selected method or replace it with an appendix direction.
- If implementation reveals a conflict, document it and resolve the relevant spec and implementation guide together. Do not silently change an experiment's meaning.

## Repository layout

This is a general guide, not a fixed directory contract. Adapt names and split or combine modules as the implementation grows. Prefer the simplest readable structure; update this guide and the README when a change helps the team.

```text
src/block_repair/       Importable Python package; reusable implementation
test/                  Automated tests, organized by component
configs/               Versioned data, training, and evaluation configurations
docs/                  Implementation guide, shared decisions, curated experiment reports
scripts/               Thin Linux launch or job scripts, when needed
local/data/            Generated datasets and split manifests
local/runs/            Checkpoints, resolved configs, logs, samples, and metrics
local/tmp/             Scratch files
local/test/            Disposable test output
local/notes/           Personal and exploratory experiment notes
README.md              Entry point, setup, working commands, and current status
spec.md                Research specification
```

Everything under `local/` is ignored by Git. Put a result the group should retain in `docs/experiments/`, including its config, seed, revision, commands, and artifact location. Do not commit checkpoints, generated datasets, caches, credentials, virtual environments, or machine-specific paths.

## Module boundaries

- Data: synthetic layout generation, datasets, split handling, and corruption.
- Models: masked Transformer and model configuration.
- Training: loss, optimization, checkpointing, and validation.
- Sampling: base sampler, count adjustment, block selection, shared candidate scoring, repair variants, and budget accounting.
- Evaluation: exact constraint checkers, metrics, paired comparisons, and summaries.
- `cli.py`: command-line entry points that call the modules above.

These responsibilities may start as individual Python files rather than subpackages. Create modules as they become necessary. Keep algorithms out of shell scripts and notebooks. Share candidate scoring and correction code across variants so baseline differences remain explicit. Avoid circular imports; low-level grid and checker utilities must not depend on training or the CLI.

## Research invariants

- Train one masked model on varied binary layouts per experimental setting, then freeze the same checkpoint for every inference comparison within that setting. A resolution ablation needs a matching model shape; do not train a different model per repair method.
- Use four-neighbor connectivity without wraparound. An empty grid is not connected.
- Distinguish generation time from repair-round indices. The repair loop is a separate algorithm after complete draft generation.
- Apply the same initial count adjustment and reuse initial drafts across repair variants. Preserve recorded draft probabilities for later baseline count corrections.
- Proposed repairs preserve occupied count on every update and sample categorically from the enumerated distribution. Do not silently replace sampling with argmax.
- Include the unrestricted weighted repair baseline. It is coupled by the connectivity penalty and must not be labeled independent reconstruction.
- Report failures, duplicates, actual model calls, checker calls, and wall time. Do not report validity only among successful attempts.
- Fit choices on training/validation data. Keep test data out of tuning and document split overlap checks.
- Primary data targets uniform connected placed grids conditional on occupied count. Finite MCMC samples are approximate: keep provenance and mixing diagnostics. Repeats are legitimate probability mass; do not silently discard them or enforce morphology quotas. Legacy procedural datasets remain controls.
- Evaluate matched-size pixel/shape diversity against same-count held-out references with validation-frozen kernels. High diversity alone is not evidence of sampling the desired distribution.
- Claim exactness only for the enumerated local distribution and count invariant. Do not claim exact global conditional sampling, guaranteed connectivity, or first-ever block repair.

## Implementation conventions

- Use Python with a `src/` package layout and a single project virtual environment. Start with PyTorch and NumPy; add dependencies only when they have a clear purpose.
- Put package metadata and dependencies in `pyproject.toml` when code is introduced. Record a reproducible dependency resolution for reported experiments.
- Support explicit device selection and a CPU smoke run. Keep CUDA and server scheduler choices configurable.
- Use paths relative to the repository or explicit CLI arguments. Never embed a teammate's home directory or a server-specific filesystem path.
- Pass random generators or seeds explicitly. Record Python, NumPy, and PyTorch seeds, software versions, device, resolved configuration, and Git revision with each run; record a dirty working tree when detectable.
- Write artifacts to a distinct run directory. Do not overwrite another experiment by default.
- Use clear function names, small modules, type hints at public boundaries, and docstrings explaining shapes and non-obvious behavior. Prefer straightforward code over a general framework.

## Validation and documentation

- Test meaningful algorithm properties: component counting, count adjustment, tiny-block probabilities, count preservation, stopping/failure behavior, and budget accounting.
- Use `test/` for test source and `local/test/` or pytest temporary directories for output. Tiny deterministic fixtures may be tracked; large generated fixtures belong under `local/`.
- Run focused tests for changed behavior, followed by a small integrated smoke run when appropriate. Documentation-only edits need link and consistency checks, not model training.
- Maintain the root README whenever setup, dependencies, CLI commands, or artifact formats change. Add component READMEs only where they clarify usage.
- Document Linux commands from the repository root, expected inputs/outputs, and CPU/GPU requirements. Mark unimplemented commands as planned; never present them as verified working commands.
- Before a long training job, check reconstruction quality and whether selected blocks can express useful repairs on a small sample.

## Group workflow

- Keep changes focused and reviewable. Preserve teammates' unrelated edits and existing experiment artifacts.
- Explain behavior changes, relevant spec sections, validation, and limitations in commit/PR descriptions.
- Record shared methodological decisions in `docs/`; keep exploratory logs in `local/notes/`.
- Cite reused code and algorithms. Do not add a full BloGDiT reproduction, new application, or fallback method implicitly as part of routine implementation.
