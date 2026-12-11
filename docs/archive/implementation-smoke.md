# First-check implementation verification — 2026-12-11

This is a software verification record. The user authorized implementation, tests, usage documentation, and
tiny software checks; the configured pilot waits for their review.

## Scope verified

Editable package installation; validated configuration and CLI entry points;
Gaussian R0/R1 and Euclidean moments/support; unconditional oracle identities;
Euler flow-map refinement; reuse of M0 outputs by M1; distinct M3 semantics;
FLOWER affine local limit, null-space uncertainty, fresh reproducible RNG streams,
batching and float32; nonfinite/failed-solve retention; metrics and paired source
resampling; fresh run directories, strict JSON, costs, and plotting/artifact contracts.

The local positive-noise helper is tested against Gaussian conditioning and its
zero-noise affine limit. The oracle is
unconditional, and the samplers cannot read privileged conditional parameters.

## Commands and checks

From the project root:

```bash
python3 -m venv --system-site-packages local/venv
local/venv/bin/python -m pip install --no-build-isolation -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 local/venv/bin/python -m unittest discover -s test -v
local/venv/bin/continuous-constraints --help
local/venv/bin/continuous-constraints check-config --config configs/pilot_gaussian2d.toml
local/venv/bin/continuous-constraints smoke --output local/test
local/venv/bin/python -m continuous_constraints check-config --threads 1 --batch 64 --seed 123 --dtype float64 --device cpu
local/venv/bin/python -m pip check
```

All 27 tests passed. The final test log is `local/test/verification-tests.log`. Editable installation succeeded and pip reported no broken
requirements. CLI tests also exercise `run` with four sources, eight references,
and 2/3/4-step settings in a temporary directory. This verifies the execution and
refinement paths without running the selected 512-source research configuration.

The retained smoke is:

```text
local/test/20261211T090829293670Z-smoke-0e643ad8/
```

It uses 12 initial sources, 24 independent references, rho={0,0.9}, b=2,
four steps, batch=5, float64, CPU, one thread, and eight bootstrap repeats.
The master seed is 20261211. Exact role seeds, per-case seed construction, all
input hashes, source hashes, runtime build/thread information, costs, failures,
outputs, and plots are in the artifact directory. No checkpoint exists or is used.

Verified environment: Python 3.12.3, NumPy 1.26.4, Matplotlib 3.6.3, setuptools
68.1.2 on Linux/WSL. Package dependency download was unavailable; the project
venv reused installed NumPy/Matplotlib. No parent package or checkpoint was imported.
Source hashes identify the implementation when no independent Git revision exists.

## Interpretation and limits

The density plot was visually checked for rendering and labels. Tiny smoke
statistics are deliberately not interpreted or retained as algorithm rankings.
These are finite numerical and software checks.
Sampler timings in the tiny artifacts are not comparative performance evidence.
No training, 4D/M5, mixture, sphere, novel method, or configured research pilot ran.

Next action: user reviews the code and README, then authorizes research execution.
