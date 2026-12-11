# Execution record and reproduction

Commands run from the project root; all referenced run directories were fresh.
CPU, one numerical-library thread. Inference comparisons ran sequentially. A small training smoke test overlapped framework startup of
the first 2,000-update training attempt; training-loop times include that context. The 10,000-update selected run and
all inference comparisons ran sequentially.

## Oracle pilot and training

```bash
local/venv/bin/continuous-constraints run --config configs/pilot_gaussian2d.toml --output local/runs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 local/venv/bin/python -m unittest discover -s test -v
local/venv/bin/continuous-constraints train --config configs/train_gaussian2d.toml --output local/runs
local/venv/bin/continuous-constraints train --config configs/train_gaussian2d_extended.toml --output local/runs
```

The final 29-test validation log is `local/test/learned-final-tests.log`.
The optional CPU torch installation is 2.15.0+cpu; numerical dependencies and
versions are in each provenance file. In this network-restricted sandbox,
third-party torch dependencies were linked into the ignored project environment
from an existing local dependency installation. No parent project package or
checkpoint was imported. The normal portable install is:

```bash
local/venv/bin/python -m pip install --no-build-isolation -e '.[learned]'
```

The selected checkpoint is recorded by SHA256 in README.md and run-index.json.
The 2,000-update training pilot is retained, and only the extended run's
validation-selected update-8000 checkpoint is evaluated across methods.

## Sequential matched evaluation

The following orchestration was executed after all tests completed. It runs
identical library code to the CLI, keeping torch imported between learned runs
and preserving sequential sampler timing. It prints every fresh output path.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib local/venv/bin/python - <<'PY'
from pathlib import Path
from time import perf_counter
from continuous_constraints.pilot import load_config,run
from continuous_constraints.artifacts import fresh_directory,write_json
root=Path.cwd()
output=fresh_directory(Path('local/runs'),'paired-study')
checkpoint=Path('local/runs/20261211T093341108754Z-train-6d272e62/checkpoint.pt')
index={'checkpoint':str(checkpoint)}
for name,config,model in [
    ('oracle_pilot','configs/learned_gaussian2d.toml',None),
    ('learned_pilot','configs/learned_gaussian2d.toml',checkpoint),
    ('oracle_confirmation','configs/confirm_gaussian2d.toml',None),
    ('learned_confirmation','configs/confirm_gaussian2d.toml',checkpoint)]:
    start=perf_counter()
    path=run(load_config(Path(config)),output/name,root,checkpoint=model)
    index[name]=str(path)
    index[name+'_pipeline_seconds']=perf_counter()-start
    write_json(output/'run-index.json',index)
    print(name,':',path,'seconds:',round(perf_counter()-start,3),flush=True)
print('STUDY:',output,flush=True)
PY
```

Recorded pipeline times (including metrics, plots, saving, and first import
when applicable) were 4.799 s oracle pilot, 38.242 s learned pilot, 7.324 s oracle
confirmation, and 8.038 s learned confirmation. The first learned pipeline
includes torch import/setup. These differ from the sampler-only times in tables.

Equivalent per-run CLI usage is documented in the root README. It creates fresh
directories as well. Replace the checkpoint path when reproducing from new training.

## Curated report

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=local/cache/matplotlib local/venv/bin/python -m continuous_constraints.comparison --oracle local/runs/20261211T093639474567Z-paired-study-dd9867e7/oracle_confirmation/20261211T093725091839Z-pilot-24028571 --learned local/runs/20261211T093639474567Z-paired-study-dd9867e7/learned_confirmation/20261211T093732436236Z-learned-cd706744 --training local/runs/20261211T093341108754Z-train-6d272e62 --output docs/experiments/first-gaussian-study
```

The output directory must not already exist; choose a fresh location when
regenerating. The report was then annotated with interpretation, pilot tables,
and this command record. All underlying numbers are retained in raw summaries
and the compact metrics CSV.
