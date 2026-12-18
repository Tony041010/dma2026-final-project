# Reproduce CIFAR-10 experiments C and D

Run sequentially from the repository root. Use the original trained
checkpoint and official CIFAR-10 binary archive from the
[previous pilot](../cifar-ppr/commands.md). The runner checks both hashes.
Each experiment prints a new directory. Substitute the new calibration
and test paths below. Choose a fresh export directory to preserve these
curated results.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/local/cache/matplotlib" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
python3 -m unittest discover -s test
python3 -m continuous_constraints.cifar_cd --config configs/cifar_cd.toml --checkpoint local/runs/20261217T112813976076Z-cifar-train-c8a5a6a0/checkpoint.pt --data local/data/cifar-10-binary.tar.gz
python3 -m continuous_constraints.cifar_cd --config configs/cifar_cd.toml --checkpoint local/runs/20261217T112813976076Z-cifar-train-c8a5a6a0/checkpoint.pt --data local/data/cifar-10-binary.tar.gz --validation local/runs/20261217T121745587617Z-cd-curve-f338063f
python3 -m continuous_constraints.cifar_cd_report --study local/runs/20261217T121925557821Z-cd-test-6639704e --output docs/experiments/cifar-cd
```

Calibration and test directories include resolved configuration, revision,
source hashes, model/array digests, device and versions. Calibration stores
the paired probe outputs and each suffix cost. Test folders retain sources,
measurements via the input images and masks, noise paths, per-draw data,
pre/post outputs, timing components, warm-up costs and actual allocations.
The report command checks the saved results against a QR basis in raster
order and exports CSV tables, run indices and plots. Narrative is maintained
separately. The test driver and report were added after calibration.
