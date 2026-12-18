# Reproduce CIFAR-10 PPR

Run from the project root with the CPU PyTorch, NumPy and Matplotlib
environment. The dataset is stored in ignored local/data. The recorded
download used a resumable transfer. Verify the complete file before using
the test split. Reuse the existing checkpoint when available. For a fresh
run replace the paths below with the directories printed by the preceding
commands. Use a new report destination to preserve the original export.

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/local/cache/matplotlib" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p local/data
curl -fsSL --retry 3 --max-time 1800 -C - https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o local/data/cifar-10-binary.tar.gz
md5sum local/data/cifar-10-binary.tar.gz
python3 -m unittest discover -s test
python3 -m continuous_constraints.cifar_model --config configs/cifar_ppr.toml --data local/data/cifar-10-binary.tar.gz
python3 -m continuous_constraints.cifar_study --checkpoint local/runs/20261217T112813976076Z-cifar-train-c8a5a6a0/checkpoint.pt --data local/data/cifar-10-binary.tar.gz
python3 -m continuous_constraints.cifar_study --checkpoint local/runs/20261217T112813976076Z-cifar-train-c8a5a6a0/checkpoint.pt --data local/data/cifar-10-binary.tar.gz --validation local/runs/20261217T112944701225Z-cifar-curve-704aa103
python3 -m continuous_constraints.cifar_timing --study local/runs/20261217T114041546528Z-cifar-test-bb24ed1b
python3 -m continuous_constraints.cifar_report --study local/runs/20261217T114041546528Z-cifar-test-bb24ed1b --output docs/experiments/cifar-ppr --timing local/runs/20261217T114247086917Z-cifar-timing-82a330c6
```

The official MD5 is c32a1d4ab5d03f1284b67883e8d87530. The study runner
checks the complete checksum before testing and matches the hash of the
training batch to the one saved during training. During the recorded run
the first binary member was available before the download finished. The
validation runner generated a reusable curve before the transfer control
and the additional 10-sweep grid were added. Those controls affect only
the test phase. The 4D comparison reads the earlier study's curves.csv.

The report regenerates figures, tables and run-index.json. The narrative
and protocol are maintained separately. Per-run provenance retains code
hashes, including uncommitted source changes. Test NPZs contain pre/post
images. Each input NPZ includes original images, masks and all random
arrays. The validation directory retains both perturbed outputs and the
baseline. The model and dataset stay under ignored local/ directories.
