# First Gaussian oracle-versus-learned study

[Documentation map](../../README.md)

Exploratory CPU study, one training seed. All samples are synthetic; the target is the true Gaussian conditional.


## What this first study shows

- Feasibility and conditional fidelity differ. M1 is feasible but preserves the wrong V law; the mean error is large at U=2.
- The specified simplified M3 improves the rare-target mean, but its spread remains too wide. At U=0 it is worse than terminal projection.
- F0 is closest among the four main methods at the fixed 64-step learned setting, but its variance is still about 14% below the target at U=2.
- Step refinement changes the error: oracle F0 improves from 64 to 128 steps, while this frozen learned F0 worsens. Model and sampler errors interact across step counts.
- R0/R1 remain stronger exact-Gaussian controls and require no trained FM. These known analytic mechanisms solve the toy case.

The original independent/correlated 512-source oracle screen and the paired learned pilot are retained in [pilots.md](pilots.md). All quantitative claims here are limited to this Gaussian setup and one trained seed.

## Frozen model and independent evaluation

The network has 4,546 parameters: input (U,V,t), two width-64 SiLU hidden layers, output two velocities. It is trained unconditionally with independent-path velocity regression; no target b is supplied.
A 2,000-update training pilot was extended to 10,000 updates based only on validation. Update 8000 was selected by minimum independent validation regression loss and frozen before learned steering/held-out results.
Selected validation MSE to the analytic oracle velocity: 0.01486. Generation-validation coordinate W1: [0.025392211683078588, 0.016959065936545007]. These diagnostics use privileged analytic references.
Optimization loop: 5.167 s, 1,280,000 training examples. This excludes process/import/optimizer startup, data/reference preparation, checkpoint I/O and plotting.

![Training and unconditional generation](training.png)

The held-out configuration was fixed before learned evaluation: rho=0.9, b in {0,2}, 2,000 common initial sources, 10,000 independent references, 64 steps, 128-step refinement at b=2. Master seed 20261311 differs from training and the 512-source pilot. Oracle/learned source, reference, and F0 noise streams match. Sampler states/projection use float64; network inference uses float32. CPU, one numerical-library thread. Software: Python 3.12.3, NumPy 1.26.4, Matplotlib 3.6.3, PyTorch 2.15.0+cpu.

## Main held-out results

All rows below are before the optional common terminal diagnostic. M1 already includes its defining terminal projection. Mean/variance refer to free coordinate V; W1 is empirical against the true conditional reference. Fidelity uses all finite attempts without filtering for feasibility. Feasibility denominator includes every attempt; tolerance 1e-10.

### U=0: target V ~ N(0.00, 0.19)

| Model | Method | Feasible | Mean V | Var V | W1 ↓ | Residual mean | Sampler ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Oracle | M0 | 0.0% | 0.0156 | 0.9750 | 0.4391 | 7.85e-01 | 24.8 |
| Oracle | M1 | 100.0% | 0.0156 | 0.9750 | 0.4391 | 0.00e+00 | 25.0 |
| Oracle | M3-base | 100.0% | 0.0128 | 1.6530 | 0.6779 | 0.00e+00 | 45.6 |
| Oracle | F0 | 100.0% | -0.0237 | 0.2310 | 0.0459 | 0.00e+00 | 47.1 |
| Learned | M0 | 0.0% | 0.0135 | 0.9740 | 0.4407 | 7.83e-01 | 74.0 |
| Learned | M1 | 100.0% | 0.0135 | 0.9740 | 0.4407 | 0.00e+00 | 74.2 |
| Learned | M3-base | 100.0% | 0.0134 | 1.0613 | 0.5083 | 0.00e+00 | 94.6 |
| Learned | F0 | 100.0% | -0.0072 | 0.1758 | 0.0166 | 0.00e+00 | 98.8 |

Analytic controls, independent draws (privileged):
- R0: mean 0.0047, variance 0.1862, W1 0.0082.
- R1: mean -0.0014, variance 0.1919, W1 0.0077.
- Reference floor, matched samples versus full reference: W1 0.0088; matched reference-versus-reference W1 0.0137.
- Oracle M3-base minus M1 W1, paired 95% interval: [0.2187, 0.2585].
- Oracle F0 minus M1 W1, paired 95% interval: [-0.4219, -0.3660].
- Learned M3-base minus M1 W1, paired 95% interval: [0.0528, 0.0840].
- Learned F0 minus M1 W1, paired 95% interval: [-0.4473, -0.3966].

### U=2: target V ~ N(1.80, 0.19)

| Model | Method | Feasible | Mean V | Var V | W1 ↓ | Residual mean | Sampler ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Oracle | M0 | 0.0% | 0.0156 | 0.9750 | 1.7857 | 2.00e+00 | 24.0 |
| Oracle | M1 | 100.0% | 0.0156 | 0.9750 | 1.7857 | 2.79e-17 | 24.2 |
| Oracle | M3-base | 100.0% | 1.7128 | 1.6530 | 0.6825 | 0.00e+00 | 43.8 |
| Oracle | F0 | 100.0% | 1.6889 | 0.2297 | 0.1131 | 0.00e+00 | 46.5 |
| Learned | M0 | 0.0% | 0.0135 | 0.9740 | 1.7878 | 1.98e+00 | 74.1 |
| Learned | M1 | 100.0% | 0.0135 | 0.9740 | 1.7878 | 2.07e-17 | 74.3 |
| Learned | M3-base | 100.0% | 1.8674 | 0.9875 | 0.4774 | 0.00e+00 | 93.3 |
| Learned | F0 | 100.0% | 1.8130 | 0.1632 | 0.0231 | 0.00e+00 | 102.7 |

Analytic controls, independent draws (privileged):
- R0: mean 1.7887, variance 0.1848, W1 0.0157.
- R1: mean 1.7986, variance 0.1919, W1 0.0102.
- Reference floor, matched samples versus full reference: W1 0.0100; matched reference-versus-reference W1 0.0218.
- Oracle M3-base minus M1 W1, paired 95% interval: [-1.1492, -1.0432].
- Oracle F0 minus M1 W1, paired 95% interval: [-1.7135, -1.6144].
- Learned M3-base minus M1 W1, paired 95% interval: [-1.3567, -1.2510].
- Learned F0 minus M1 W1, paired 95% interval: [-1.8011, -1.7136].

![Conditional distributions](conditional.png)

Each panel shows empirical densities using the same fixed bins [-5,7] (mass outside the window is not renormalized). The black curve is the analytic conditional. M0 and M1 have identical V marginals, so their histogram curves overlap; their feasibility differs. See figures for plotted/outside counts.

![Paired sample locations at U=2](paired-samples.png)

The scatter uses the first 128 original indices for every method, never selected by success. Gray reference points lie on U=2; dashed lines delimit the target central 95% interval for V. M0 remains a cloud; feasible rows lie on the equality line, but their spread/center can differ.

## Refinement and oracle population diagnostics

The following exact population calculations apply only to the affine analytic-oracle algorithms. Their Gaussian laws follow by propagating means/covariances through the implemented discrete updates, including F0 fresh noise. They separate finite-source noise from algorithm bias.

| Steps (U=2) | M0 exact-map mean error (sample) | Method | Population mean V | Population var V | Population W1 |
|---:|---:|---|---:|---:|---:|
| 64 | 0.02513 | M1 | 0.0000 | 0.9586 | 1.8001 |
| 64 | 0.02513 | M3-base | 1.7000 | 1.6315 | 0.6761 |
| 64 | 0.02513 | F0 | 1.7000 | 0.2317 | 0.1005 |
| 128 | 0.01263 | M1 | 0.0000 | 0.9791 | 1.8002 |
| 128 | 0.01263 | M3-base | 1.7427 | 2.4531 | 0.9030 |
| 128 | 0.01263 | F0 | 1.7427 | 0.2139 | 0.0576 |

### Learned refinement at U=2

| Steps | Method | Mean V | Var V | Empirical W1 |
|---:|---|---:|---:|---:|
| 64 | M1 | 0.0135 | 0.9740 | 1.7878 |
| 64 | M3-base | 1.8674 | 0.9875 | 0.4774 |
| 64 | F0 | 1.8130 | 0.1632 | 0.0231 |
| 128 | M1 | 0.0141 | 0.9970 | 1.7872 |
| 128 | M3-base | 1.9954 | 1.0972 | 0.5460 |
| 128 | F0 | 1.9510 | 0.1313 | 0.1506 |

![Oracle and learned refinement](refinement-comparison.png)

The checkpoint is identical across step counts. More steps improve oracle F0 here but worsen learned F0. Learning and sampler errors can compensate at a given step count.

## Costs, failures, and interpretation

Total nonfinite outputs in the four main rows across these recorded cases: 0. All 2,000 attempts per row remain in the metrics and arrays.
Full pre/post metrics, empirical energy/ambient distances, counts, failures, and timing are in metrics.csv and raw run summaries. All four main methods use the same per-example NFE at a selected step count; M1 reuses M0. M1 total cost includes M0; projection-only cost is recorded separately. F0 additionally generates two fresh 2D normal arrays per step. Oracle solves and learned network calls are separately counted. No competing experiment job ran during inference timing; single-run timings include tracing and Python overhead.

The Gaussian/Matheron control samples the conditional using the true covariance. M3 uses the specified fixed-source endpoint-reinterpolation update. F0 uses the affine noiseless FLOWER limit with gamma=1 and local isotropic uncertainty.

Paired intervals condition on this saved reference and F0 noise realization. They exclude fresh reference/noise streams and training-seed variation. Only one trained seed is used, and training error remains.

## Artifacts and reproducibility

- Oracle confirmation: `local/runs/20261211T093639474567Z-paired-study-dd9867e7/oracle_confirmation/20261211T093725091839Z-pilot-24028571`
- Learned confirmation: `local/runs/20261211T093639474567Z-paired-study-dd9867e7/learned_confirmation/20261211T093732436236Z-learned-cd706744`
- Selected training run: `local/runs/20261211T093341108754Z-train-6d272e62`
- Checkpoint SHA256: `df8826270291771b842bca65356cfaee48e395882ef036ab42eb3356f14c8689`
- Exact configurations, seeds, source/reference hashes, environment/build/device/dtype/threads, source hashes, and outputs are in those run directories.
- `metrics.csv` retains pre/post rows; `oracle-population.json` retains privileged population diagnostics; `run-index.json` maps raw runs.

Exact executed commands and the sequential orchestration are retained in [commands.md](commands.md).
