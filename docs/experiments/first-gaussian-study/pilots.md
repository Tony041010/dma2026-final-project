# Pilot screens retained before confirmation

These 512-source screens are directional evidence, separate from the frozen 2,000-source confirmation. No checkpoint was selected from steering results.

## Original four-setting oracle pilot (32 steps)

| rho | U=b | Method | Mean V | Var V | Empirical W1 | Feasible |
|---:|---:|---|---:|---:|---:|---:|
| 0.0 | 0.0 | M0 | 0.0210 | 1.0046 | 0.0456 | 0% |
| 0.0 | 0.0 | M1 | 0.0210 | 1.0046 | 0.0456 | 100% |
| 0.0 | 0.0 | M3-base | 0.0538 | 6.5883 | 1.2587 | 100% |
| 0.0 | 0.0 | F0 | 0.1216 | 0.9856 | 0.1116 | 100% |
| 0.0 | 2.0 | M0 | 0.0210 | 1.0046 | 0.0772 | 0% |
| 0.0 | 2.0 | M1 | 0.0210 | 1.0046 | 0.0772 | 100% |
| 0.0 | 2.0 | M3-base | 0.0538 | 6.5883 | 1.2815 | 100% |
| 0.0 | 2.0 | F0 | -0.0540 | 0.9790 | 0.0402 | 100% |
| 0.9 | 0.0 | M0 | 0.0614 | 0.8347 | 0.3886 | 0% |
| 0.9 | 0.0 | M1 | 0.0614 | 0.8347 | 0.3886 | 100% |
| 0.9 | 0.0 | M3-base | 0.0433 | 1.1573 | 0.5114 | 100% |
| 0.9 | 0.0 | F0 | -0.0287 | 0.2983 | 0.0833 | 100% |
| 0.9 | 2.0 | M0 | 0.0614 | 0.8347 | 1.7365 | 0% |
| 0.9 | 2.0 | M1 | 0.0614 | 0.8347 | 1.7365 | 100% |
| 0.9 | 2.0 | M3-base | 1.6636 | 1.1573 | 0.5235 | 100% |
| 0.9 | 2.0 | F0 | 1.6283 | 0.2965 | 0.1705 | 100% |

The rho=0 projection control matches its correct target within finite-source/integration error. M3 is badly overdispersed even in this independent case. The identity-reinterpolation diagnostic shares that tangent distortion, so it cannot be attributed solely to constraint projection.

## Matched correlated pilot (same source/reference/F0 streams across oracle and learned)

| Source | U=b | Steps | Method | Mean V | Var V | W1 |
|---|---:|---:|---|---:|---:|---:|
| oracle_pilot | 0.0 | 32 | M1 | 0.0614 | 0.8347 | 0.3946 |
| oracle_pilot | 0.0 | 32 | M3-base | 0.0433 | 1.1573 | 0.5190 |
| oracle_pilot | 0.0 | 32 | F0 | 0.0490 | 0.2556 | 0.0719 |
| oracle_pilot | 2.0 | 32 | M1 | 0.0614 | 0.8347 | 1.7267 |
| oracle_pilot | 2.0 | 32 | M3-base | 1.6636 | 1.1573 | 0.5348 |
| oracle_pilot | 2.0 | 32 | F0 | 1.6135 | 0.2355 | 0.1747 |
| oracle_pilot | 2.0 | 64 | M1 | 0.0626 | 0.8712 | 1.7255 |
| oracle_pilot | 2.0 | 64 | M3-base | 1.7436 | 1.6981 | 0.7086 |
| oracle_pilot | 2.0 | 64 | F0 | 1.7025 | 0.2539 | 0.0951 |
| oracle_pilot | 2.0 | 128 | M1 | 0.0632 | 0.8900 | 1.7249 |
| oracle_pilot | 2.0 | 128 | M3-base | 1.7892 | 2.5977 | 0.9529 |
| oracle_pilot | 2.0 | 128 | F0 | 1.7414 | 0.2161 | 0.0606 |
| learned_pilot | 0.0 | 32 | M1 | 0.0586 | 0.8251 | 0.3897 |
| learned_pilot | 0.0 | 32 | M3-base | 0.0401 | 0.9421 | 0.4560 |
| learned_pilot | 0.0 | 32 | F0 | 0.0523 | 0.2248 | 0.0578 |
| learned_pilot | 2.0 | 32 | M1 | 0.0586 | 0.8251 | 1.7295 |
| learned_pilot | 2.0 | 32 | M3-base | 1.7375 | 0.8676 | 0.4342 |
| learned_pilot | 2.0 | 32 | F0 | 1.6637 | 0.1894 | 0.1244 |
| learned_pilot | 2.0 | 64 | M1 | 0.0611 | 0.8651 | 1.7269 |
| learned_pilot | 2.0 | 64 | M3-base | 1.8983 | 1.0110 | 0.5001 |
| learned_pilot | 2.0 | 64 | F0 | 1.8268 | 0.1768 | 0.0401 |
| learned_pilot | 2.0 | 128 | M1 | 0.0624 | 0.8856 | 1.7257 |
| learned_pilot | 2.0 | 128 | M3-base | 2.0246 | 1.1357 | 0.5794 |
| learned_pilot | 2.0 | 128 | F0 | 1.9448 | 0.1341 | 0.1575 |

All attempts, controls, pre/post corrections, reference floors, paired intervals, source hashes, costs and failures remain in the raw run paths listed in run-index.json. The held-out configuration was frozen before these learned pilot results were read.
