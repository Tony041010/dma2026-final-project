# 4D fixed-intersection angle study

[Documentation map](../../README.md)

## Result

**Finite split corrections caused additional conditional-distribution error through
later model queries. A final joint projection fixed feasibility but left that tangent
error intact. M5 offered no advantage over the available small joint solve in this study.**

At rho=.9, theta=5 degrees, 64 steps, 2,000 held-out sources:

| Method | Oracle free sliced W1 | Learned free sliced W1 | Oracle normal distance | Learned normal distance |
|---|---:|---:|---:|---:|
| M1 | 1.6667 | 1.6474 | 8.698e-15 | 8.637e-15 |
| M3-base | 0.6735 | 0.5187 | 1.54e-15 | 1.551e-15 |
| M5-S1 | 1.8172 | 1.4483 | 2.873 | 2.438 |
| M5-S2 | 1.7576 | 1.4035 | 2.6 | 2.238 |
| M5-S4 | 1.6502 | 1.3212 | 2.14 | 1.894 |
| M5-S8 | 1.4748 | 1.1823 | 1.478 | 1.377 |
| F0 | 0.0882 | 0.0668 | 1.53e-15 | 1.534e-15 |

M1/M3/F0 are 100% feasible at 1e-10; every uncorrected M5 budget here is
0% feasible. Joint terminal correction makes all M5 outputs feasible but leaves
every reported free sliced W1 unchanged. M0 is an unconstrained ODE control,
0% feasible, and has the same free law as M1. The reference floor is .01282;
R0/R1 free sliced W1 is .01723/.00980. No confirmation output is nonfinite and
no solve fails across the nine oracle and five learned cases.

The angle changes the constraint representation while keeping the intersection
and reference fixed. For eight sweeps:

| Angle | Oracle M5 free sliced W1 | Learned M5 free sliced W1 | Learned excess over M3 (95% paired interval) |
|---|---:|---:|---|
| 90° | 0.67350 | 0.51874 | [0.00000, 0.00000] |
| 45° | 0.67377 | 0.51898 | [0.00021, 0.00026] |
| 15° | 0.78827 | 0.61187 | [0.08770, 0.10050] |
| 5° | 1.47485 | 1.18231 | [0.64155, 0.69421] |

Joint M3 and F0 outputs stay invariant across angles (within solve roundoff);
M5 coincides with M3 at 90 degrees. At 5 degrees, learned eight-sweep M5 has
free mean (1.8414,.6240), covariance [[1.1390,-.3430],[-.3430,4.6065]], versus
target mean (1.8,1.8) and covariance .19 I. This is a large anisotropic tangent
error. Learned F0 has mean
(1.7075,1.7482), covariance [[.17892,-.00414],[-.00414,.17993]] at 64 steps;
the moments quantify its remaining error.

![Angle, fidelity and cost comparison](angle-comparison.png)

![Full-window paired learned free samples](learned-paired-full.png)

Gray points are true conditional draws; blue points are the first 512 source
indices, with the first eight numbered consistently across methods. F0 includes
additional fixed random paths. Full-window paired figures include all displayed
tails. The additional `oracle-paired.png`/`learned-paired.png` figures use the
fixed window [-3,5] and clip tails outside it; all metrics use all finite attempts.

## Attribution and refinement

- The fixed-endpoint split/joint terminal identity holds to 1.56e-14 in
  confirmation. Exact per-family and joint projector properties pass numerical tests.
- With rho=0, M3 and every M5 have exactly matching free outputs at all angles:
  the oracle has no normal-to-tangent coupling. They still have wrong tangent
  variance because fixed-source endpoint reinterpolation differs from ordinary ODE FM.
- For the correlated oracle, observed endpoint-query differences agree with
  the exact Gaussian Jacobian prediction Q^T J_D delta_x to 1.78e-15 over the
  saved first-index traces. The nonzero normal-to-tangent contribution and exact
  affine population recurrences corroborate feedback beyond Monte Carlo noise.
  The learned-run Jacobian fields use the oracle as a labeled diagnostic only;
  no learned-Jacobian identity or derivative-based new sampler is claimed.
- At 5 degrees, oracle M0 paired error to the exact Gaussian endpoint map falls
  from .03822 at 64 steps to .01921 at 128. Despite this integration improvement,
  oracle M3 sliced W1 grows .67350 -> .89924; M5-S8 grows 1.47485 -> 1.69039.
  Steering error grows while M0 Euler error decreases.
- Oracle F0 improves .08818 -> .05757 with refinement. Learned F0 changes
  .06678 -> .06447, while its variances fall to .13958/.14847 and mean becomes
  (1.80273,1.87143). Learned M5-S8 changes 1.18231 -> 1.20221. A small scalar
  distance can hide shifts in mean and variance; report their separate values.

![Step refinement](refinement.png)

## Frozen model and costs

One unconditional 4,804-parameter 64x64 SiLU MLP, batch=128, Adam lr=.001,
10,000 updates, one seed. Independent validation MSE selects update 9800:
MSE=1.367996, privileged oracle-excess diagnostic=.012014. Generation validation
coordinate W1=.05881/.04078/.03869/.05073, variances=.86990/.91386/.91609/.85780,
no nonfinite outputs. Freeze before confirmation; use the same checkpoint for
every learned method/angle/refinement. These unconditional diagnostics include
integration error; the learned model is approximate.

Checkpoint SHA256:
`bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15`.
Optimization uses 1,280,000 examples and 5.1116 seconds; the loop takes 5.1989
seconds including validation, excluding imports/optimizer startup, reference
preparation, I/O and figures. Tiny local/test runs provide software checks. See raw provenance for NumPy/build/thread settings;
training uses CPU PyTorch 2.15.0, float32. No GPU or parent checkpoint is used.

At 2,000 sources, batch=128, 64 steps, every full sampler has 1,024 batched
velocity calls / 128,000 examples; oracle calls also have 1,024 analytic solves.
M1 shares M0 work and adds 16 joint projection solves. M3/F0 each use 1,024
joint projection solves. M5-S1 uses 2,048 family solves and 64 population sweeps;
M5-S8 uses 16,384 family solves and 512 population sweeps, corresponding to
2,048,000 family-projection examples. F0 additionally draws 1,024,000 scalar
normals. There are no VJPs/JVPs. The common terminal diagnostic costs another
16 joint solves / 2,000 projection examples per method and is never hidden.

Single sequential 5-degree learned sampler times: M1 including M0 73.6 ms,
M3 111.8 ms, M5-S1 120.7 ms, M5-S8 291.4 ms, F0 135.1 ms. They include tracing,
exclude separately recorded reference/setup/metrics/postprocessing, and are
single-run observations. Reference construction
is shared per rho and charged separately. Population/feedback diagnostic algebra
is privileged additional work outside sampler costs. Logical stored output bytes
describe stored arrays. Projection and noise costs differ at equal NFE.

![Training validation and correlated unconditional samples](training.png)

## Validation and limits

36 tests pass without skips (`local/test/angle-final-tests.log`), including
fixed-intersection/rank checks, conditional moments, finite-sweep convergence,
fixed-endpoint identity, exact discrete population recurrence, ODE refinement,
both free coordinates/failures, sweep accounting, artifact integration, and
tiny 2D/4D training/reload/inference. Curated oracle/learned source/reference
hash pairing is checked before report generation; saved F0 seed conventions match.

These experiments show the behavior of finite M5 splitting in this sampler family. The independence
control and one correlated covariance/offset, one family order, Gaussian data,
four angles, finite budgets, and one training seed limit generalization.
The paired bootstrap conditions on fixed references/random paths and
uses 64 repeats and 16 tangent directions. True-covariance R1 directly samples this Gaussian conditional. The oracle
recurrences and terminal identity explain the observed projection feedback.
Future confirmation uses fresh pools.

## Question and protocol

Does finite splitting inside fixed-source endpoint reinterpolation alter the
conditional tangent law through later unconditional-model queries? Terminal
splitting of one fixed endpoint cannot alter its tangent coordinates; a subsequent
joint projection erases that terminal difference. Repeating model queries is a
different mechanism. Alternating projection and its angle dependence are classical;
M5 is the experimental finite-sweep variant.

Data: zero-mean 4D Gaussian with unit variances and rho correlations in pairs
(1,3) and (2,4), all other off-diagonal entries zero. Covariance eigenvalues are
1-rho and 1+rho, each twice; rho is 0 or .9. Canonical equalities are x1=x2=2,
leaving free coordinates (x3,x4). For rho=.9 the true conditional is
N((1.8,1.8),.19 I) on this plane; rho=0 gives N((0,0),I).

Supplied normals are e1 and cos(theta)e1+sin(theta)e2 with correspondingly
transformed rhs. Theta={90,45,15,5} degrees changes the representation only.
The target is the true-data conditional under the zero-width Euclidean supplied
residual tube, ||Ax-b||_2<=eps as eps tends to zero. Constant invertible row changes
preserve this normalized limiting law; finite tolerance geometry differs.
Report supplied residual and canonical ||(x1,x2)-(2,2)||_2, the latter also the
Euclidean distance to the intersection. Ambient Gaussian support is full R4;
conditional support is the fixed affine plane, so feasibility measures that support.

Methods: M0 uniform-grid explicit Euler FM ODE; M1 projects those exact completed
outputs; M3-base projects predicted endpoint means then reinterpolates with the
original source; M5 substitutes 1/2/4/8 complete first-family-then-second-family
sweeps in that same loop. Every endpoint starts a new projection problem. F0 is
[FLOWER v2 §3 and Algorithm 1](https://arxiv.org/html/2509.26287v2)'s declared
noiseless affine limit, gamma=1, with isotropic tangent uncertainty and refreshed
source noise, as specified in docs/archive/PILOT.md. R0/R1 use privileged true Gaussian
parameters; M3-unsteered is a targeted identity-reinterpolation diagnostic.
No full PCFM/ECI reproduction, covariance injection into F0, Dykstra, or adaptive
allocation is implemented.

Before evaluating confirmation, freeze the covariance/target, all angles/budgets,
a 256-source/2,000-reference/32-step oracle screen, and a 2,000-source/
10,000-reference/64-step confirmation. Screen refinement at 5 degrees uses
16/64/128 steps; confirmation adds 128 steps there. Seeds: screen 20261401,
training 20261420, confirmation 20261511. Sources use the master seed; reference,
R0, floor, eta, epsilon and bootstrap use seed+1 through seed+6. Confirmation reference/control/F0 role streams additionally use the stable
token round((rho+1)*1e8); bootstrap uses seed+6 directly, with common source-index
resamplings across cases. Original config seed-rule wording overgeneralized the
rho token to bootstrap; `metadata-errata.json` corrects this description without
changing any samples, metrics, intervals, or checkpoints. Screen's earlier
rho-list-index role streams are recorded in its own config/provenance. Sources,
references and F0 paths are paired across compatible methods/angles and final
oracle/learned runs. Time refinements reuse stream starts.

CPU, float64 states/projections, batch=128, one numerical-library thread; learned
MLP arithmetic float32. Direct affine linear solves have no iteration limit,
damping or iterative tolerance. Feasibility tolerance is 1e-10. Constraint rank,
A/Gram condition numbers and all matrices are saved per case. Failed solves and
nonfinite attempts are retained. Every method additionally has a separately
charged joint terminal correction diagnostic; its raw output is the main result.

## Metrics and uncertainty

Evaluate all attempts for feasibility, all finite attempts for fidelity, with no
feasibility filtering. Report both free means, the full 2x2 covariance, empirical
16-direction free sliced W1 and sliced energy, 16-direction ambient sliced W1,
and the independent matched-size-to-full-reference noise floor. The tangent
directions are equally spaced on [0,pi); ambient directions are coordinate axes
and normalized signed coordinate pairs. These directions are fixed before runs.
Covariance uses ddof=0. Gaussian moment W2 is population-exact only for the known
oracle output law; for learned outputs it is a Gaussian moment approximation.

64 paired percentile bootstrap repeats compare free sliced W1 to M3-base,
resampling original source indices jointly and conditioning on the saved reference
and F0 paths. They exclude new-reference, new-F0-stream and training-seed variation,
and have no multiplicity correction. They support this controlled setting only.
The 4D sliced W1 uses two free coordinates; the first study uses 1D W1.

## Artifacts

- `metrics.csv`: all methods, both phases, every screen/confirmation case, costs.
- `confirmation-summary.json`: full metrics, controls, floors, paired intervals,
  rank/conditioning, provenance links and feedback diagnostics.
- `oracle-population.json`: privileged exact discrete Gaussian moment recurrences.
- `run-index.json`: retained raw runs; resolved configs, source hashes, versions,
  checkpoints, inputs, failures, outputs and index-selected traces live there.
- `angle-comparison.png`, `refinement.png`, `training.png`, and paired sample plots.

Raw NPZ arrays/checkpoints remain ignored in fresh local/runs directories.
No independent project Git revision exists; per-run source hashes are authoritative.
A failed online dependency-install attempt made no training run; CPU PyTorch and
third-party dependencies were restored from the local wheel cache. An extra
one-update diagnostic under local/test is plumbing and is excluded from research
training costs. No parent code or checkpoints are imported.

Verified execution and report-generation commands: [commands.md](commands.md).
