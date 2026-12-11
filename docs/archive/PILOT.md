# Minimal first check

Selected by the user on 2026-12-11 to reduce the initial workload. This oracle
protocol has now run, followed by one frozen learned setting and held-out
confirmation. See REPORT and experiments/first-gaussian-study for observations.
This page defines the initial oracle protocol; spec §4 supersedes the earlier
broad initial-method list.

## What to run

**One testbed:** standard bivariate Gaussian with correlation rho, equality U=b.
Use the analytic unconditional FM oracle first. No training, mixture, sphere,
nonlinear constraint, angle sweep, or new algorithm in this first check.

| Main output row | Method | Question |
|---|---|---|
| M0 | Ordinary unconditional FM ODE integration | Is the base numerical sampler accurate? |
| M1 | Euclidean projection of exactly those M0 outputs | How much conditional bias does terminal projection cause? |
| M3-base | Joint endpoint projection with fixed-source reinterpolation | Does simple correction during sampling improve the law? |
| F0 | FLOWER, documented noiseless affine limit | How does a published posterior-sampling family compare? |

**Correctness controls:** R0 direct conditional sampling, and R1 classical
covariance-aware correction of true Gaussian draws. They use known distribution
parameters, need no trained models, and should not be advertised as new methods.
Include their target moments/noise floor in the main results. Reuse underlying
Gaussian sources where the control's construction permits it.

**Small diagnostic:** M3-unsteered on the independent and one correlated case.
It isolates the effect of changing the sampler to endpoint reinterpolation.
Keep this evidence, but do not launch a full extra sweep or omit it while
attributing M3-base's behavior solely to constraint projection.

## Small workload and outputs

- rho in {0,0.9}, b in {0,2}: four settings, with a correct-projection control.
- 512 initial Gaussian sources per setting, shared across compatible methods.
- 32 time steps. Check 16 and 64 steps on rho=0.9, b=2 for numerical attribution;
  expand refinement only if convergence is unresolved.
- Independent analytic reference pool, initially 2,000 samples; record its seed.
  Add a matched-size reference-versus-reference metric floor.
- Float64, CPU, explicit batch/thread settings and seeds; benchmark before expanding.
- Primary metrics: all-attempt residual, free-coordinate mean/variance error,
  sample-based 1D Wasserstein, actual calls/solves/time, and nonfinite failures.
- Figures: conditional density against the analytic target, mean/variance versus
  rho/b, and pre/post-correction residual/fidelity. Add paired source intervals
  for a comparison claim; a first small screen is only directional evidence.

This is four sampling methods and analytic controls, **not four models to train**.
M1 reuses M0 outputs. M3-base and its identity diagnostic share one implementation.
Keep stochastic seeds and reference generation separate from source seeds.

## F0: affine noiseless FLOWER limit

Source: [Pourya et al., FLOWER 2509.26287v2](https://arxiv.org/html/2509.26287v2),
method §3 (equations 10–13) and Appendix 8.1. The paper's main formulation uses
Gaussian observation noise. Our hard equality requires a documented limit;
F0 uses the FLOWER-noiseless-affine limit. The following is the algebraic zero-noise limit of its local
isotropic Gaussian conditioning step. Its local mean/covariance limit has numerical
unit checks. The experiments measure full-sampler conditional fidelity.

For full-row-rank A, original/current state x at t<1, and next time s:

```text
d = x + (1-t) v(x,t)
nu(t) = (1-t) / sqrt(t^2 + (1-t)^2)
P_N = I - A^T solve(A A^T, A)
m = d + A^T solve(A A^T, b - A d)
eta, epsilon ~ independent N(0,I), fresh each iteration
z = m + nu(t) P_N eta
x_next = (1-s) epsilon + s z.
```

Use the original shared source for initialization and separate reproducible
streams for fresh eta/epsilon. Set the paper's uncertainty switch gamma=1 for
this posterior-sampling comparison. Do not substitute gamma=0 or fixed-source
reuse without labeling an ablation. Do not replace the local isotropic covariance
with R1's privileged true covariance. That would be a different comparator.

The affine mean is feasible and the added uncertainty lies in null(A), so z is
feasible up to solve precision. The noisy query x_next need not be feasible at
intermediate times; at s=1 it equals z. Charge noise draws/solves/model examples;
compare actual cost alongside NFE.

To check the limit, the finite positive-noise local conditioning expressions are:

```text
G = sigma_noise^2 I + nu(t)^2 A A^T
m_sigma = d + nu(t)^2 A^T solve(G, b - A d)
S_sigma = nu(t)^2 I - nu(t)^4 A^T solve(G, A).
```

As sigma_noise tends to zero, m_sigma tends to m and S_sigma to nu(t)^2 P_N.
Use stable algebra and interior-time checks to validate this substep. If positive noise is used as an
actual experimental target, compute its matching analytic posterior and report
it separately; neither arbitrary tiny noise nor a final projection makes that
comparison equivalent to the hard-equality experiment.

FLOWER contains a known-posterior Gaussian-mixture experiment. Read the full
algorithm before implementation and record the exact variant/config.

## What waits

- M5 alternation: second check only, in the fixed-intersection 4D angle problem.
- Mixtures and learned models: after Gaussian/oracle controls pass, if useful.
- beta-Flow, HardFlow, D-Flow SGLD, MAFM, gradient guidance, extra ECI variants,
  Dykstra, fields, and nonlinear constraints: deferred, not first-check requirements.

If reference, oracle integration, or F0 limit checks fail, fix them before judging
methods. If a simple known correction solves the case, report it. No advantage
or novelty is required for this first check to be useful.
