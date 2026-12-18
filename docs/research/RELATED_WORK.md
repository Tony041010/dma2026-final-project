# Related work and exploration guide

[Documentation map](../README.md) · [Core task and literature appendix](../../spec.md#appendix-a-core-task-and-reading-roadmap)

Primary sources checked on **2026-12-11**. Start with the six papers below.
The later catalog supports a deeper search when a direction is selected.

## Our core task

**Inference-time conditional sampling with a frozen flow-matching model under
multiple equality constraints.** We evaluate constraint residuals, fidelity to
the declared conditional law, and computational cost together. The current
mechanism question is how approximate family corrections influence later model
queries and the final free-coordinate distribution.

The next computational hypothesis is that structured family projections may help
when a joint solve is expensive. The completed Gaussian studies provide controls
for testing that hypothesis. [The project report](../PROJECT_REPORT.md) contains
the results; [the specification](../../spec.md) defines the target and protocol.

## Start with these six papers

| Order | Paper | What to extract for our task |
|---|---|---|
| 1 | [ECI — Cheng et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f9d7d6c695bc983fcfb5b70a5fbdfd2f-Abstract-Conference.html) | Endpoint correction, mixing iterations and source-refresh choices |
| 2 | [PCFM — Utkarsh et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/eacce1f7d11e2c3a7568468e0eff5d33-Abstract-Conference.html) | Shooting accuracy, relaxed correction and terminal projection costs |
| 3 | [FLOWER — Pourya et al., ICLR 2026](https://openreview.net/pdf?id=QGd34p02mI) | Local conditioning, uncertainty and fresh-noise interpolation |
| 4 | [MAFM — Chen et al., 2026 preprint](https://arxiv.org/abs/2611.16677v1) | Persistent anchors and separate tangent/normal dynamics |
| 5 | [MintFlow — Park et al., 2026 preprint](https://arxiv.org/abs/2610.02260v1) | Sensitivity of final constraints to intermediate interventions |
| 6 | [On the Guidance of Flow Matching — Feng et al., ICML 2025](https://proceedings.mlr.press/v267/feng25s.html) | Distributional targets and covariance-aware guidance |

### 1. ECI: Gradient-Free Generation for Hard-Constrained Systems

**Read:** [v2 §3.2–3.3, Algorithms 2–3, Appendix A](https://arxiv.org/html/2412.01786v2).
ECI extrapolates an endpoint, applies a constraint correction, and interpolates
back to the next query. Its sampling procedure includes within-time mixing and
a source-resampling interval. Our M3 uses a single fixed-source correction per step.

**Project follow-up:** separate mixing count and source-refresh frequency on the
Gaussian oracle. Measure conditional variance, feasibility and actual model calls.
This gives us a direct comparison with the update family that motivated M3.
**Reading record:** inspected the algorithms and stochasticity section.

### 2. PCFM: Physics-Constrained Flow Matching

Full title: **Physics-Constrained Flow Matching: Sampling Generative Models with
Hard Constraints**.

**Read:** [v2 §3.3–3.4 and Algorithm 1](https://arxiv.org/html/2506.04171v2).
PCFM combines endpoint shooting, a Jacobian correction, reverse interpolation,
a relaxed correction objective and terminal handling.

**Project follow-up:** compare the current endpoint-mean predictor with an actual
shooting solve while keeping the constraint and reference fixed. Charge shooting
NFE, relaxed optimization and final correction separately. This tests whether
endpoint prediction accuracy changes the split-feedback effect.
**Reading record:** inspected Algorithm 1 and the method subsections.

### 3. FLOWER: A Flow-Matching Solver for Inverse Problems

**Read:** [v2 §3, equations 10–20 and Appendix 8.1 Algorithm 1](https://arxiv.org/html/2509.26287v2).
FLOWER combines an endpoint mean, local Gaussian observation conditioning,
uncertainty sampling and refreshed-source interpolation. Our F0 uses its affine
noiseless limit. [Official implementation](https://github.com/mehrsapo/Flower).

The [paired ablation](../experiments/renoise/README.md) separates uncertainty
from source refresh and adds a same-time repeat inspired by
[Predict-Project-Renoise, §3.2 and Algorithm 2](https://arxiv.org/abs/2601.21033).
PPR optimizes the noisy state through the denoiser. The ablation uses direct
endpoint projection and the straight-line FM forward kernel.
**Reading record:** inspected the method and sampling algorithm; the repository
provides the published implementation and citation.

### 4. MAFM: Manifold Attracting Flow Matching

Full title: **Manifold Attracting Flow Matching: Physics-Constrained Sampling via
Continuous Geometric Dynamics**.

**Read:** [v1 §3, Algorithm 1, Appendices A.1 and A.4–A.5](https://arxiv.org/html/2611.16677v1).
MAFM evolves a persistent endpoint anchor, retaining tangent candidate motion and
controlling normal residual contraction. Optional input guidance uses a VJP.

**Project follow-up:** derive the affine anchor recurrence beside our M3 recurrence.
Examine how an approximate family solve affects anchor history and tangent motion.
Charge anchor solves and optional VJPs. This is close to our observed feedback
mechanism and a useful reference for a future persistent-state design.
**Reading record:** inspected §3 and Algorithm 1; appendix locations identify the
next detailed derivations to compare.

### 5. MintFlow: Minimal Trajectory Intervention for Constrained Flow Matching

**Read:** [v1 §3, Appendix B algorithm and Appendix D.3 evaluation](https://arxiv.org/html/2610.02260v1).
MintFlow chooses an intermediate perturbation using terminal-flow sensitivity and
selects the intervention time adaptively. Its image evaluation builds conditional
references from pretrained-model samples.

**Project follow-up:** compare intervention timing with our per-query corrections
on an analytic Gaussian target. Record both the conditional-reference definition
and adjoint/rollout costs. Use this paper when assessing a proposed rule that
allocates correction effort by its effect on later predictions.
**Reading record:** inspected §3.1–3.3 and D.3; Appendix B is the algorithm reading target.

### 6. On the Guidance of Flow Matching

**Read:** [v3 §3.1–3.4, especially covariance guidance and Proposition 3.4](https://arxiv.org/html/2502.02150v3).
The paper develops guidance for energy-reweighted distributions and derives local
covariance-aware approximations, including an endpoint-Jacobian relationship under
an independent affine Gaussian path assumption.

**Project follow-up:** use the Gaussian energy
`J(x)=||Ax-b||²/(2 sigma²)` and compare each finite-sigma run with its analytic
noisy posterior. This connects covariance information and tangent transport to a
precise distributional target. [Official implementation](https://github.com/AI4Science-WestlakeU/flow_guidance).
**Reading record:** inspected the framework/covariance sections and assumption statements.

## Pick the next reading branch by question

| Question | Sources to read together | Concrete output before implementation |
|---|---|---|
| Why does endpoint correction change variance? | ECI + FLOWER | Equations separating endpoint mean, mixing, uncertainty and source refresh |
| How should correction account for future model response? | MAFM + MintFlow | A recurrence/sensitivity comparison with our measured normal-to-tangent feedback |
| How can family projection become computationally useful? | PCFM + Fält/Giselsson below | A block-affine test with multiple principal angles and an efficient joint baseline |
| What conditional law should guidance target? | Feng et al. + FLOWER + beta-Flow | Explicit equality/noisy observation target, reference construction and covariance assumptions |

### Projection extension: optimal generalized alternating projections

[Fält and Giselsson, **Optimal Convergence Rates for Generalized Alternating
Projections**, arXiv:1703.10547v1 (2017)](https://arxiv.org/abs/1703.10547v1)
studies relaxation parameters for two subspaces and online estimation of the
Friedrichs angle. [Full text](https://arxiv.org/pdf/1703.10547).

**Project follow-up:** use its rate analysis when moving from two scalar constraints
to two multi-equation affine families. Compare relaxed/adaptive family solvers with
our scalar-angle repair, residual stopping and a joint solver using cached
factorizations or an appropriate iterative solve. Measure the final conditional
law as well as projection convergence. **Reading record:** inspected the abstract
and introduction; detailed parameter proofs and the adaptive algorithm are the
next reading step.

## Further sources

The following source map records earlier reconnaissance. Prioritize a row when
its mechanism matches the selected question.

| Work / primary source | Relevant mechanism or overlap | Read depth / consequence |
|---|---|---|
| [Flow Matching for Generative Modeling, Lipman et al., 2210.02747](https://arxiv.org/abs/2210.02747) | Probability-path velocity regression and ODE sampling | Abstract/metadata checked; base probability-path formulation |
| [Spanning Diffusion and Flow-based Posterior Sampling via Exact Gaussian Conditioning (beta-Flow), Deveney et al., 2610.13812v1](https://arxiv.org/html/2610.13812v1) | Gaussian/Kalman conditioning steps, trajectory correlation/prior choices | Abstract and method framing inspected; inspect the trajectory-prior and covariance assumptions |
| [HardFlow: Hard-Constrained Sampling for Flow-Matching Models via Trajectory Optimization, Li et al., 2511.08425v3](https://arxiv.org/html/2511.08425v3) | Terminal constraint enforcement through trajectory optimization | Inspected v3 surrogate formulation and Algorithm 1; trajectory-optimization comparator |
| [D-Flow SGLD, Parikh et al., 2602.21469v1](https://arxiv.org/html/2602.21469v1) | Posterior inference over source noise while keeping transport frozen | Abstract and source-space framing inspected; deferred MCMC comparator, with explicit likelihood/noise and mixing costs required |
| [D-Flow: Differentiating through Flows for Controlled Generation, 2402.14017v2](https://arxiv.org/abs/2402.14017v2) | Differentiation through a flow for controlled generation | Metadata checked; full algorithm is the next reading step |
| [PnP-Flow, Martin et al., 2410.02423v3](https://arxiv.org/abs/2410.02423v3) | Plug-and-play restoration with a frozen flow prior | Metadata checked; inspect full algorithm before implementing this nearby baseline |
| [Constrained Flow Matching via Lagrangian Dual Flows, Kurtz and Davydov, 2607.04513v2](https://arxiv.org/abs/2607.04513v2) | Dual-flow approach to constraint enforcement | Metadata checked; read full method before proposing a multiplier/dual-update mechanism |
| [Chance-constrained Flow Matching for High-Fidelity Constraint-aware Generation, Liang et al., 2509.25157v2](https://arxiv.org/abs/2509.25157v2) | Chance-constrained generation | Metadata checked; read full method and distinguish chance constraints from exact conditioning |
| [DiffusionPDE, Huang et al., 2406.17763](https://arxiv.org/abs/2406.17763) | Generative PDE inference under partial observations | Abstract/metadata checked; guidance context |

## Classical conditioning and projection controls

- [Wilson et al., Efficiently Sampling Functions from Gaussian Process Posteriors,
  ICML 2020, Theorem 1](https://proceedings.mlr.press/v119/wilson20a.html): sampling
  form of Matheron's rule. The theorem/formula was inspected. A prior Gaussian
  sample plus a covariance-weighted linear observation correction gives a
  conditional sample.
- [Bauschke and Borwein, On Projection Algorithms for Solving Convex Feasibility
  Problems, SIAM Review 1996](https://epubs.siam.org/doi/10.1137/S0036144593251710):
  projection algorithms, feasibility and angle-dependent convergence. Bibliographic
  metadata and overview inspected; use as an entry point to precise assumptions.
- [Dykstra, An Algorithm for Restricted Least Squares Regression, 1983](https://doi.org/10.1080/01621459.1983.10477029):
  classical constrained least-squares projection. Metadata/abstract inspected.
  Convergence describes nearest-point geometry. Apply those guarantees under
  the stated convexity assumptions.

## Questions for method comparison

1. **Target law:** record whether a paper conditions the true data distribution,
   a pretrained model distribution, or an energy-reweighted law. Our reference
   is the analytic true-data conditional.
2. **Information access:** separate known covariance, fitted covariance, and
   denoiser-derived covariance. Matheron/Kalman updates and covariance-aware
   guidance provide established mechanisms for these comparisons.
3. **Update equations:** record endpoint prediction, correction, uncertainty,
   source refresh, terminal handling and projection state persistence.
4. **Guarantees and evaluation:** identify the assumptions behind local Gaussian
   approximations, projection convergence and conditional-distribution statements.
5. **Cost:** charge model queries, derivatives, solves, references and projection
   work alongside measured feasibility and fidelity.

## Next literature checks before selecting an idea

Read the closest full algorithms for the mechanism selected in IDEAS, including
appendices and source-refresh/terminal conventions. Search their references,
forward citations, and alternate terminology (posterior sampling, Kalman guidance,
conditioning by kriging, variable-metric projections, operator splitting,
adaptive intervention, sequential Monte Carlo, and manifold sampling).

For each candidate record an explicit equation-level comparison: what information
is used, where the state is changed, how uncertainty/mode mass is represented,
what is proved, and actual cost. Keep an overlap table and a counterexample or
benchmark that distinguishes it. Record the sources and mechanism-level differences found in that search.

## Follow-up read: classical acceleration of two-plane splitting

For the user-requested failure/repair study, inspected Bauschke, Deutsch, Hundal
and Park (2003), [Definition 3.1 and its two-line finite-convergence discussion](https://cdn.blot.im/blog_ae8712159a464c2587bb10e2e0b396cc/folder/v-ba72a2a8/Files/papers/025.pdf),
and Pang (2014), [Algorithms 2.1/2.5 and Proposition 2.4](https://arxiv.org/pdf/1406.4012).
The selected two-sweep scalar extrapolation cancels the sole nontrivial normal
contraction eigenvalue for two hyperplanes; it is a classical special case. Pang remembers supporting constraints
and solves a small intersection problem.
FLOWER §3/Algorithm 1 was re-read: projecting an isotropically randomized endpoint
is algebraically its declared local affine conditioning step when projection is
exact. The repair study composes that local conditioning step with classical projection
acceleration. See [the analysis](../experiments/split-repair/analysis.md) for equations,
information access, failure predictions and numerical limits.

## CIFAR-10 follow-up, 2026-12-17

[Predict-Project-Renoise v3, §3.2 and Algorithm 2](https://arxiv.org/html/2601.21033v3)
uses a predictor followed by optimization over the noisy state through a
denoiser and same-time forward noising. The [CIFAR-10 pilot](../experiments/cifar-ppr/protocol.md)
uses an FM Euler predictor, one through-denoiser gradient update toward
a detached geometric target, then a fresh FM source at the same time.
The sweep budget counts family projections inside target construction.
The prior source refresh study did not implement this gradient step.
