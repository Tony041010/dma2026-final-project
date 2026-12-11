# Related work and novelty boundaries

[Documentation map](../README.md)

Primary-source reconnaissance checked on 2026-12-11. This targeted map records
mechanisms and reading depth. The
read-depth column separates sections inspected from abstract/metadata checks.
Before coding a named method, read its full algorithm, conventions, and any
relevant official implementation. Use exact version identifiers in run records.

## Closest mechanisms

| Work / primary source | Relevant mechanism or overlap | Read depth / consequence |
|---|---|---|
| [Flow Matching for Generative Modeling, Lipman et al., 2210.02747](https://arxiv.org/abs/2210.02747) | Probability-path velocity regression and ODE sampling | Abstract/metadata checked; base probability-path formulation |
| [Gradient-Free Generation for Hard-Constrained Systems (ECI), Cheng et al., 2412.01786v2, ICLR 2025](https://arxiv.org/abs/2412.01786v2) | Endpoint extrapolation, correction, interpolation | Abstract and paper introduction inspected; inspect mixing/source details before implementation |
| [Physics-Constrained Flow Matching (PCFM), Utkarsh et al., 2506.04171v2](https://arxiv.org/html/2506.04171v2) | Shooting, constraint correction, OT-style reverse interpolation, relaxed correction, terminal handling | Method §3.3 inspected; our M3 uses a one-pass projected endpoint |
| [Manifold Attracting Flow Matching (MAFM), Chen et al., 2611.16677v1](https://arxiv.org/html/2611.16677v1) | Persistent anchor, tangent/normal dynamics; sphere–plane and feasibility/support diagnostics | Method overview, target-measure appendix A.1, experiment protocol, limitations inspected; sphere benchmark and broad framing already overlap |
| [MintFlow: Minimal Trajectory Intervention for Constrained Flow Matching, 2610.02260v1](https://arxiv.org/html/2610.02260v1) | Minimal intermediate intervention, adjoint correction, adaptive timing; conditional distribution metrics | Abstract, contents, conditional-reference protocol D.3 inspected; especially close to an adaptive-intervention/fidelity story |
| [On the Guidance of Flow Matching, Feng et al., 2502.02150v3](https://arxiv.org/abs/2502.02150v3) | Guidance for energy-reweighted laws; covariance-aware local approximations | Abstract and covariance-guidance equations/appendix inspected; covariance-preconditioned guidance is established |
| [Spanning Diffusion and Flow-based Posterior Sampling via Exact Gaussian Conditioning (beta-Flow), Deveney et al., 2610.13812v1](https://arxiv.org/html/2610.13812v1) | Gaussian/Kalman conditioning steps, trajectory correlation/prior choices | Abstract and method framing inspected; a local Gaussian conditioning step does not automatically establish exact global non-Gaussian conditioning |
| [FLOWER: A Flow-Matching Solver for Inverse Problems, Pourya et al., 2509.26287v2](https://arxiv.org/html/2509.26287v2) | Endpoint mean, local Gaussian measurement refinement/uncertainty, fresh-noise time progression | Method §3/equations 10–20 and known-posterior mixture protocol inspected; F0 uses the affine noiseless limit documented in the first-check protocol |
| [HardFlow: Hard-Constrained Sampling for Flow-Matching Models via Trajectory Optimization, Li et al., 2511.08425v3](https://arxiv.org/html/2511.08425v3) | Terminal constraint enforcement through trajectory optimization | Abstract/introduction and problem formulation inspected; deferred trajectory-optimization comparator |
| [D-Flow SGLD, Parikh et al., 2602.21469v1](https://arxiv.org/html/2602.21469v1) | Posterior inference over source noise while keeping transport frozen | Abstract and source-space framing inspected; deferred MCMC comparator, with explicit likelihood/noise and mixing costs required |
| [D-Flow: Differentiating through Flows for Controlled Generation, 2402.14017v2](https://arxiv.org/abs/2402.14017v2) | Differentiation through a flow for controlled generation | Metadata checked; inspect full algorithm before claiming trajectory optimization is new |
| [PnP-Flow, Martin et al., 2410.02423v3](https://arxiv.org/abs/2410.02423v3) | Plug-and-play restoration with a frozen flow prior | Metadata checked; inspect full algorithm before implementing this nearby baseline |
| [Constrained Flow Matching via Lagrangian Dual Flows, Kurtz and Davydov, 2607.04513v2](https://arxiv.org/abs/2607.04513v2) | Dual-flow approach to constraint enforcement | Metadata checked; read full method before proposing a multiplier/dual-update mechanism |
| [Chance-constrained Flow Matching for High-Fidelity Constraint-aware Generation, Liang et al., 2509.25157v2](https://arxiv.org/abs/2509.25157v2) | Chance-constrained generation | Metadata checked; read full method and distinguish chance constraints from exact conditioning |
| [DiffusionPDE, Huang et al., 2406.17763](https://arxiv.org/abs/2406.17763) | Generative PDE inference under partial observations | Abstract/metadata checked; guidance context |

The arXiv identifiers record the versions inspected. Conference/preprint status should be checked again
before preparing a final bibliography; cite the arXiv version when uncertain.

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

## Minimal first-check selection

The main rows are M0, M1, M3-base and F0 FLOWER-noiseless-affine. R0/R1 provide
analytic correctness controls and M3-unsteered is a targeted diagnostic. M5 is
only for the second, two-family check. The table supplies context for selecting further comparisons. See [PILOT](../archive/PILOT.md).

FLOWER includes a known-posterior Gaussian-mixture protocol. Compare any future
mixture experiment at the level of update equations, target weights and information access.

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
