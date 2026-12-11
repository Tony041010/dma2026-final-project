# Spec: Constraint Geometry and Steering for Frozen Flow Matching Models

Course-project prototype, the continuous-state counterpart of the earlier discrete grid spec. No novelty or advantage is assumed. The deliverable is an explanation of when and why inference-time constraint enforcement succeeds or fails, not a new state-of-the-art method.

## 1. Goal and questions

**Starting observation.** A flow matching (FM) model trained on unconstrained data does not satisfy a hard equality constraint that is supplied only at sampling time. The usual fixes (projection, guidance, per-step correction) can force feasibility, but may push samples off the learned data distribution. We measure that trade-off on problems where the exact constrained distribution is known.

**Main question.** For a frozen FM model and equality constraints supplied only at inference time, how do constraint satisfaction and distributional fidelity trade off, and which properties of the constraint geometry (number of constraints, angle between them, curvature, tightness) explain where each steering method fails?

**Secondary question.** Does alternating between per-constraint projections help, in the spirit of classical alternating projection, when projection onto the intersection is unavailable or inaccurate? This carries over the alternating idea from the discrete spec.

**Why residual size alone is not enough.** An equality constraint has probability zero under any density, so unconstrained samples never satisfy it exactly. Hitting a small residual is easy (a final projection does it). The informative question is what the samples look like once feasible, which is why the study is built around exact reference distributions.

**Hypotheses (to be confirmed or refuted).**

- **H1:** terminal projection distorts the constrained distribution, and the distortion grows with data correlation and with how far into the tail the constraint value lies.
- **H2:** per-step correction beats terminal projection on fidelity, but the gap depends on constraint curvature.
- **H3:** with two constraint families, a truncated number of alternating sweeps degrades fidelity as the angle between the constraints shrinks. For affine constraints a joint (stacked) projection is exact, so alternation can only help when the joint projection is unavailable or the sets are nonconvex.
- **H4:** the persistent-anchor idea (tangent motion from the model, normal motion toward the constraint) helps most when the constraint is nonlinear or when the model's tangent information matters.
- **H5:** a large part of the failure is steering geometry rather than model error. This is tested with an oracle (analytic) model on Gaussian-mixture data.

## 2. Setting

**Frozen model.** Linear path x\_t = (1 - t) x\_0 + t x\_1 with x\_0 from N(0, I) and x\_1 from the data. A small network v\_theta predicts the velocity. The endpoint estimate is D(x, t) = x + (1 - t) v\_theta(x, t), as used by PCFM and MAFM. One model per dataset, trained once and frozen. No inference-time parameter updates.

**Constraints.** Equality constraints C(x) = 0, supplied only to the sampler, grouped into families C\_1, ..., C\_k. Affine and quadratic families are used. Unlike the discrete spec, Jacobians of C may be used, and projection onto each single family must be available in closed form or by a small Newton solve. The residual norm is the checker.

**Target distribution.** The target is the data distribution conditioned on the constraint. For a zero-probability event this is defined as a tubular limit, which depends on the constraint function and its units (MAFM, appendix A.1, makes this point). We therefore fix the constraint function per experiment and take the analytic conditional of that exact function as the reference. We never compare against a reparametrized version of the same set.

## 3. Testbed ladder

Every level has an exact or near-exact reference, so diversity and fidelity are measurable and not a matter of opinion.

| Level | Data | Constraints | Reference | Knobs |
| --- | --- | --- | --- | --- |
| L1 | Uniform on S^2, plus a 2D Gaussian mixture | Plane z = c; a line through the mixture | Sphere-plane: uniform on the intersection circle. Line through a mixture: analytic 1D density | Plane offset c (tightness), number of modes |
| L2 | Gaussian or Gaussian mixture in R^d | k affine constraints Ax = b | Exact: componentwise Gaussian conditioning, mixture weights reweighted by the marginal density of Ax at b | d in {2, 8, 32, 64}, k in {1, 2, 4}, angle theta between two constraint normals, data correlation rho, tail distance of b |
| L2b | Gaussian mixture in low d | Quadratic constraint, such as a sphere around a point | Tubular conditional by rejection (d at most 4); approximate, report tube width sensitivity | Radius, curvature |
| L3 | 16x16 Gaussian random fields, optionally divergence-free via a stream function | Global mean, sensor values, optionally energy | Linear constraints: exact Gaussian conditioning. Energy: approximate | Sensor count, field smoothness |

Optional, only if time remains: a small PDE or conservation example. L3 stays solver-free by design.

## 4. Methods compared

All methods share the frozen checkpoint, the paired Gaussian sources, the step count, and a matched budget. Report NFE, projection calls, vector-Jacobian products, and wall time.

| ID | Method | Source and role |
| --- | --- | --- |
| M0 | Vanilla FM | Reference. Violates the constraint by construction. |
| M1 | FM plus terminal projection | Simplest baseline. |
| M2 | Gradient guidance on the constraint residual (stop-gradient and full-gradient variants) | DiffusionPDE-style guidance (Huang et al., NeurIPS 2024). |
| M3 | Per-step endpoint projection and reinterpolation with the fixed source | PCFM (Utkarsh et al., [arXiv 2506.04171](https://arxiv.org/abs/2506.04171)). |
| M4 | Extrapolate, correct, interpolate, with a configurable number of mixing rounds | ECI (Cheng et al., ICLR 2025). In MAFM's experiments the one-mix version is operator-equivalent to PCFM in several settings, so treat M3 and M4 as variants and report that equivalence check. |
| M5 | Alternating projection inside the sampler: replace the single projection in M3 with S sweeps over constraint families (sequential POCS, and Dykstra as a variant) | Our main variant (secondary question). Compared with a joint stacked projection. |
| M6 | Persistent-anchor sampler: model supplies tangent motion, a multiplier prescribes normal contraction of the residual | MAFM (Chen et al., [arXiv 2611.16677](https://arxiv.org/abs/2611.16677)). Optional, simplified implementation with an exact multiplier solve. |
| Oracle | Any of M1 to M6 with the analytic endpoint estimate D\*(x, t) = E\[x\_1 given x\_t\] instead of the network (Gaussian and mixture data only) | Separates steering error from learning error (H5). |

Context only, not implemented here: D-Flow ([arXiv 2402.14017](https://arxiv.org/abs/2402.14017)), chance-constrained FM ([arXiv 2509.25157](https://arxiv.org/abs/2509.25157)), PnP-Flow ([arXiv 2410.02423](https://arxiv.org/abs/2410.02423)), Lagrangian Dual Flows ([arXiv 2607.04513](https://arxiv.org/abs/2607.04513)). MAFM reports comparisons against these.

## 5. Sampler skeleton

For steps k = 0, ..., N - 1 with times t\_k:

1. Predict the endpoint d = D(x\_k, t\_k).
2. Steer: z = Steer(d, constraints). The Steer rule is the only thing that differs between M3, M4, M5 and M1 (M1 skips it until the end).
3. Reinterpolate with the fixed source: x\_{k+1} = (1 - t\_{k+1}) x\_0 + t\_{k+1} z.
4. After the last step, optionally apply a terminal projection. Report metrics both before and after it.

Steer rules:

- **Joint:** project d onto the intersection of all families (Gauss-Newton for nonlinear sets).
- **Alternating (M5):** z = d, then S sweeps of z = Pi\_i(z) over the families i, in fixed or randomized order. Dykstra adds correction terms so the limit is the nearest point of the intersection for convex sets.
- **Guidance (M2):** add the gradient of the residual energy to the velocity, with a clipped step.

Note what alternation can and cannot give. For affine constraints, classical von Neumann theory says alternating projection converges linearly at a rate set by the angle between the sets, and a joint stacked projection is exact anyway. For nonconvex sets there is no general convergence guarantee, and in the sampler the projected object (the endpoint estimate) changes every step. These are reasons to measure, not assume.

## 6. Metrics

- **Constraint:** mean and 99th-percentile residual norm, with the vanilla residual as the scale.
- **Fidelity to the exact conditional:** sliced Wasserstein distance and MMD against samples from the reference. For 1D conditionals, exact Wasserstein-1 and total variation by histogram. Energy distance as a second check.
- **Diversity and coverage:** mixture-mode weights versus exact weights, so a method that collapses onto one mode is visible; pairwise-distance distribution versus reference; fraction of reference support covered (sphere-plane: angular coverage of the circle, radius error).
- **Off-support distance:** distance to the known data support (radius deviation for the sphere, residual of the generating structure for fields).
- **Memorization:** nearest-training-sample distance for generated samples.
- **Trajectories:** residual versus t, and off-support distance versus t, to show where in sampling the damage occurs.
- **Cost:** NFE, projection calls, VJPs, wall time.

Always report sample counts, number of training seeds, and confidence intervals. Distribution metrics against an approximate reference (L2b, energy-constrained L3) are labeled approximate.

## 7. Experiments

| ID | Setup | What it tests |
| --- | --- | --- |
| E1 | Sphere-plane sweep over c | Sanity check, and H1 on a nonlinear support. Terminal projection should produce an uneven distribution on the circle; check this. |
| E2 | Correlated Gaussian, one affine constraint, sweep rho and tail distance | H1: projection differs analytically from conditioning when the data are correlated. Measure how large the gap is, and how much per-step methods close it. |
| E3 | Two affine constraints, sweep the angle (90, 45, 15, 5 degrees) and sweeps S | H3: joint versus alternating, and the cost of truncation. |
| E4 | Quadratic constraint on a mixture | H2 and H4: curvature and mode coverage. |
| E5 | Oracle versus learned model on E2 to E4 | H5: how much of each failure is steering geometry and how much is model error. |
| E6 (optional) | L3 fields with mean, sensor and energy constraints | Whether conclusions from the toys hold in higher dimension. |

Report negative and mixed outcomes. If per-step correction or alternation does not beat terminal projection on a rung, say so and explain with the trajectory plots.

## 8. Training and compute

Small MLP velocity network (width about 128, depth 3 to 4), linear path, Gaussian source, 10^5 training samples per dataset, 3 training seeds. Evaluate with 10^4 generated samples per method and 100 steps unless a sweep varies it. Everything runs on a CPU or a single small GPU in minutes per dataset. L3 uses a small U-Net or MLP on 16x16 inputs.

## 9. Scope and limitations

- Toy and synthetic data only. Conclusions about real scientific data are out of scope.
- Reference distributions assume an explicit constraint function; the tubular definition of the conditional depends on that choice.
- M6 is a simplified implementation, not a reproduction of every MAFM component, and the comparison with its paper's results is not claimed.
- No guarantee of convergence for alternation on nonconvex sets or inside a sampler whose projected object changes each step.
- Related work already covers inference-time constrained FM, so no first-ever claim is justified. The contribution is a controlled study with exact references, which MAFM lists as a separate open problem (matching a specific probability law on the feasible intersection).

## 10. First-try milestone

1. L1 (sphere-plane) and L2 (Gaussian with one and two affine constraints).
2. Methods M0, M1, M3, M5, and the oracle.
3. Plots: fidelity versus tail distance (E2), fidelity versus angle and sweeps (E3), per-step residual and off-support distance (E1).
4. Then, in order if time remains: M2, M6, L2b, L3.

This is a complete course project even if only the first three items are done.

## 11. Related work: what we borrow

1. **Flow matching** (Lipman et al., [arXiv 2210.02747](https://arxiv.org/abs/2210.02747)): the path and velocity model.
2. **PCFM** ([arXiv 2506.04171](https://arxiv.org/abs/2506.04171)): zero-shot enforcement by projecting intermediate flow states onto the constraint manifold. Basis for M3.
3. **ECI** (Cheng et al., ICLR 2025, gradient-free generation for hard-constrained systems): alternates endpoint extrapolation, physical correction, and interpolation. Basis for M4.
4. **DiffusionPDE** (Huang et al., NeurIPS 2024): residual-gradient guidance. Basis for M2.
5. **MAFM** ([arXiv 2611.16677](https://arxiv.org/abs/2611.16677)): persistent anchor with tangent and normal motion, plus the data-support versus constraint-set framing, the support-versus-constraint evaluation idea, and a sphere-plane benchmark. Basis for M6 and for the fidelity-versus-feasibility view.
6. **Classical alternating projection** (von Neumann, POCS, Dykstra): motivates M5 and the angle sweep.
7. **Discrete spec (earlier project).** The count-conditioned dynamic program there is an exact conditional for one constraint family, the discrete analogue of the analytic Gaussian conditionals here. The grid study can remain as an optional appendix experiment.

## 12. Acceptance checklist

Before presenting any result:

- Analytic conditional of the Gaussian and mixture references matches a brute-force or Monte Carlo estimate on small cases.
- Each projector is feasible and idempotent; the joint projector and the sequential projector agree in the limit for intersecting affine sets.
- The oracle endpoint D\* equals the conditional mean of x\_1 given x\_t, checked numerically.
- M3 reduces to terminal-projection behavior at one step, and the M6 special case with no model tracking and full normal replacement reproduces the M3 update for affine constraints (stated in the MAFM paper, appendix A.5); check it numerically.
- End-to-end training, checkpointing, and sampling run reproducibly.
- Save seeds, software versions, full configuration, checkpoint and dataset hashes, and per-step traces. The report separates completed tests, findings, limitations, and next steps.
