# Next experiment: 4D fixed-intersection angle study

Agreed with the user on 2026-12-11, after the first Gaussian study.
**Status: executed after the user requested it in the next session.**
The original pre-execution plan is preserved below. Final settings and results
are in [the completed study](../experiments/4d-angle-study/README.md) and docs/development/DECISIONS.md.
Statements below about outstanding work describe the state when this plan was logged.

## Question

Do finite alternating per-family corrections inside endpoint reinterpolation
change conditional fidelity through subsequent model queries, beyond their
known angle-dependent feasibility convergence? Compare them against joint
projection and the existing baselines at actual measured cost.

M5 is our candidate experimental variant. Alternating projection itself is
established; no novel method or advantage is claimed. Adaptive candidates in
IDEAS remain unselected.

## Fixed target and varying representation

Use a 4D Gaussian with a declared SPD covariance correlating constrained and
free coordinates. Canonical constraints are x1=b1 and x2=b2, leaving two free
dimensions. Follow spec §3.2 and REFERENCE_MATH §4:

```text
a1 = e1,                        rhs1 = b1
a2 = cos(theta)e1+sin(theta)e2,  rhs2 = cos(theta)b1+sin(theta)b2
```

Use angles 90, 45, 15, 5 degrees. The feasible intersection and true conditional
must stay fixed across angles. Zero degrees is rank-deficient and excluded.
Report supplied residual, canonical residual, and distance to the intersection;
a small supplied residual at a small angle is not sufficient evidence of accuracy.

Exact covariance, target offsets, seeds, tolerances, time grid and confirmation
sample sizes still need to be recorded before evaluation. A covariance pairing
(1,3) and (2,4), plus an independence control, is the existing proposed family;
do not silently treat these unfinalized details as frozen benchmark settings.

## Comparison

| ID | Role |
|---|---|
| M0 | Ordinary FM ODE integration |
| M1 | Joint terminal projection of those exact completed M0 outputs |
| M3-base | Per-step joint endpoint projection and fixed-source reinterpolation |
| M5 | Same M3 loop, replacing joint projection with alternating per-family sweeps |
| F0 | FLOWER-noiseless-affine, gamma=1, tangent uncertainty and refreshed source |
| R0/R1 | True analytic conditional and privileged exact Gaussian correction |

M5 uses 1, 2, 4, or 8 complete sweeps per endpoint query, with a declared family
order. A small exact joint solve remains available as a baseline. Preserve the
M3 identity diagnostic for attribution; it need not become another full sweep.
Do not expand to Dykstra, extra paper methods, or new adaptive rules by default.

## Execution next session

1. Generalize the current experiment/metrics/plots to four ambient and two free
   dimensions. Add M5 and explicit per-family/sweep accounting. The current
   2D-specific runner, metrics, and training path need adaptation; no 4D CLI is
   claimed to exist yet.
2. Test fixed target/reference invariance across angle, rank/conditioning, exact
   projector properties, and convergence of truncated split projections. A finite
   sweep need not be feasible or idempotent.
3. Test the fixed-endpoint affine identity: splitting preserves tangent coordinates
   and a final joint projection erases terminal split differences. Iterative
   model feedback is the distinct mechanism to investigate.
4. Start with a tiny CPU analytic-oracle screen. Reuse saved initial sources and
   independent references across compatible methods/angles; seed F0 streams
   explicitly. Check integration and solve refinement before interpreting effects.
5. If the oracle results justify learning, train one new unconditional 4D FM and
   freeze one checkpoint across all angles/methods. The existing 2D checkpoint
   cannot be reused. Select by validation, not steering performance.
6. Confirm selected observations on fresh held-out sources/references; retain
   negative results, failed solves, nonfinite outputs and pre/post correction.

## Evidence to return

Report feasibility, support consistency where meaningful, free-coordinate
means/covariance and sample-based fidelity to the true conditional, ambient
error, reference noise floors, paired uncertainty, and actual cost. Generalize
metrics to both coordinates of the two-dimensional tangent law. Charge calls/examples, per-family projections, sweeps, solves,
terminal correction, reference construction and sequential wall time.

Show fidelity/feasibility versus angle and sweep budget, plus paired plots.
Any common terminal joint correction must be separately labeled and charged;
it must not conceal M5's uncorrected residuals. Keep raw data in fresh ignored
local/ run directories and curate compact evidence under docs/experiments/.

The existing 2D held-out pools have been read. They are historical evidence,
not fresh held-out data for tuning or confirmation of the next study.
