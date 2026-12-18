# Decisions and historical evolution

## 2026-12-11: independent continuous-state project

**Selected:** create a new project folder inside the existing workspace, with its
own spec and agent instructions. The current work is documentation/bootstrap.
The discrete code/results remain intact outside it. The new folder can be moved
into a separate repository without importing its parent or carrying checkpoints.
The user currently has no GPU. Start with analytic references/oracles and CPU
pilots; a full benchmark, new model, or novel algorithm is not yet authorized by
the bootstrap task.

## Why the project changed

### V1: discrete alternating constraint release

Question: can protecting count, releasing it to seek connectivity, then protecting
connectivity outperform permanently protecting count? The independent binary-grid
implementation really alternated and respected protected supports. Small pilots
showed no consistent advantage over fixed-count guidance. Uniform proposals were
weak controls; fitted local priors and direct source rejection were stronger.

### V2: discrete constraint-family study

The question expanded to local patterns, additive count, connectivity, and their
intersection. A CPU screen made the framing informative but exposed confounds:
operator strength (exact DP versus rejection), unequal compute at equal rounds,
constraint–prior incompatibility, and sparse conditional reference pools. Local
forbidden-pattern successes could be nearly empty, so validity alone was a poor
proxy for preserving a useful distribution.

Historical numbers and budget caveats are retained in
[history/discrete-lessons.md](../archive/history/discrete-lessons.md). They motivate this
project but do not validate any continuous-state algorithm.

### V3: continuous geometry with known conditional distributions

Choose a target whose conditional law is analytic, so feasibility can be separated
from distributional correctness. Gaussian/mixture unconditional FM oracles allow
learning error to be separated from sampler and integration effects. Continuous
Jacobians and projections are explicitly allowed. Alternation is evaluated as a mechanism ablation.

## Refinements to the original continuous draft

- Lead with the correlated-Gaussian conditional counterexample; include the known
  covariance-aware Gaussian correction as a required control.
- Correct sphere–plane: plane projection loses radial support, but uniform sphere
  symmetry preserves azimuth. It does not necessarily create angular bias.
- Use two affine constraints in dimension at least 4, with a fixed intersection
  as normals rotate. Report canonical residuals to avoid scaling artifacts.
- Separate ordinary ODE FM, its terminal projection, and fixed-source endpoint
  reinterpolation. Include identity correction to isolate the sampler change.
- Distinguish true-data references, unconditional oracles, privileged conditional
  sampling controls, learned-model targets, and approximate tube references.
- Treat nonlinear solve feasibility and nearest-point optimality separately.
- Add the affine terminal split/joint identity as a diagnostic: finite Euclidean
  split corrections of one endpoint change only normal coordinates; final joint
  projection erases their difference. Iterative model feedback is a separate effect.
- Add close literature: MintFlow, covariance-aware guidance, beta-Flow, classical
  Gaussian sampling corrections, and projection theory. None is a required full
  reproduction merely because it is cited.
- Keep CPU staging and a complete explanatory poster independent of new-method
  success. IDEAS records hypotheses for later selection.

## 2026-12-11: reduce the first check and add a published comparator

The user requested only essential first-version checks and asked that a missing
important baseline actually be added. Selected main output rows: M0 raw ODE,
M1 terminal projection, M3-base simple per-step correction, F0 FLOWER. R0/R1 are
analytic controls; identity M3-unsteered is a targeted
attribution diagnostic. M5 alternation moves to the second, 4D angle check.

PILOT fixes the first scope: 2D Gaussian, four rho/b combinations, 512 initial
sources, 32 steps and a refinement spot check; no training. FLOWER is included
with its declared noiseless affine limit and uncertainty/fresh-source conventions.
HardFlow and D-Flow SGLD are added to the source map but deferred, alongside
beta-Flow and the other wider comparisons. No code or experiment was run for
this selection. The original continuous draft remains unchanged.

## 2026-12-11: implement code, defer experiment execution for review

The user authorized the approved first-check code and a usable README. Research
experiments wait for their code review. Implemented only Gaussian references,
analytic unconditional FM, M0/M1/M3-base/F0 and the targeted identity diagnostic;
mixture, M5, and training code remain deferred. F0 uses the exact declared affine
zero-noise local step, gamma=1, and separate refreshed random streams.

Use simple NumPy functions and an editable src package. The CLI sets thread
environment variables before importing NumPy. TOML is parsed by Python 3.11+.
Use standard-library unittest instead of adding pytest as a required dependency;
the sandbox had NumPy/Matplotlib but no pytest or dependency-download access.
This keeps the first package independently installable with the available stack.
Matplotlib >=3.6 suffices for all plots. No parent package or checkpoints are used.

Evaluation uses empirical 1D W1, empirical energy distance, fixed four-direction
ambient sliced W1, conditional moments, matched-size reference floors, and paired
percentile intervals with fixed reference/F0 paths. No metric kernel is tuned.
M1 reports incremental and total cost including shared M0. Post-terminal correction
is a separate charged diagnostic. Stored-array bytes describe saved artifacts. All run settings and limitations are retained in artifacts.

## Open decisions

Exact code API, training budget/architecture, metric kernels and tolerances,
confirmation sample sizes, and which single candidate (if any) to pursue remain
open. Follow the staged spec; resolve routine engineering choices autonomously
when implementation is requested. Record material changes and evidence here.

## 2026-12-11: authorize initial oracle-to-learned experiment flow

The user requested training and the complete initial experiment flow with
quantitative and qualitative results. The prior review gate is satisfied. Run
the four-setting oracle pilot, then train one unconditional 64x64 SiLU velocity
MLP on rho=0.9 with ordinary independent-path velocity regression, batch=128,
Adam lr=0.001, one seed, initially 2,000 updates. Save all training attempts.
Select checkpoints only by independent validation velocity-regression MSE.
Before reading steering/held-out results, assess oracle-excess validation MSE
and independent unconditional generation. If needed, extend training budget in
a new recorded run using validation only; no per-target/method training.

Freeze a single selected checkpoint for all final methods and targets. Use
paired oracle/learned evaluation configs with rho=0.9, b={0,2}, and separate
held-out confirmation sources (seed 20261311, 2,000 samples, 10,000 references,
64 steps plus 128 at b=2). These settings are fixed before held-out evaluation.
Keep the original four-setting 32-step oracle pilot and all failures/refinement
results. Confirmation uses the declared true-data conditional. Initial outputs are an exploratory single-training-seed study.

PyTorch is an optional dependency. This sandbox reuses only locally installed
third-party CPU PyTorch/dependency distributions through the ignored environment;
no parent project package/checkpoint is imported. Inference uses float64 sampler
states/projection and explicitly labeled float32 MLP computation. Counters now
separate learned model calls/examples from analytic oracle solves.

Validation-only budget extension: the 2,000-update run selected update 2000,
with oracle-excess MSE 0.03819 and unconditional validation variances
0.9042/0.8642. Its optimization loop took 1.027 seconds, so the selected next
training budget is 10,000 updates (same architecture, seed, optimizer, and data
stream; new run directory). This decision was made before learned steering or
held-out evaluation. Retain the initial run as a training pilot.

The 10,000-update run selected update 8000 by minimum validation regression
MSE (1.34108). Its oracle-excess diagnostic is 0.01486; generation-validation
coordinate W1 values are 0.02539/0.01696 and no outputs are nonfinite. Freeze
checkpoint SHA256 df8826270291771b842bca65356cfaee48e395882ef036ab42eb3356f14c8689
for all learned comparisons, before evaluating learned steering or held-out data.
Do not retrain or choose a checkpoint from steering performance.

## 2026-12-11: select the next 4D/M5 study, defer execution

After reviewing initial results, the user agreed that next work is the 4D
fixed-intersection study with two constraint families, M5 alternating sweeps,
and M0/M1/M3-base/F0 plus R0/R1 controls. Angles are 90/45/15/5 degrees and
sweep counts 1/2/4/8. Start with analytic unconditional oracles, then one new
frozen 4D learned FM if justified. The intersection and conditional target
remain fixed across angles.

The user explicitly asked to log the plan for next time. This update is
documentation only; no M5 implementation or 4D experiments are started now.
Details and remaining design choices are in experiments/next-4d-angle-plan.md.

## 2026-12-11: execute the selected 4D study

The user requested execution of the logged next step. Use the proposed paired
covariance Sigma=[[I,rho I],[rho I,I]], rho={0,0.9}, canonical target (2,2),
angles {90,45,15,5} degrees, ordered families first then second, and complete
sweeps {1,2,4,8}. The target free law at rho=.9 is N((1.8,1.8),.19 I).
The supplied residual tube is Euclidean with zero-width limit; constant row
changes preserve this limiting conditional. Canonical residual/distance determine
geometric feasibility; both supplied and canonical results are retained.

Before evaluation, freeze an oracle screen with 256 sources, 2,000 references,
32 uniform steps, float64 CPU, batch=128, threads=1, seed=20261401. Refine
only rho=.9, theta=5 at 16/64/128 steps. Sweep counters count population sweeps;
family projection calls/examples/solves are separately charged. Each family uses
the existing stable solve, with no damping or iterative solve tolerance; terminal
feasibility tolerance is 1e-10. A terminal joint correction is diagnostic only.
Metrics use 16 equally spaced tangent directions and 16 ambient coordinate/pair
directions, sliced W1 and sliced energy, full free covariance, and reference
noise floors. No kernel or schedule tuning is selected. Add exact privileged
Gaussian population recurrences and linear normal-to-tangent feedback diagnostics.

If feedback is visible with the oracle and controls pass, run one 4D learned
setting: same width-64/depth-2 architecture, 10,000 updates, batch=128, lr=.001,
seed=20261420, minimum independent validation MSE selection. Inspect validation
and unconditional generation before freezing. No checkpoint is chosen from
steering. Confirmation (fixed before reading its data) uses 2,000 sources,
10,000 references, 64 steps, seed=20261511, angles/sweeps unchanged, bootstrap=64,
and 128-step refinement at theta=5. Oracle confirmation includes rho=0 as well
as .9; learned confirmation only rho=.9. Reuse exact source/reference/F0 arrays
across compatible oracle/learned/angle runs. Hold-out is read once after checkpoint
freeze. This is a single-training-seed mechanism study.

The oracle screen completed in
`local/runs/20261211T114402790652Z-angles-oracle-5cfa0722`. Its .9/5-degree
M5-S8 free sliced W1 is 1.3083 versus M3-base .5117, with normal distance 1.6661;
terminal correction preserves the free discrepancy. Independent-coordinate
free outputs coincide for all split budgets. The fixed-endpoint terminal identity
holds to 1.2e-14. This justifies checking whether the mechanism survives learning.
The screen used rho-list indices in its role seeds; the final runner uses a stable
rho token round((rho+1)*1e8) so a learned single-rho run exactly shares references
and F0 paths with its paired oracle two-rho run. Screen data are retained as the preliminary experiment record.

The 4D training run `local/runs/20261211T114827936681Z-train-a93d152d` selected
update 9800 from 10,000 solely by validation velocity MSE 1.367996. Oracle-excess
MSE is .012014; unconditional coordinate W1 is .0588/.0408/.0387/.0507, with no
nonfinite outputs. Variances .8699/.9139/.9161/.8578 show model/integration error;
this model is adequate for an explicitly approximate mechanism check, not an
exact learned conditional or a broad ranking. Freeze checkpoint SHA256
bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15 before
confirmation. Do not extend training based on steering. Training consumed
1,280,000 examples and 5.1116 seconds of optimization, excluding startup.

The old ignored environment's third-party symlinks pointed into a missing /tmp
installation. Network installation was unavailable; restore only PyTorch CPU
2.15.0 and its third-party dependencies from the local pip wheel cache. No parent
package or checkpoints are used. Tiny train/reload/inference tests pass for both
dimensions. The one-update local/test diagnostic is plumbing, not another research
training candidate. Runtime startup includes substantial filesystem/import overhead
and is excluded from optimization and sampler timing as declared.


Final confirmation completed: nine oracle and five learned cases, all finite and
no solve failures. At .9/5 degrees/64 steps, learned M5-S8 free sliced W1=1.18231
versus M3=.51874 (paired excess interval [.64155,.69421]); post joint projection
fixes feasibility and preserves that free discrepancy. Oracle M5-S8=1.47485 versus
M3=.67350. M5 matches joint at 90 degrees and has no extra free effect under rho=0.
The selected deliverable is complete with a negative result, full costs, paired
figures, exact populations and 36 passing tests without skips. The selected
Gaussian study is complete.

A final metadata audit found config seed-rule prose incorrectly included bootstrap
in the rho-token SeedSequence rule. In fact bootstrap uses seed+6 directly, sharing
index resamplings across cases. The references/F0 streams and their paired arrays
are correct. New metadata-errata.json files retain this correction alongside the
untouched original runs, and future runner metadata describes the rule accurately.
No results or weights were changed. The confirmation pools are now read and are
not fresh test data for future tuning.

## 2026-12-11: diagnose and improve finite splitting

The user requested failure analysis and improvement. Select one geometric repair:
two full ordered hyperplane sweeps F(d), F(F(d)), then extrapolate with known
contraction cos²(theta). For two independent affine hyperplanes this is exactly
the joint Euclidean projector in exact arithmetic. Classical acceleration. Access is constraint normals/rhs only, with setup and four family
projections charged; no true covariance, canonical-coordinate overwrite, joint
projection, VJP or model query is hidden inside the candidate. Guard numerically
parallel normals.

Separate geometric repair from the fixed-source sampler's own conditional bias.
Test the same correction in M3 and in the existing FLOWER-noiseless-affine F0
uncertainty/fresh-source loop. Applying an exact affine projector to d+nu eta is
algebraically identical to projecting the mean and adding tangent noise. Finite
split8 here uses approximate local conditioning.
Compare M0/M1/M3, fixed eight sweeps, simple residual-adaptive sweeps capped at
256, accelerated two sweeps, F0 and its split8/accelerated variants. The adaptive
stopping bound is ||normalized residual||/sigma_min(normalized A), derived from
constraint geometry; count residual work and every cap exhaustion.
No feedback-aware adaptive novelty rule or mixture is selected.

Before evaluation, freeze validation seed=20261601, n=128, references=1000,
steps=32, rho={0,.5,.9}, offset=(1,-1), angles={45,5}, float64 CPU, one thread.
Fresh confirmation seed=20261611, n=2000, references=10000, steps=64,
rho={0,.9}, offset=(2,2), angles={90,45,15,5}, 64 paired bootstrap repeats.
Tolerance=1e-10, batch=128. Reuse the already frozen 4D checkpoint at rho=.9;
no training or checkpoint reselection. Confirm only after numerical/validation
controls pass. Old read confirmation pools are historical, not reused as fresh.
Retain pre/post samples, full tangent covariance, reference floors, costs, failures,
paired plots and method-equivalence errors. No superiority to cheap joint projection
or global exact-conditional guarantee is assumed.

The six-case independent validation screen completed at
`local/runs/20261211T121333176393Z-split-repair-a1475834`. Across rho=0/.5/.9,
offset=(1,-1) and angles45/5, accelerated outputs match joint M3/F0 to 3.9e-14,
are feasible, and retain all attempts. At rho=.9/5 degrees, M5-S8 sliced W1=1.0765,
accelerated M3=.4963 and accelerated F0=.1270. The 256-sweep adaptive baseline
exhausts its cap at 5 degrees, a retained budget failure; its converged limit is
verified on a fixed endpoint with 4096 sweeps. Proceed with the already frozen
confirmation protocol and existing checkpoint; no settings selected from old or
new confirmation scores. The two-sweep formula is exactly the two-normal-plane
special case of classical accelerated MAP after the initial sweep. The paper's affine-normal translation gives coefficient
1/(1-cos²theta); the candidate computes the stable sin²theta denominator directly.

Before confirmation, bound uncertainty computation to the prespecified difficult
rho=.9/5-degree case for each velocity source: 64 paired bootstrap repeats against
M5-S8. All other angle/covariance rows retain point metrics without intervals.
This avoids a full confidence-interval sweep; it changes no sampler, data or model
setting and was selected before confirmation began.


Repair confirmation completed twelve cases at
`local/runs/20261211T121526455721Z-split-repair-5c95f77a`, all finite and no solve
failures. At .9/5 degrees/64 steps, learned M5-S8=1.19403, accelerated M3=.52105,
accelerated F0=.05787 free sliced W1; both accelerated variants are feasible and
match joint counterparts to ~1.1e-13. Relative to fixed M5-S8, paired intervals
are [-.69870,-.63518] and [-1.16803,-1.09478]. Acceleration uses one quarter of
fixed eight-sweep family solves, but joint projection remains cheaper. The
256-sweep adaptive baseline retains all 128,000 endpoint cap exhaustions at 5 degrees;
a separate 4096-sweep fixed-input test verifies convergence. Report and derivation
are in experiments/split-repair. Software validation: 42 passing tests without skips.
The selected repair study is complete.
Validation reference setup metadata counted the canonical object only; an errata
file adds the three other Affine SVD/setup solves actually performed by its helper.
Confirmation counts all four. No outputs, sampler costs or conclusions changed.


## Documentation organization and style

The user requested a clear hierarchy and direct writing. docs/README.md is the
navigation hub and docs/PROJECT_REPORT.md is the main account. Experiment evidence
stays in docs/experiments; mathematical/literature references are in docs/research;
operating and development guides are in docs/development; completed protocols,
plans and chronology are in docs/archive. The original historical drafts remain
archived. References and the provenance documentation path follow the new layout.

State method definitions and observed results directly. Remove repeated defensive
comparisons and consolidate measured limitations in each report's scope section.
This edit reorganizes documentation and preserves the recorded experiment data.


## 2026-12-11: clarify the core task and add the exploration reading roadmap

The user requested a clearer core task and related papers for continued exploration.
Specification §1.1 now states inference-time conditional sampling with a frozen FM,
multiple equality families, and separate feasibility/fidelity/cost criteria. §1.2
records the completed Gaussian studies and the proposed exploration candidates.
Appendix A supplies a six-paper reading sequence and artifacts for experiment
proposals. The related-work guide supplies algorithm locations and concrete
connections to the M3/M5/F0 evidence.

Verified primary sources for ECI, PCFM, FLOWER, MAFM, MintFlow and guidance theory;
conference entries identify ECI (ICLR 2025), PCFM (NeurIPS 2025), FLOWER (ICLR 2026)
and Feng et al. (ICML 2025). MAFM and MintFlow use the inspected 2026 arXiv versions.
Added Fält/Giselsson's generalized alternating-projection rate/angle-estimation
paper as a source for larger affine families. The reading record distinguishes
inspected algorithm sections from follow-up derivations. This documentation task
selects reading and proposal preparation; experimental selection remains in the
bounded-protocol workflow.

## 2026-12-14 — separate endpoint uncertainty and source refresh

User-selected 2 × 2 × 3 factorial. Cross local endpoint perturbation on/off
with fresh/fixed interpolation noise for joint, split8 and accelerated projection.
Use the existing affine FM correction. PPR v3 §3.2 Algorithm 2 motivates a
secondary check at 5 degrees, rho=.9 with fresh source and both choices of
uncertainty. Use 32 steps with one extra correction at each current time before
advancing (64 model evaluations), plus 32 ordinary steps to separate grid
changes. These FM updates project endpoints directly. No gradient through the
denoiser and no claim of full PPR reproduction.

Freeze protocol before running. Use the repair settings on independent pools:
validation seed 20261701, oracle only, offset (1,-1), 32 steps, n=128,
1,000 references, rho=0/.5/.9, 45 and 5 degrees. Confirmation seed 20261711,
offset (2,2), 64 steps, n=2,000, 10,000 references, rho=0/.9 oracle and .9
learned, angles 90/45/15/5. Use CPU, one thread, 128 batch, tolerance 1e-10.
Primary comparison at .9/5 degrees: paired change in free sliced W1 when
refreshing with and without uncertainty. Use 256 paired percentile resamples
conditional on fixed references for each velocity source. Retain pre/post
metrics and all failures. No tuning or seed selection. Original ignored 4D
checkpoint absent from clone. Train once with configs/train_gaussian4d.toml,
select by validation MSE and freeze before confirmation. Compare within this run.

Frozen before steering: validation selected 9800, validation MSE 1.367996,
oracle excess .012014, unconditional coordinate W1 .05881/.04078/.03869/.05073,
zero nonfinite. Checkpoint SHA256 bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15
matches the 2026-12-11 checkpoint byte for byte. Use this one model for every
learned comparison.

Pre-confirmation checks passed: 46 tests, six validation cases with no nonfinite
outputs or solve failures. Accelerated and joint agree to 4e-14. No changes to
the frozen study settings.

Confirmation completed for all 12 cases without nonfinite outputs or failed
solves. At rho=.9 and 5 degrees the frozen joint sampler scored .51397, .53927,
.14487 and .07560 in fixed, endpoint-only, refresh-only and both order. Eight
sweeps still gave .76049 with both noises. The 32x2 repeat scored .07754 for
joint with both noises, close to .07560 for 64x1. Keep both comparisons and
their costs in the [study report](../experiments/renoise/README.md). This
confirmation pool has now been inspected.

## 2026-12-14 — angular scan and minimum sweep budgets

Freeze before inspecting results. Compare joint and eight literal ordered sweeps
at every multiple of 5 degrees from 5 to 90. Run both fixed M3/M5 and the two-noise
F0 pair with the same 4D rho=.9 checkpoint, 64 steps, x1=x2=2, 2,000 samples and
10,000 references per pool. Use three new independent paired pools (20261810,
20261820, 20261830) and single-threaded CPU kernels. Use a full population batch.
Report error to the true reference and the direct paired free-coordinate sample
law distance separately. Define close as direct sliced W1 <= .01 in every pool,
and also report the first grid point satisfying that plus 100% canonical and
supplied feasibility at 1e-10 before terminal repair. Use 10,20,... at every
angle through strict success, including angles already close at eight. Evaluate
the exact finite ordered map by powering its 2D matrix at each budget, and run
the entire sampler anew. Use literal sweeps for the baseline timing comparison.
Grid jobs may run concurrently, so exclude their wall times from speed comparisons.

All 18 angles completed for both samplers. At eight sweeps the 0.01 free-law
criterion first passed at 35° and strict feasibility first passed at 80°.
The common 5° thresholds were 300 sweeps for F0, 310 for fixed source and
2,710 for strict feasibility in both. The centered recurrence verified each
boundary and predecessor across all pools. Secondary margins and 4D diagnostics
are descriptive. [Evidence](../experiments/angle-budget/README.md).

## 2026-12-15 — repeat the angle scan with mean constraint violation

Repeat both studies with the same frozen checkpoint, seeds, inputs, tolerances
and sweep grid. This checks reproducibility on the same pools. Define MCV as
the mean Euclidean distance to the fixed intersection before terminal repair.
Report it for joint and eight-sweep runs, then at the first close and strict
sweep budgets. Check distances directly against saved samples.

All 216 baselines, 2,592 grid trajectories and 282 boundary checks reproduced
the earlier metrics apart from timing. Independent distance calculations on
the saved pre/post coordinates confirmed all 108 MCV values in the tables.
The same seeds limit this result to reproducibility on the original samples.

## 2026-12-15 — fixed total sweep allocation

User-selected study. The checkout lacked the ignored model. Recreated it once
with the original training command, update 9800 and identical SHA256
bab3a25d1fc5d5cb2c33de635d9adc3b66b9adab59b4b028eb8a33eb91692b15.
Freeze before sampling. Use the angle study's two learned samplers, target,
tolerance, 64 steps and sample/reference counts with fresh paired seeds
20261910, 20261920 and 20261930. Primary 15° sits near the historical close
boundary at 30 sweeps. Check 10° and 20°. Use sequential literal sweeps.

Spend 1920 sweeps per trajectory. Use 21/22/21 steps with the requested
counts, trimming middle-heavy to 50 on the two middle-block edges.
Adaptive uses mean supplied residual after one paid sweep relative to its
past geometric mean. Add 15 times the natural log ratio to remaining mean
budget, round and clamp to 10–50 while keeping the suffix attainable.
Include a terminal reserve (15 early, 30 elsewhere, 345 last). At 15° also
lower one of seven consecutive nine-step windows to 18, raise the other 54
nonterminal steps to 32, keep the last at 30. Compare direct free SW1 to
joint, free SW1 to truth, MCV and both feasibility tests before/after repair.
Report paired seed variation and costs. No tuning. Check budget invariants
and oracle controls before confirmation.

### Separate scheduling follow-up, frozen before fresh sampling

After seeing the first paired 15° results, combine late spending and a final
reserve. Keep 10/15/50 sweeps on steps 1–21/22–43/44–63, leaving 380 on
step 64. On independent 15° pools 20261940/50/60 repeat joint, uniform,
increasing and reserve alongside this combined schedule in both modes.
Success requires direct SW1 <= .01 and 100% canonical and supplied feasibility
before repair in every pool. Report true-reference discrepancies separately.
Keep the first study intact. This follow-up tests a data-informed choice.

Both runs completed. In all six primary window comparisons the largest
departure from joint followed a cut at steps 46–54. The combined allocation
passed both criteria on all six fresh sampler/pool pairs. The [report](../experiments/sweep-schedule/README.md)
records the cost, accuracy trade-off and limitations. All six seeds are now
historical. Saved-sample audit passed for 198 trajectories and 52 tests passed.

## 2026-12-15 — sensitivity measurement and allocation

Freeze A and B before the new runs. Use the frozen 4D model, both sampling
modes, 64 steps, primary 15° and transfer checks 10°/20°. A uses validation
seed 20262000, 256 paired sources and uniform 30-sweep powered maps. Inject
one outward unit normal residual scaled by .01 after one chosen projection,
replay the full path with shared noise, measure mean paired final free norm
change divided by .01. Repeat at .005 for stability. Use the .01 curve only.

B uses fresh seeds 20262010/20/30, 2000 samples and 10000 references each.
Reuse the fixed-budget study protocol and its joint, uniform, increasing,
residual adaptive and Combined controls. Give the new schedules the same
380 final sweeps as Combined at all angles. Include a uniform prefix with
that reserve. On the first 63 steps greedily allocate extra sweeps by
largest remaining weight times cos²(angle) per additional sweep. Use S
alone, S times validation mean one-sweep error, or S times current batch
one-sweep error with validation forecast for future steps. Include an
online error-only control with the same reserve. Minimum one paid sweep.
Report truth SW1, direct SW1 to joint, MCV and strict feasibility, with
precomputation costs separate. No test-time tuning or claim of optimality.

A completed 774 trajectories. At 15° Both peaked at step 54 and Original
at step 56, stable under halving the injected error. B completed 180
trajectories. At 15° Both the offline and live schedules scored 0.001370
and 0.001300 to joint with full feasibility. At 10° the live schedule
missed both criteria. All four seeds have been inspected. [Evidence](../experiments/sensitivity/README.md).

## 2026-12-17 — CIFAR-10 two-observation reconstruction

User selected CIFAR-10 in place of the proposed MNIST experiment. Use the
official binary archive. Train one small unconditional CPU velocity CNN on
the first 9,500 examples of train batch 1. Select by fixed validation FM
MSE on rows 9500–9755, calibrate on disjoint rows starting at 9756, then
freeze. No labels or reconstruction metrics in model selection. Check the
whole archive checksum and match the training data hash before test scoring.
The run uses a small subset to bound CPU cost.

Freeze the initial study before inspecting held-out outputs. In each 4×4
block observe the RGB average and 12 randomly selected pixel positions
(all channels). No clipping in metrics. q = 12/16. PPR Algorithm 2 adapted
to FM time, Euler prediction, one project-renoise round per step and a
single through-denoiser gradient step toward a detached joint or split target.
At clean time the denoiser is identity and the update takes the full step.
Use 64 steps, ordered known-pixel then mean projection, joint control,
uniform sweep grid 1,2,4,8,16,30,64 and 8/30 per-step equivalent budgets.
Compare increasing, residual feedback, sensitivity only, sensitivity ×
validation error and sensitivity × live error. Match terminal reserves
within controlled comparisons. Evaluate raw and repaired feasibility,
paired tangent difference to joint, diversity and reconstruction on hidden
pixels. Calibration uses training data only. No claim of access to the true
conditional distribution or exact reproduction of a published benchmark.

### Controls fixed after calibration and before viewing test examples

The 8-sweep validation response peaked at step 61 for both perturbation sizes.
Use h=.01 RMS. Add a transfer control that replaces only the live schedule's
S with the saved 4D Both 15° curve. Retain CIFAR validation errors and q.
Also repeat the literal previous Combined schedule at 1,920 and the earlier
unreserved residual controller at 1,920. The primary comparison uses 512
and 1,920 total sweeps. Give each new controlled prefix 112 final sweeps
(q^111 < 1.4e-14). Compare flat, increasing (1:3:5), residual only, S only,
offline product and online product. Primary endpoint is paired tangent RMSE
on missing pixels to joint. Report hidden reference PSNR, MCV and both
tolerance tests pre/post. First 36 test images in three disjoint batches,
two independent draws per image. The separate constant-fill control uses
the same measurements. Do not select schedules on test results.

Before evaluating test data, extend the uniform controls by the earlier
10,20,…,100 grid to locate a strict pass, retaining all predeclared points.
For a descriptive image-scale match use mean paired tangent RMSE ≤ 1/255
in each pool. Report the first tested point and the first joint pass with
all attempts feasible. The image-scale margin is independent of the 4D SW1
criterion. Preserve failures even if no budget passes.

Completed 105 group runs with 2,520 finite outputs. Because the first joint
timings varied, replayed joint and three low-budget schedules on the first
group with warm-up and rotated order. Outputs matched exactly and median
joint time was lowest. At 512 sweeps, offline and online sensitivity weighting
both reached 100% feasibility and 25.5943 dB hidden PSNR. The [report](../experiments/cifar-ppr/README.md)
records calibration costs, image-scale discrepancy and limitations.

## 2026-12-17 — CIFAR-10 C and D

User selected two further PPR problems with the frozen update 4750 CNN.
Keep the 64-step predictor/VJP/refresh rule and tolerances. C observes aligned
4×4 block means and valid windows shifted by (2,2), stride 4. D observes
12 known pixels per block and a separable Gaussian blur sampled at block
centers (sigma 1.5, ten taps per axis, reflection boundary). Use cached
joint and individual affine maps. No range projection. Validate on training
batch 1 indices 9764–9771 with seed 20262210. A mask-only calibration screen
checked blur widths 1.5/1.8/2 for conditioning. Freeze 1.5 before scoring.

Use test indices 36–71, groups of 12 with seeds 20262220/30/40, two draws
per image, matched across methods and problems. Probe each problem independently
with the 8-sweep baseline and RMS perturbations .01/.005. Multiple contraction
rates now exist. Use the largest squared cosine q across the group as a
conservative scheduling proxy. Online error is the RMS first-family residual
in image coordinates after one sweep. Reserve the smaller of half the budget
and 1+ceil(log(1e-12)/log(q)) for the last step. Retain the previous fixed 112
reserve as a secondary control at 512 and 1920. At 256/512/1024/1920 compare
uniform, matched flat reserve, offline and online sensitivity schedules against
joint. Measure paired tangent RMSE and PSNR on all pixels in C and hidden
pixels in D. Report pre/post feasibility, costs including setup, projection,
calibration and wall time. Use rotated ordering after warm-up. Do not tune on
test images. First draw of the first four cases for the reconstruction figures.

Both problems completed. Peak steps were 55 and 60. At 1,024 sweeps
online allocation achieved full feasibility and similar PSNR to joint.
The offline product matched that quality at lower overhead. Cached joint
was fastest. All 114 scored trajectories passed the independent QR audit
and 61 tests passed. The [report](../experiments/cifar-cd/README.md)
keeps the low-budget failures and post-repair outcomes.
