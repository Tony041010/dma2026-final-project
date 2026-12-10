# Constraint-Preserving Block Repair for Constrained Discrete Generation

*Course-project proposal. The original `Constrained Discrete Flow Matching Project Spec.md` remains unchanged. This document introduces the setting, develops one selected method and its relation to prior work, and collects alternative directions at the end.*

## 1. Discrete flow matching and constrained generation

### 1.1 State space, probability path, and time convention

Let $\mathcal V=\{1,\ldots,K\}$ be the clean vocabulary and $L$ the number of positions. Clean objects belong to $\mathcal X=\mathcal V^L$. Write $\mathtt M$ for a mask token and $\overline{\mathcal X}=(\mathcal V\cup\{\mathtt M\})^L$ for intermediate states. A binary grid later uses $\mathcal V=\{0,1\}$ instead.

We use **generation time** $t\in[0,1]$: $t=0$ is the source/noise end and $t=1$ is the clean-data end. This reverses the time labels in some diffusion implementations. Let $p_{\mathrm{src}}$ be the source distribution and $p_{\mathrm{data}}$ the training-data distribution. DFM specifies a path of probability mass functions

$$p_t(x),\qquad p_0=p_{\mathrm{src}},\qquad p_1=p_{\mathrm{data}},$$

and learns a stochastic dynamics that follows that path. [Discrete Flow Matching](https://arxiv.org/abs/2407.15595)

For the mask-source path used here, sample a clean object $X^\star\sim p_{\mathrm{data}}$. Choose a differentiable, increasing reveal schedule $\kappa(t)$ with $\kappa(0)=0$, $\kappa(1)=1$, and $\kappa(t)<1$ for $t<1$. Conditional on $X^\star=x^\star$, independently reveal each position with probability $\kappa(t)$:

$$q_t(x\mid x^\star)=\prod_{i=1}^{L}\left[\kappa(t)\mathbf1\{x_i=x_i^\star\}+(1-\kappa(t))\mathbf1\{x_i=\mathtt M\}\right].$$

The unconditional path is the mixture

$$p_t(x)=\sum_{x^\star\in\mathcal X}p_{\mathrm{data}}(x^\star)q_t(x\mid x^\star).$$

Thus $p_0$ is concentrated on the all-mask state and $p_1$ is the data distribution. The conditional masking distribution factorizes; the unconditional distribution generally does not, because positions share the same underlying data object.

### 1.2 Transition rates, denoiser, and training

A continuous-time Markov chain is specified by rates $Q_t(x,z)$ for distinct states. Their meaning is

$$\Pr(X_{t+h}=z\mid X_t=x)=hQ_t(x,z)+o(h),\qquad z\ne x.$$

Set $Q_t(x,x)=-\sum_{z\ne x}Q_t(x,z)$, with off-diagonal rates nonnegative. The probability path obeys the master equation

$$\frac{d}{dt}p_t(z)=\sum_{x\ne z}p_t(x)Q_t(x,z)-p_t(z)\sum_{x\ne z}Q_t(z,x).$$

A denoiser estimates clean-token posterior marginals,

$$d_{\theta,i}(a\mid x,t)\approx\Pr(X_i^\star=a\mid X_t=x),\qquad \sum_{a\in\mathcal V}d_{\theta,i}(a\mid x,t)=1.$$

For the mask path, a suitable generation rate is

$$Q_t^\theta\bigl(x,x^{i\leftarrow a}\bigr)=\mathbf1\{x_i=\mathtt M\}\frac{\dot\kappa(t)}{1-\kappa(t)}d_{\theta,i}(a\mid x,t),\qquad a\in\mathcal V,$$

where $x^{i\leftarrow a}$ replaces position $i$ with $a$; other off-diagonal transitions have rate zero. With exact posteriors and exact continuous-time simulation, this construction follows the specified mask path. In an absorbing sampler, already-revealed tokens have no outgoing revision transitions. The rate expression is for $t<1$; an implementation must handle the endpoint separately.

For our small masked model, a sufficient denoising training objective is weighted cross-entropy on masked positions:

$$\mathcal L(\theta)=\mathbb E_{t\sim\rho,\,X^\star\sim p_{\mathrm{data}},\,X_t\sim q_t(\cdot\mid X^\star)}\left[w(t)\sum_{i=1}^{L}\mathbf1\{X_{t,i}=\mathtt M\}\bigl(-\log d_{\theta,i}(X_i^\star\mid X_t,t)\bigr)\right].$$

Here $\rho$ is the training-time distribution and $w(t)>0$ is a chosen weight. We will document these choices rather than claim this particular weighting is the unique DFM objective. All generation comparisons use the same trained, frozen $\theta$.

For a small Euler step, let $\eta_t=h\dot\kappa(t)/(1-\kappa(t))\le1$. A practical parallel update independently retains a mask with probability $1-\eta_t$ or reveals value $a$ with probability $\eta_t d_{\theta,i}(a\mid x,t)$. This is a finite-step approximation. The network sees global context, but newly revealed values in the same update are not conditioned on one another. Remasking methods add a way to revisit committed tokens. [ReMDM](https://arxiv.org/abs/2503.00307), [Token-to-Mask](https://arxiv.org/abs/2604.18738)

Masked diffusion and mask-source DFM expose related prediction interfaces. The primary implementation is **masked discrete diffusion**; a compatible DFM codebase is optional. The formulas above make the mask-path setting explicit without assuming every diffusion or DFM sampler uses identical transitions.

### 1.3 Constrained DFM and discrete diffusion

Let $c_j:\mathcal X\to\{0,1\}$ indicate satisfaction of hard rule $j$, for $j=1,\ldots,J$. Define

$$C=\bigcap_{j=1}^{J}\{x:c_j(x)=1\},\qquad v(x)=\mathbf1\{x\in C\}=\prod_{j=1}^{J}c_j(x).$$

If $p_\theta^{\mathrm{base}}$ denotes the terminal distribution of the chosen base sampler, the ideal conditional target is

$$\pi_C(x)=\frac{p_\theta^{\mathrm{base}}(x)\mathbf1\{x\in C\}}{Z_C},\qquad Z_C=\sum_xp_\theta^{\mathrm{base}}(x)\mathbf1\{x\in C\}>0.$$

The project seeks high validity, diversity, and fidelity at a limited inference cost. These are separate properties: returning one repeated valid layout yields validity 1 but poor diversity. Our local repair method is not claimed to sample exactly from $\pi_C$.

Constraints couple positions. If two binary positions must satisfy $y_1+y_2=1$, independent predictions $p(y_1=1)=p(y_2=1)=1/2$ satisfy the requirement with probability only $1/2$. Restricting their joint support to $\{(1,0),(0,1)\}$ makes that local requirement certain. This elementary distinction motivates our block operator.

Inference-time approaches include rejection, constrained prediction adjustment, candidate search, and remasking. CDD demonstrates projection during discrete sampling, while SearchDiff uses model-guided discrete search. These are prior ingredients of the setting. [CDD](https://arxiv.org/html/2503.09790v3), [SearchDiff](https://arxiv.org/html/2602.02727)

### 1.4 Project scope and notation

The selected pipeline first generates a complete draft and then performs at most $R$ masked-block repairs. Diffusion time is $t$; repair rounds are indexed by $r$ to distinguish the two processes. The correction loop has its own transition kernel and need not follow the base probability path.

| Symbol | Meaning |
| --- | --- |
| $d_{\theta,i}(a\mid x,t)$ | Frozen model's clean-token probability at position $i$. |
| $x^{(r)}$ | Complete layout after repair round $r$. |
| $m$, $S(x)$ | Required occupied count and actual occupied count. |
| $B$, $b$, $k_B$ | Selected block, maximum block size, and current occupied count within it. |
| $V(x)$, $\beta$ | Connectivity penalty and its nonnegative strength. |
| $q_B$ | Proposed joint distribution over replacement block assignments. |

## 2. Proposed method: constraint-preserving joint block repair

### 2.1 Main idea and research question

We will study constrained generation with a frozen masked discrete diffusion model. Our proposed addition is a small **joint block-repair operator that preserves one hard constraint while improving another**.

The primary task is generating binary grid layouts with an exact occupied-cell budget and a connected occupied region. Think of a simplified spatial design problem in which usable area is fixed and must form one connected zone. This is a controlled layout-generation application, not a claim to produce architectural floorplans.

The central question is:

> Does jointly reconstructing a small block under an exact cell-count constraint improve connected-layout generation compared with independently reconstructing the same cells?

Our contribution is a task-specific inference-time combination: model-guided reconstruction, small-block exact enumeration, and connectivity-directed block selection. The implementation reuses a standard masked model and requires neither an auxiliary verifier nor a newly trained diffusion process. This is a course-level adaptation and empirical study. We do not claim to invent constrained sampling, block resampling, conservation-preserving dynamics, or remasking.

The novelty assessment is preliminary: no identical full pipeline was identified in the primary works reviewed below. A targeted search cannot certify that no related implementation exists. The report must name the borrowed components and identify the actual implemented differences.

### 2.2 Selected application: connected layouts with fixed area

Flatten an $H\times W$ grid into $L=HW$ binary variables, $x\in\{0,1\}^L$. Let $G=(\{1,\ldots,L\},E)$ be the four-neighbor grid graph, with no wraparound edges. Define occupied vertices $O(x)=\{i:x_i=1\}$ and let $n_c(x)$ be the number of connected components of the induced graph $G[O(x)]$, with $n_c(x)=0$ for an empty layout.

The main implementation uses a $16\times16$ grid with training counts spanning every integer $64\le m\le128$ (25% through 50% occupancy). Initial evaluation counts are $\{64,80,96,112,128\}$. Retain $8\times8$ grids with every training count $16\le m\le32$ and evaluation counts $\{16,20,24,28,32\}$ as a resolution ablation and for fast debugging. The checkers and method still support general target counts $1\le m\le L$. The two rules and feasible set are

$$S(x)=\sum_{i=1}^{L}x_i,\qquad c_{\mathrm{area}}(x)=\mathbf1\{S(x)=m\},\qquad c_{\mathrm{conn}}(x)=\mathbf1\{n_c(x)=1\},$$

$$C_m=\{x\in\{0,1\}^{L}:S(x)=m,\ n_c(x)=1\}.$$

During repair, layouts are nonempty because their count is $m>0$, so use $V(x)=n_c(x)-1\ge0$. Graph traversal computes $n_c(x)$ exactly. For raw base-sampler outputs, use the checker $n_c(x)=1$ directly so an empty layout is never considered connected.

The primary clean-data target is uniform over **placed valid grids** at each occupied count: $p_{\mathrm{data}}(x\mid m)=\mathbf1\{x\in C_m\}/|C_m|$, with a balanced count mixture. Generate approximate draws using a finite-box, count-preserving Markov chain with a uniform stationary target. Its remove/reinsert proposal is symmetric: remove a uniformly chosen occupied cell to obtain $R$, choose an empty neighbor of $R$ uniformly, and retain the proposal only if its final occupied region is connected. Forward and reverse moves share $R$ and therefore have equal proposal probability. Symmetric position/orientation moves and lazy holds supplement this kernel. Validate exact transitions on enumerable grids and use independent-start mixing diagnostics at larger sizes; finite draws are not certified uniform. This adapts the setting of fixed-size polyomino sampling, without importing an unbounded/translation-quotient mixing guarantee. [Polyomino sampling](https://doi.org/10.1007/s11009-025-10236-9)

Use independent chain seeds for training, validation, and test at every count. Preserve repeats and orientations rather than deduplicating away their probability mass; report observed overlap and chain provenance. Do not force equal frequencies of hand-chosen shape families: that would define a different target distribution. Retain the previous growth/walk/field mixture as the v2 data-design control. This is an explicit change from the original mixed-validity training proposal: clean primary targets are connected, while disconnected FM drafts and controlled corruptions provide repair inputs. Train one masked model per resolution and freeze the same checkpoint across inference variants and target counts. See `docs/experiments/connected-sampling.md` for code, empirical checks, limitations, and references.

Choose difficulty using validation results. The final task should leave room for improvement while admitting multiple layouts and repairable failures. Higher resolution and a second application are optional.

Nearly full grids are easy controls rather than primary benchmarks: high occupancy can make connectivity likely even without modeling layout structure. Larger grids and lower density alone do not establish that FM needs steering. Measure raw and count-adjusted validity after training, and retain the model-free repair ablation: count and connectivity alone can be solved by simple hand-designed shapes, so data fidelity and diversity are essential to the research question.

### 2.3 Common initialization

Draw a complete draft $\tilde x\sim p_\theta^{\mathrm{base}}$. Let $u_i\in(0,1)$ be the recorded probability of value 1 at the base-sampling step that assigned position $i$. These recorded scores rank corrections; they are not a likelihood of the full draft.

Define a shared count-adjustment operator $A_m(x;u)$. If $d=S(x)-m>0$, select the $d$ occupied cells with the smallest $u_i$ and set them to 0. If $d<0$, select the $-d$ empty cells with the largest $u_i$ and set them to 1. Break ties randomly. If $d=0$, return $x$. Thus

$$x^{(0)}=A_m(\tilde x;u),\qquad S(x^{(0)})=m.$$

All repair variants start from the same $x^{(0)}$. Evaluate $A_m$ alone as a baseline, and also report raw sampling and rejection. Later baseline count corrections use the same recorded $u$, keeping this operator identical across comparisons.

### 2.4 Select a small repair block

Let $\mathcal B_b=\{B\subseteq\{1,\ldots,L\}:1\le|B|\le b\}$. Denote the task-specific randomized block rule by $B_r\sim\mu(\cdot\mid x^{(r)})$ and begin with $b=8$.

For a disconnected layout, choose a smallest occupied component (random tie-breaking), then find a shortest grid path to another component. Take empty cells along the path as candidate additions $A$. Use at most

$$s=\min\{\lfloor b/2\rfloor,\ |\text{empty cells on the path}|,\ m\}$$

of them, taking a path prefix when necessary. Choose $s$ distinct occupied donor cells $D$, so

$$B=A\cup D,\qquad |A|=|D|=s,\qquad |B|=2s\le b.$$

Donors can be ranked by $V(x^{i\leftarrow0})$, favoring removals that create fewer components, with randomized tie-breaking. When $m=1$, every initialized layout is already connected and requires no repair. This rule specifies a small candidate region; it does not force the eventual sampled assignment to fill every path cell. If the full connecting path does not fit, several rounds may be needed. Random-block selection is an ablation.

### 2.5 Joint reconstruction and repair kernel

For current layout $x=x^{(r)}$ and selected block $B$, define its occupied count and masked input by

$$k_B=\sum_{i\in B}x_i,\qquad (M_Bx)_i=\begin{cases}\mathtt M,&i\in B,\\x_i,&i\notin B.\end{cases}$$

Choose $t_B$ so $\kappa(t_B)=1-|B|/L$ for the mask path, or use the corresponding noise level of the selected implementation. This matches the mask fraction; it does not make a targeted block a random training mask. With one model call, obtain positive, normalized probabilities

$$\bar d_i(a)=\frac{\max\{\varepsilon,d_{\theta,i}(a\mid M_Bx,t_B)\}}{\sum_{a'\in\{0,1\}}\max\{\varepsilon,d_{\theta,i}(a'\mid M_Bx,t_B)\}},\qquad a\in\{0,1\},$$

where $\varepsilon>0$ is a small numerical floor. For $y\in\{0,1\}^{|B|}$, write $x^{B\leftarrow y}$ for the complete layout with $y$ inserted into $B$, in a fixed ordering of block positions.

The count-preserving assignment set is

$$\mathcal A_B(x)=\left\{y\in\{0,1\}^{|B|}:\sum_{i\in B}y_i=k_B\right\},\qquad |\mathcal A_B(x)|=\binom{|B|}{k_B}.$$

Define the log weight and normalizer

$$\ell_B(y;x)=\sum_{i\in B}\log\bar d_i(y_i)-\beta V(x^{B\leftarrow y}),\qquad \beta\ge0,$$

$$Z_B(x)=\sum_{z\in\mathcal A_B(x)}\exp\{\ell_B(z;x)\}.$$

The proposed replacement distribution is

$$q_B(y\mid x)=\frac{\mathbf1\{y\in\mathcal A_B(x)\}\exp\{\ell_B(y;x)\}}{Z_B(x)}.$$

For example, if $|B|=2$, $k_B=1$, $\bar d_1(1)=0.8$, and $\bar d_2(1)=0.7$, only $(1,0)$ and $(0,1)$ are allowed. If their connectivity penalties are equal, their unnormalized weights are $0.8(1-0.7)=0.24$ and $(1-0.8)0.7=0.14$, giving probabilities $0.24/0.38$ and $0.14/0.38$. Independent reconstruction would instead assign probability $0.8\cdot0.7+0.2\cdot0.3=0.62$ to the count-violating assignments $(1,1)$ and $(0,0)$.

Here the model term favors learned local structure, the penalty favors connectivity, and the support restriction enforces count exactly. The current block assignment $x_B$ is always allowed; positive floored probabilities imply $Z_B(x)>0$. At most $2^8=256$ assignments need checking. Use log-sum-exp for normalization and draw a categorical sample rather than always taking an argmax.

Sample $Y_r\sim q_{B_r}(\cdot\mid x^{(r)})$ and set $x^{(r+1)}=(x^{(r)})^{B_r\leftarrow Y_r}$. Equivalently, the repair transition kernel is

$$K(x,x')=\sum_{B\in\mathcal B_b}\mu(B\mid x)\sum_{y\in\mathcal A_B(x)}q_B(y\mid x)\mathbf1\{x'=x^{B\leftarrow y}\}.$$

**Count-preservation property.** Every possible update satisfies

$$S(x^{(r+1)})=\sum_{i\notin B_r}x_i^{(r)}+\sum_{i\in B_r}(Y_r)_i=(m-k_{B_r})+k_{B_r}=m.$$

Together with initialization, induction gives $S(x^{(r)})=m$ for all repair rounds. This is the guaranteed property. Connectivity need not improve on each draw, and no finite-budget convergence guarantee is claimed.

Stop at $\tau=\min\{r\le R:V(x^{(r)})=0\}$, or return $x^{(R)}$ with a failure flag if no such round exists. Include these failures in all attempt counts. The sampler is exact for the enumerated local distribution $q_B$; that distribution is not an exact conditional of the generative joint, and $K$ is not claimed to preserve $\pi_{C_m}$.

### 2.6 Connection to continuous constrained generation

Independent reconstruction may improve connectivity while changing area; a subsequent area correction can destroy the new connection. Our block restriction prevents this specific interference.

The continuous geometric analogy can be written explicitly. For a continuous state $z\in\mathbb R^L$ with invariant $g(z)=\mathbf1^\top z-m=0$, a compatible velocity $v(z)$ satisfies

$$\frac{d}{dt}g(z_t)=\nabla g(z_t)^\top v(z_t)=\mathbf1^\top v(z_t)=0.$$

For a discrete block update $\Delta=x^{B\leftarrow y}-x$, our corresponding condition is

$$\mathbf1^\top\Delta=\sum_{i\in B}(y_i-x_i)=0.$$

MAFM motivates separating constraint-compatible model motion from constraint attraction. We transfer that design principle: count-preserving moves address the invariant, while $\exp\{-\beta V\}$ favors the remaining connectivity requirement. This is a discrete adaptation, not an implementation of MAFM's geometric dynamics or a transfer of its guarantees. [MAFM](https://arxiv.org/abs/2611.16677)

### 2.7 Relevant prior work and the different part

| Work | What it did | What we borrow / how our project differs |
| --- | --- | --- |
| **CDD (Cardei et al., 2025)** | Integrated KL-based constraint projection with diffusion sampling; also examined enforcement frequency and start time. | Borrow the inference-time constraint setting. Our core operator explicitly samples small, count-preserving categorical blocks rather than implementing its augmented-Lagrangian probability projection. [Paper](https://arxiv.org/html/2503.09790v3) |
| **CDC (2026)** | Localized code violations and applied constraint-aware corrections. Its MDFI operator uses static-analysis witnesses to choose regions for remasking, insertion, and feedback injection. | Borrow violation-directed localization. Our task has no program analyzer or feedback buffer; reconstruction explicitly couples block values to preserve cell count. Targeted remasking alone is already prior work. [Paper](https://arxiv.org/html/2605.16829) |
| **SearchDiff (Ta et al., 2026)** | Used model-generated candidate sets and discrete search inside reverse denoising to improve property satisfaction. | Borrow model-guided discrete candidate evaluation. Our study isolates joint count-preserving reconstruction on identical blocks; search during generation is not our novelty claim. [Paper](https://arxiv.org/html/2602.02727) |
| **ReMDM (Wang et al., 2025); T2M (Yao, 2026)** | Enabled revision through remasking; T2M selected low-confidence tokens using current-token probability. | Borrow masked reconstruction and confidence controls. We add explicit coupling among reopened cells. Simplified controls will not be labeled faithful reproductions of these full samplers. [ReMDM](https://arxiv.org/abs/2503.00307), [T2M](https://arxiv.org/abs/2604.18738) |
| **MAFM (Chen et al., 2026)** | Separated model-guided tangent motion from attraction toward a continuous constraint manifold. | Conceptual inspiration: a repair should preserve an invariant while addressing remaining violations. A joint count-preserving discrete move replaces the geometric intuition; we do not transfer its equations or guarantees. [Paper](https://arxiv.org/abs/2611.16677) |
| **Discrete Spatial Diffusion (Santos et al., 2025)** | Designed a discrete diffusion process that preserves particle counts in forward and reverse dynamics. | Conservation is established prior work. We keep a standard pretrained masked model and impose count preservation only in our correction operator. [Paper](https://arxiv.org/abs/2505.01917) |
| **Trajectory Matching (Kemper et al., 2026)** | Trained discrete flows using action trajectories, supporting structured multi-component actions. | Joint actions are established prior work. Our proposal adds a small block operator at inference time without training a structured-action flow. [Paper](https://arxiv.org/abs/2610.32602) |
| **BloGDiT (Xu et al., 2026)** | Used blocked Gaussian denoising and an annealed block size for constraint optimization. | Block resampling is established prior work. Our categorical reconstruction enumerates a small block with an exact invariant, using a frozen masked model. [Paper](https://arxiv.org/abs/2605.25129) |

**Claim boundary:** the proposed contribution is the particular application and combination, plus an experiment isolating the benefit of coupled reconstruction. The candidate-weighting formula in Section 2.5 is a standard restricted-distribution construction, not a new mathematical principle.

## 3. Evaluation

### 3.1 Baselines as explicit distributions

All repair comparisons share the frozen model, draft $x^{(0)}$, block-selection rule unless ablated, and validation tuning allowance. For a given $x,B$, use the same $\bar d_i$, $\beta$, and notation as Section 2.5.

**Independent reconstruction:** sample

$$q_B^{\mathrm{ind}}(y\mid x)=\prod_{i\in B}\bar d_i(y_i),\qquad x'=A_m(x^{B\leftarrow Y};u).$$

**Unrestricted weighted block reconstruction:** sample from all block assignments,

$$q_B^{\mathrm{free}}(y\mid x)=\frac{\exp\{\ell_B(y;x)\}}{\sum_{z\in\{0,1\}^{|B|}}\exp\{\ell_B(z;x)\}},\qquad x'=A_m(x^{B\leftarrow Y};u).$$

For this baseline only, extend the penalty to an empty candidate by $V(\mathbf0)=1$; use $V(x)=n_c(x)-1$ otherwise. This extension is unnecessary in the proposed operator because it preserves $m>0$. The unrestricted distribution is generally coupled through $V$ and must not be called independent sampling.

**Proposed reconstruction:** sample $Y\sim q_B(\cdot\mid x)$ and set $x'=x^{B\leftarrow Y}$, with no subsequent count correction. For the same input and block,

$$q_B(y\mid x)=q_B^{\mathrm{free}}\left(y\mid x,\ \sum_{i\in B}Y_i=k_B\right).$$

This is the precise mechanistic difference: restrict the update's support before sampling instead of fixing count afterward.

| Variant | Purpose |
| --- | --- |
| Raw base sampler; budget-matched rejection | Establish unconstrained validity and filtering cost. |
| Common count adjustment $A_m$ only | Measure what initialization already achieves. |
| $q_B^{\mathrm{ind}}$ followed by $A_m$ | Simple independent reconstruction control. |
| $q_B^{\mathrm{free}}$ followed by $A_m$ | Isolate the effect of count-preserving support with the model and connectivity weights held fixed. |
| Proposed $q_B$ | Joint reconstruction with an exact count invariant. |
| Proposed $q_B$ with $\bar d_i(0)=\bar d_i(1)=1/2$ | Test learned local preferences against constraint-only repair. |
| Proposed $q_B$ with random blocks | Test connectivity-directed localization. |

### 3.2 Validity, efficiency, diversity, and fidelity

For $N$ attempted outputs $x^{[1]},\ldots,x^{[N]}$, define

$$\widehat{\mathrm{Valid}}=\frac1N\sum_{n=1}^{N}\mathbf1\{S(x^{[n]})=m,\ n_c(x^{[n]})=1\},$$

$$\widehat{\mathrm{Area}}=\frac1N\sum_{n=1}^{N}\mathbf1\{S(x^{[n]})=m\},\qquad\widehat{\mathrm{Conn}}=\frac1N\sum_{n=1}^{N}\mathbf1\{n_c(x^{[n]})=1\}.$$

Let $\mathcal I=\{n:x^{[n]}\in C_m\}$, $N_v=|\mathcal I|$, and $U_v=|\{x^{[n]}:n\in\mathcal I\}|$. Report valid-output count, unique-output count, and throughput

$$\mathrm{Throughput}_{\mathrm{unique}}=\frac{U_v}{T_{\mathrm{wall}}}.$$

For $N_v\ge2$, use mean pairwise normalized Hamming distance among valid outputs:

$$D_{\mathrm{valid}}=\frac{2}{N_v(N_v-1)}\sum_{\substack{n<k\\n,k\in\mathcal I}}\frac{\|x^{[n]}-x^{[k]}\|_1}{L}.$$

Report this as undefined when fewer than two valid outputs exist. Count duplicate valid outputs in this average so repeated samples reduce the diversity measure.

**Compatibility with data generation.** Evaluate diversity separately at each requested occupied count. Before full training, compute the same Hamming statistic on connected training examples and an independent, connected validation reference at that count. Report reference diversity alongside model-output diversity as context, rather than assuming a larger value is always better. Compare unique fractions at matched sample sizes and report valid-output counts because few successful outputs make diversity estimates unreliable. Rotations/translations count as different grids under the primary metric; symmetry-invariant shape diagnostics are separate.

Pairwise Hamming diversity alone does not establish broad shape coverage. It is determined by per-cell occupied frequencies in the sample, so sets with different structural distributions can have the same score. Check learned-distribution coverage/fidelity using preselected shape descriptors and held-out reference comparisons as well. The data generator must define the desired distribution over valid layouts; diversity metrics should assess whether training and generated samples represent that distribution, not require the FM model to recover shape modes absent from its training data.

The implementation additionally reports matched-size pixel- and shape-kernel Vendi scores, unbiased MMD-squared estimators, and reference kNN coverage. Kernel bandwidths and shape-feature scaling are fitted on connected validation references at the requested count, saved, and reused for final test comparisons. The pixel kernel uses normalized Hamming distance; the shape kernel uses a predeclared ten-feature vector covering perimeter, compactness, local degree, articulation, bottlenecks, holes, bounding-box fill, and aspect ratio. Vendi measures internal variation, while MMD/coverage assess consistency with the reference target; do not maximize Vendi in isolation. Use the same reference subsample and requested sample size across methods. If too few valid outputs or references are available, mark the matched comparison unavailable rather than changing sample size to flatter a method. Closed kNN neighborhoods handle discrete distance ties, and independent reference-versus-reference comparisons provide calibration. Negative finite-sample values of the unbiased MMD estimator are retained. [Vendi](https://arxiv.org/abs/2210.02410), [MMD](https://jmlr.org/papers/v13/gretton12a.html), [Density/coverage](https://proceedings.mlr.press/v119/naeem20a.html)

For data fidelity, construct a held-out reference set $\mathcal D_{\mathrm{ref},m}$ filtered to the same count and connectivity requirements. Define a preselected feature vector $\phi(x)$ containing the occupied-cell map, perimeter, and compactness, with scales fixed from validation/reference data. One summary diagnostic is

$$\Delta_\phi=\left\|\frac1{N_v}\sum_{n\in\mathcal I}\phi(x^{[n]})-\frac1{|\mathcal D_{\mathrm{ref},m}|}\sum_{z\in\mathcal D_{\mathrm{ref},m}}\phi(z)\right\|_2.$$

Also plot feature distributions and report nearest-training-layout distance $d_{\mathrm{train}}(x)=\min_{z\in\mathcal D_{\mathrm{train}}}\|x-z\|_1/L$. Feature agreement is not proof of matching $\pi_{C_m}$, and greater training distance is not automatically better quality. If no valid outputs or no feasible reference examples exist, mark the corresponding fidelity comparison unavailable.

### 3.3 Budget and comparison protocol

Match inference model calls, including base generation and reconstruction. A repair round uses one model call and at most $2^b$ candidate checks. With a grid traversal costing $O(L)$, naive candidate scoring costs $O(2^bL)$ per round, in addition to the model call and block selection. Report actual checker calls and wall time because equal model calls do not imply equal total cost.

Measure whether the baseline's final count correction damages connectivity. For its pre-correction candidate $z$, define

$$\Delta V_{\mathrm{count}}=V(A_m(z;u))-V(z),$$

using the empty-candidate convention above where needed. Report this quantity together with total changed cells and success rate; positive values expose connectivity damage from restoring count.

Run a few repair budgets $R$ and at least three sampling seeds. Reuse initial drafts across methods, tune $\beta$ on validation data with the same search allowance, and report uncertainty across repeated runs. Keep the ablations small: block size, uniform model weights, and random blocks. Scheduling studies, auxiliary verifiers, and autoregressive training are outside the required scope.

**Primary success criterion:** improve joint-valid sample throughput over independent reconstruction plus count correction, with the unrestricted weighted control establishing whether count-preserving support itself helps. Report the accompanying diversity and fidelity trade-offs rather than hiding them in a single score. A negative result is acceptable if the controlled comparison explains the cost or limitation of the invariant.

## 4. Implementation scope and deliverables

The implementation needs a small masked model, a grid generator, graph traversal, block selection, and enumeration over at most 256 assignments. It needs no external solver, auxiliary network, large pretrained language model, or continuous trajectory optimizer.

| Stage | Required output |
| --- | --- |
| 1 | Working base model, task/checkers, and measured draft validity. |
| 2 | Common initialization, block selection, and independent reconstruction control. |
| 3 | Joint operator, invariant checks, and main matched-budget runs. |
| 4 | Small ablations, failure analysis, figures, and course report. |

Before committing extensive training, run a small feasibility check on mask reconstruction and useful block selection. If connectivity repair stalls, first inspect whether blocks admit improvements; increasing model scale is not the default response.

Verify the count-preservation invariant on every repair in debugging, and compare enumeration probabilities with direct calculations on tiny blocks. Keep the baseline implementations simple and explicitly named. Cite all reused code and algorithms. The final contribution statement must describe the implemented combination and measured results without claiming first-ever conservation, block repair, or constrained diffusion.

---

## Appendix A. Other method candidates

The selected method is the count-preserving block operator in Section 2. These alternatives remain reference directions rather than additional project requirements. Appendix D develops surveyed fallback designs, with failure triggers, equations, implementation effort, and overlap checks.

| Candidate direction | Ingredients / origin | Potential distinction and main cost |
| --- | --- | --- |
| Future-aware repair selection | HardFlow/ConicFlow trajectory control + CDC localization + remasking. | Compare candidate repair sets through short reconstruction rollouts. Requires extra model calls and careful comparison with existing search and verifier-guided regeneration. |
| Dual allocation of repair effort | Continuous Lagrangian dual dynamics + discrete primal-dual guidance + block repair. | Use persistent constraint priorities to choose repair actions or block sizes. Adaptive logit guidance already exists; action allocation would need a concrete distinction. |
| Constraint-enforcement schedules | Every-step, delayed, or intermittent enforcement, optionally with remasking. | Easy ablation, but CDD already studies start time and inspection frequency. Scheduling alone is not the selected contribution. |
| Violation-targeted remasking | Checker-derived position scores + ReMDM-style reconstruction. | Simple baseline or component. CDC already performs violation-localized remasking, so this alone does not establish a distinct method. |
| Continuous attraction / persistent anchor | MAFM-style separation of model tracking and constraint attraction. | A categorical adaptation would require an explicit discrete state and update rule; continuous manifold guarantees do not transfer automatically. |
| Debiased guided sampling | Importance weighting or sequential Monte Carlo around constrained proposals. | Targets sampling fidelity as well as feasibility. Existing discrete SMC methods make generic transfer insufficient, and bookkeeping adds scope. |

Continuous sources: [HardFlow](https://arxiv.org/abs/2511.08425), [ConicFlow](https://arxiv.org/abs/2610.14307), [Lagrangian Dual Flows](https://arxiv.org/abs/2607.04513), [MAFM](https://arxiv.org/abs/2611.16677). Relevant discrete alternatives: [Primal-Dual Guided Decoding](https://arxiv.org/abs/2605.09749), [AdaDual](https://arxiv.org/abs/2612.00816), [Debiasing Guidance with SMC](https://arxiv.org/abs/2502.06079).

## Appendix B. Other application candidates and extensions

The binary-layout task in Section 2 is the selected application. The following alternatives are retained as reference for extensions or a feasibility-driven task change.

| Candidate | Constraints and checking | Reason to consider / selection issue |
| --- | --- | --- |
| Procedural grids or graphs | Connectivity, no isolated regions; graph traversal. | Original controlled-testbed choice. Must define useful violation supports. |
| Synthetic tabular or clinical records | Logical dependencies, forbidden combinations; explicit rule evaluator. | Rules naturally identify columns. Requires suitable data, fidelity metrics, and careful handling of record-level versus dataset-level constraints such as class balance. |
| Floorplans and layouts | Non-overlap, connectivity, area, room counts; geometry checks. | Many valid designs. Representation and repair localization may add substantial work. |
| Infrastructure networks | Radial structure and connectivity; graph checks. | Practical topology constraints. Requires domain data and a meaningful quality measure. |
| Code and structured outputs | Grammar, schema, and type requirements; parsers and validators. | Practical exact checks. Errors may be difficult to localize; grammar-constrained generation is a strong comparison. |
| Molecules | Structural filters, forbidden substructures, novelty; cheminformatics checker. | Existing constrained-generation work is relevant. Requires domain tooling and quality measures. |
| Policy-compliant agent outputs | Policy rules; policy evaluator. | Candidate only where rules are explicit and reliably checkable. |
| Sudoku / constraint-satisfaction puzzles | Exact symbolic checker or solver. | Optional diagnostic. Unique-solution solving does not test generation of many diverse valid outputs. |

Optional extensions from the original draft: a realistic second application; an autoregressive or CTGAN baseline where appropriate; a tiny enumerable problem for conditional-distribution fidelity; and a larger schedule-by-selector grid. Add them only after the primary comparison is complete.

## Appendix C. Additional literature candidates by purpose

This inventory preserves the broader reading directions from the original draft. **The selected papers in Section 2.7 were checked during the discussion; verification of the remaining inventory is incomplete.** Entries inherited from the original draft should be treated as search leads until checked against their primary sources. Verify each paper and its applicability before promoting it into the main proposal.

### C.1 Foundations and guidance

| Candidate | Reading purpose |
| --- | --- |
| Austin et al. (2021), D3PM | General discrete transition matrices, including mask and uniform corruption. |
| Campbell et al. (2022), continuous-time discrete denoising | CTMC formulation of discrete generation. |
| Lou et al. (2024), SEDD | Score-entropy objectives and probability-ratio estimation. |
| Sahoo et al. (2024), MDLM; Shi et al. (2024), simplified masked diffusion | Masked-model training and implementation candidates. |
| Lipman et al. (2023), flow matching; Campbell et al. (2024), Generative Flows on Discrete State-Spaces | Continuous and discrete flow foundations. |
| Schiff et al. (2025), Simple Guidance Mechanisms for Discrete Diffusion; Nisonoff et al. (2025), Unlocking Guidance for Discrete State-Space Diffusion and Flow Models | Discrete classifier-free and classifier guidance. |
| Discrete diffusion survey, arXiv:2607.13431 | Broad orientation and additional constraint references. |

### C.2 Discrete constraint handling and correction

| Candidate from original draft | Relevance to investigate |
| --- | --- |
| Primal-dual guided decoding, arXiv:2605.09749 | Adaptive token biases for linear constraints; possible enforcement alternative. |
| PG-DiGress, arXiv:2609.29879 | Constraint masks and final structural projection for graphs. |
| CoDA, arXiv:2610.15177 | Policy-oriented projection during discrete generation. |
| DiBS, arXiv:2606.06518; guided discrete diffusion for CSPs, arXiv:2512.14765 | Solver-assisted sampling/infill; investigate overlap with checker-directed repair. |
| SCDD, arXiv:2603.02230; Self-Aware Markov Models, arXiv:2603.16661; PRISM (identifier unspecified) | Learned self-correction alternatives; check whether token detection overlaps with our proposal. |
| Dynamic control, arXiv:2605.07701; commitment timing, arXiv:2608.08082 | Additional evidence about when constraints or guidance affect generation. |

### C.3 Factorization, sampling speed, and reasoning diagnostics

| Candidate from original draft | Relevance to investigate |
| --- | --- |
| Sampler-centric evaluation, arXiv:2602.19619 | Sampling approximation and factorization error. |
| ReDi, arXiv:2507.15897; PairFlow, arXiv:2512.20063 | Source–target coupling alternatives. |
| Latent-Kernel Discrete Flow Maps, arXiv:2607.27529 | Mixtures of factorized transition kernels. |
| Generalized Dirichlet FM, arXiv:2612.03943; Trajectory Matching, arXiv:2610.32602 | Additional generation/sampling alternatives; confirm availability and relevance. |
| Flow Reasoning Models, arXiv:2606.29150; continuous diffusion on Sudoku, arXiv:2601.20363 | Optional constraint-solving diagnostics; verify any quantitative claim before use. |

### C.4 Continuous constrained flow matching: sources of ideas

| Candidate from original draft | Possible connection to investigate |
| --- | --- |
| PCFM, arXiv:2506.04171 | Endpoint projection and re-interpolation. |
| HardFlow, arXiv:2511.08425 | Trajectory optimization as an alternative to restricting every intermediate state. |
| ConicFlow, arXiv:2610.14307 | Soft quality objectives with hard terminal constraints. |
| MAFM, arXiv:2611.16677 | Attraction toward constraints instead of repeated endpoint corrections. |
| Lagrangian dual flows, arXiv:2607.04513 | Constraint-compatible flow directions. |
| PolyFlow, arXiv:2606.13400 | Architectural enforcement; outside the frozen-model scope. |
| Energy-guided transport / late guidance, arXiv:2611.06711 | Timing of constraint forces. |
| Chen and Lipman (2024), Riemannian flow matching | Geometric constraints; a discrete analogue would require separate justification. |

These are conceptual candidates. Continuous projections and manifold arguments do not directly establish a discrete sampler or its guarantees.

### C.5 Application-oriented DFM models

SimGFM (listed as ICML 2026), DeFoG (ICML 2025), DIRECTO (ICLR 2026), and FlowMS (arXiv:2603.18397) remain candidates for graph or molecular platforms. Verify their representations, pretrained artifacts, transition rules, and compatibility with remasking before selecting one.


## Appendix D. Survey-backed fallback methods

This appendix develops contingency designs rather than a second required experiment set. The literature summaries below come from primary papers consulted during the survey; the proposed adaptations are our own candidate designs. **None is certified novel by an exhaustive search.** Before adopting one, compare its actual algorithm with the named closest papers and describe the reused components explicitly.

The main method may fail for different reasons. Distinguish them before changing direction: inadequate model predictions, repair blocks that cannot express useful moves, high candidate-scoring cost, or an intervention whose benefit disappears under matched compute. A valid negative result remains reportable; a fallback is appropriate when a clear implementation or mechanism limitation motivates it.

### D.1 Selection guide

| Observed failure on validation data | Candidate response | Effort relative to current implementation | Priority |
| --- | --- | --- | --- |
| Larger blocks contain useful repairs, but enumeration becomes expensive | Sample count-preserving assignments and expand blocks after stagnation (D.2) | Low–medium; reuse model, checker, and task | First fallback |
| Current violation reduction selects repairs that immediately stall or reverse | Compare repair actions using short reconstruction rollouts (D.3) | Medium; additional inference calls and budget accounting | Second fallback |
| Several repairable requirements repeatedly undo one another | Use persistent rule priorities to allocate repair actions (D.4) | Medium; needs multiple meaningful competing rules | Conditional alternative |
| Model reconstructs random masks well but fails on targeted repair masks | Train with a mixture of random and task-shaped masks (D.5) | Medium; retrain the small base model and repeat paired comparisons | Model-interface fallback |

Keep Sections 1–3 as the core proposal unless one of these branches is actually selected. If a branch is adopted, rewrite the main contribution around the implemented method and preserve the original method's results as a baseline or diagnostic.

### D.2 Sampled, stagnation-adaptive count-preserving repair

**Prior work.** BloGDiT uses blocked Gaussian denoising with changing block sizes for constraint optimization. SearchDiff draws model-guided candidates and performs discrete local refinement during denoising. Thus block resampling, changing block sizes, and candidate search are existing ingredients. [BloGDiT](https://arxiv.org/abs/2605.25129), [SearchDiff, Section 5](https://arxiv.org/html/2602.02727)

**Failure addressed.** With $b=8$, no assignment in the selected block may connect distant components. Increasing $b$ helps express larger moves, but exhaustive scoring costs $O(2^bL)$ per round. First inspect whether larger blocks actually admit improving moves on a small diagnostic subset; otherwise sampling more candidates will not fix the block design.

**Candidate method.** Retain count preservation but replace exhaustive enumeration with sampled candidates. For a block of size $b_B=|B|$, ordered as $1,\ldots,b_B$, define the count-conditioned product proposal

$$g_B(y\mid x)\propto\mathbf1\{\textstyle\sum_jy_j=k_B\}\prod_{j=1}^{b_B}\bar d_j(y_j).$$

This distribution can be sampled with a standard dynamic program. Let $F_j(s)$ be the probability that the first $j$ independent model predictions contain $s$ ones:

$$F_0(0)=1,\qquad F_0(s)=0\ (s\ne0),$$

$$F_j(s)=\bar d_j(0)F_{j-1}(s)+\bar d_j(1)F_{j-1}(s-1),$$

with out-of-range entries set to zero. Starting from remaining count $s=k_B$, sample backward using

$$\Pr(Y_j=1\mid\text{remaining count }s)=\frac{\bar d_j(1)F_{j-1}(s-1)}{F_j(s)},$$

then decrement $s$ if $Y_j=1$. Compute in a numerically stable representation. The table costs $O(b_Bk_B)$; each sampled assignment costs $O(b_B)$.

Draw $M$ candidates $Y^{(1)},\ldots,Y^{(M)}\sim g_B$. Select candidate index $a$ with probability

$$\Pr(a\mid Y^{(1:M)},x)=\frac{\exp\{-\beta V(x^{B\leftarrow Y^{(a)}})\}}{\sum_{c=1}^{M}\exp\{-\beta V(x^{B\leftarrow Y^{(c)}})\}}.$$

All candidates preserve count. Finite-$M$ resampling approximates the connectivity-tilted local distribution; it is not exact sampling from $q_B$ or the global constrained target. Candidate checking now costs $O(ML)$ instead of $O(2^{b_B}L)$, in addition to the dynamic program and model call.

Track the best observed penalty $V_{\min}^{(r)}=\min_{0\le u\le r}V(x^{(u)})$. If it has not decreased for $h$ rounds, increase the block-size cap along a small preselected ladder, such as $8,12,16$. Reset to the smallest cap after a new best penalty. This is an adaptive-neighborhood heuristic, not a convergence guarantee.

**Possible course contribution and overlap.** The specific combination is stagnation-triggered neighborhood growth with count-conditioned categorical candidates from a frozen masked model. The dynamic program, resampling principle, and adaptive neighborhoods are standard tools and must not be claimed as new. This is a scalability extension of our selected method, not an independent discovery of block diffusion.

**Minimal experiment.** On blocks small enough to enumerate, compare sampled and exact local reconstruction as $M$ varies. Then compare fixed-large, fixed-small, and adaptive blocks at matched wall time. Abandon the adaptive claim if the gain is explained entirely by more candidate checks.

### D.3 Short-horizon planning over repair actions

**Prior work.** HardFlow formulates continuous constrained sampling through trajectory optimization; ConicFlow uses receding-horizon control. Discrete search is already present in SearchDiff. DiVR learns an outcome verifier that decides when to regenerate blocks, and TABES uses a lookahead-inspired entropy objective. Lookahead-then-Verify also applies lookahead to grammar-constrained decoding. Therefore neither lookahead nor verifier-guided revision is new in discrete generation. [HardFlow](https://arxiv.org/abs/2511.08425), [ConicFlow](https://arxiv.org/abs/2610.14307), [DiVR](https://arxiv.org/html/2611.17320), [TABES](https://arxiv.org/abs/2602.00250), [Lookahead-then-Verify](https://arxiv.org/abs/2602.00612)

**Failure addressed.** A repair that reduces current violations may leave a difficult context for the next reconstruction. Alternatively, a useful bridge may require an intermediate move that leaves the component count unchanged.

**Candidate method.** Define a small action set $\mathcal U(x)$ containing alternative repair blocks or block-size choices. For each action $a$, simulate a first repair followed by a short, fixed continuation policy for horizon $H$ and $K$ rollout seeds. Let $X_H^{a,k}$ be the resulting layout, $E(a,k)$ the total number of edited cells, and $C(a,k)$ the actual inference/checker cost. Select

$$a^*\in\arg\min_{a\in\mathcal U(x)}\frac1K\sum_{k=1}^{K}\left[V(X_H^{a,k})+\alpha\frac{E(a,k)}{L}+\gamma C(a,k)\right],$$

where $\alpha,\gamma\ge0$ and the cost units are fixed before tuning. Execute only the selected rollout's first intervention, discard its simulated continuation, and replan from the new actual state. Use a fixed rule, such as the first rollout seed, to choose that first intervention after choosing $a^*$. Retain the main method's count-preserving action kernel if useful; an unrestricted reconstruction-and-count-correction kernel is also a possible action implementation.

**Possible course contribution and overlap.** Investigate exact-checker, short-horizon selection of *repair regions* on interacting constraints, without a learned outcome verifier or entropy-gradient controller. This is an adaptation of receding-horizon reasoning, not a reproduction of the continuous optimizers. A close comparison with SearchDiff, DiVR, and TABES is required before claiming the full combination differs. Our discrete policy inherits none of the continuous methods' control guarantees.

**Minimal experiment.** Hold action candidates fixed and compare immediate scoring ($H=1$) with $H=2$. Compare both with spending the same compute on additional independent repair attempts. Begin with two actions and one rollout per action; increase complexity only if the short horizon helps. This can replace the main research question if action selection, rather than joint reconstruction, proves to be the relevant bottleneck.

### D.4 Persistent constraint priorities for repair-action allocation

**Prior work.** Continuous Lagrangian Dual Flows evolves dual information alongside samples. ConicFlow refines constraint multipliers during inference. Discrete primal-dual guided decoding already modifies token logits using adaptive multipliers, and AdaDual adapts guidance through a minimum-KL constraint-cost formulation. Adaptive multipliers and adaptive guidance strength alone are occupied directions. [Lagrangian Dual Flows](https://arxiv.org/abs/2607.04513), [ConicFlow](https://arxiv.org/abs/2610.14307), [Primal-Dual Guided Decoding](https://arxiv.org/html/2605.09749), [AdaDual](https://arxiv.org/abs/2612.00816)

**Failure addressed.** Repairs alternate between competing requirements. This branch is appropriate only if the task has at least two remaining repairable requirements; with count enforced by support and connectivity as the only penalty, a single adaptive penalty is too close to existing guidance to justify a distinct contribution.

**Candidate method.** Keep count exact but add one justified task requirement, such as a perimeter upper bound $P_{\max}$. Define nonnegative residuals $g_1(x)=V(x)$ and $g_2(x)=\max\{0,P(x)-P_{\max}\}$, scaled consistently. For a candidate action $a$, estimate its post-reconstruction residuals and use

$$a_r\in\arg\min_a\left[\sum_{j=1}^{2}\lambda_j^{(r)}\widehat{\mathbb E}[g_j(X'_{a})]+\gamma C(a)\right].$$

After executing the action, update the persistent priorities by projected ascent,

$$\lambda_j^{(r+1)}=\operatorname{clip}_{[0,\lambda_{\max}]}\left(\lambda_j^{(r)}+\eta\,[g_j(x^{(r+1)})-\epsilon_j]\right).$$

Here $\eta>0$ is a step size and $\epsilon_j\ge0$ a target residual, normally zero for hard requirements. These are dual-inspired heuristic priorities for a state-dependent action process; this update does not establish dual optimality or constraint convergence.

**Possible course contribution and overlap.** Use persistent rule information to choose repair regions and distribute a finite edit/checker budget, rather than merely adding a token-logit bias. The contribution must include this action-allocation distinction. Replacing $\beta$ with one adaptive scalar is not enough.

**Minimal experiment.** Compare persistent priorities with uniform priorities and priorities recomputed from the current violations alone, using identical candidate actions and budgets. Measure repair cycles and each rule's satisfaction separately. This is lower priority because it expands the task and has substantial existing-method overlap.

### D.5 Repair-mask-aware training as a model-interface fallback

**Prior work.** MDiff4STR mixes several training mask patterns and includes token-replacement corruption to address inference/training mismatch in scene-text recognition. Thus matching training masks to inference masks and exposing the model to visible mistakes are existing ideas. BloGDiT likewise changes the training corruption process to support block-wise correction. [MDiff4STR, Sections 3.2–3.3](https://ojs.aaai.org/index.php/AAAI/article/download/37370/41332), [BloGDiT](https://arxiv.org/abs/2605.25129)

**Failure addressed.** The model succeeds on random held-out masks but reconstructs targeted geometric masks poorly. This is an interface issue: matching mask fraction in Section 2.5 does not match the spatial distribution of masked positions. It is distinct from inadequate candidate search.

**Candidate method.** Retrain the same small model with a mixture of independent masks and task-shaped block masks:

$$\nu_\omega(B\mid x^\star)=(1-\omega)\nu_{\mathrm{random}}(B)+\omega\nu_{\mathrm{shape}}(B\mid x^\star),\qquad 0\le\omega\le1,$$

$$\mathcal L_{\mathrm{mix}}(\theta)=\mathbb E_{x^\star,B\sim\nu_\omega}\left[-\sum_{i\in B}\log d_{\theta,i}(x_i^\star\mid M_Bx^\star,t_B)\right].$$

Use connected patches, narrow paths, and separated donor-like cells as geometric mask patterns. They are training examples chosen to resemble repair masks, not a claim to reproduce the exact state-dependent inference distribution. Train on the original data and keep target constraints as inference-time requirements. Do not silently add solver-generated feasible solutions or a newly labeled training corpus.

**Possible course contribution and overlap.** Study whether mask-shape-aware training makes the proposed invariant-preserving reconstruction useful on grid layouts. The adaptation must include the constraint-preserving operator and a measured mask-shape interaction; reproducing mixed-mask training alone is not a distinct contribution. This branch changes the project from a sampler-only intervention to a training-and-sampling study, which must be stated explicitly.

**Minimal experiment.** Use a $2\times2$ comparison: random-mask versus mixed-mask training, each paired with independent versus joint repair. Hold architecture, training examples, training budget, and inference budget fixed. Freeze each trained model for its paired inference comparisons. If both repair methods improve equally, report a training robustness result rather than attributing the gain to joint reconstruction.

### D.6 Methods retained as baselines rather than novelty fallbacks

- **Plain targeted remasking:** CDC already localizes violations and remasks affected regions. Use it as a credited baseline or ingredient, not a new method by itself. [CDC](https://arxiv.org/html/2605.16829)
- **Only change enforcement start time/frequency:** CDD already includes these ablations. A new task-specific comparison is possible, but schedule tuning alone is a weak replacement for the proposed contribution. [CDD, Appendix C](https://arxiv.org/html/2503.09790v3)
- **Generic SMC guidance:** discrete SMC guidance and debiasing already exist. Reproducing one can supply a valuable baseline, but adding particles alone is not a new transfer from continuous diffusion. [Debiasing Guidance with SMC](https://arxiv.org/abs/2502.06079)

Recommended fallback order: try D.2 if the issue is neighborhood size or enumeration cost; try D.3 if the issue is action selection. Use D.5 only after a measured mask-distribution failure, and consider D.4 only for a genuinely multi-constraint task. Record the diagnostic, selection decision, and failed main-method results so a pivot remains scientifically interpretable.
