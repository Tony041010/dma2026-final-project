# Why finite alternating endpoint correction fails, and what repairs it

## Target and two distinct error sources

The target remains the true Gaussian data conditional given x1=x2=2, interpreted
as the zero-width Euclidean residual-tube limit. For the rho=.9 paired covariance,
its free coordinates have mean (1.8,1.8), covariance .19 I. The rotated constraints
change only representation. Feasibility, affine conditional support and tangent
fidelity are reported separately. The learned velocity model is evaluated against this analytic target.

There are two independent questions:

1. Does the split solver approximate the joint Euclidean projection accurately
   enough before the next model query?
2. Does the surrounding endpoint-reinterpolation sampler generate the conditional
   law even if every projection is exact?

Fixing the split solver recovers joint M3, which retains the surrounding
sampler’s conditional bias.

## 1. Small angles make the normal residual decay slowly

Translate a feasible point p to the origin. Let N_i be the normal projector for
family i, P_i=I-N_i, and F=P_2 P_1 one complete sweep. The free tangent space is
fixed by F. On the two-dimensional joint normal plane, E=P_2 P_1 has rank one,
with eigenvalues 0 and q=(n1^T n2)^2=cos²(theta), for unit normals n1,n2.
Consequently E²=qE. If z1=F(d), then subsequent fixed-input normal errors satisfy

```text
z_(j+1)-P_joint(d) = q (z_j-P_joint(d)),   j >= 1.
```

At 5 degrees q=.9924038765. Seven additional sweeps retain about 94.8% of the
normal error left after the first sweep. A fixed eight-sweep budget therefore
has little chance of accurate projection for near-parallel families. Reducing
supplied residuals is also misleading: a small smallest singular value converts
a small residual into a potentially large distance to the intersection.

Our residual-adaptive baseline uses the conservative, geometry-only bound

```text
||z-P_joint(z)|| <= ||A_normalized z-b_normalized|| / sigma_min(A_normalized).
```

Every residual
evaluation, active sample, family solve and cap exhaustion is counted. The main
comparison caps it at 256 sweeps per endpoint. A separate fixed-input unit check
with 4096 sweeps verifies its converged limit at 5 degrees.

## 2. Later model queries transfer normal error into free coordinates

Write D_t(x)=B_t x for the zero-mean Gaussian oracle, where

```text
B_t = t Sigma [(1-t)^2 I+t^2 Sigma]^-1.
```

Let x_n^S and x_n^J be split and joint M3 states sharing the same original source.
Set delta_n=x_n^S-x_n^J and e_n=F_S(D_t(x_n^S))-P_joint(D_t(x_n^S)). Then

```text
delta_(n+1) = s P_T B_t delta_n + s e_n,
P_T delta_(n+1) = s P_T B_t (P_T delta_n + P_N delta_n).
```

Here P_T and P_N are the joint tangent/normal projectors. e_n is normal, so it
cannot alter the current corrected endpoint's tangent coordinates directly.
It alters a later model input, where B_t can mix normal and tangent coordinates.
For our paired covariance, the normal-to-tangent block is k(t,rho) I, with

```text
a = (1-t)^2
k(t,rho) = t rho a / [(a+t^2)^2-t^4 rho^2].
```

This is zero for rho=0 and nonzero at interior times for rho>0. Unit checks verify
the formula and the observed query perturbation directly. The independence control
is therefore essential: it removes the feedback mechanism while retaining the
same difficult projection geometry and the surrounding sampler’s variance distortion.

A terminal joint projection removes the remaining normal error. It preserves
any tangent error accumulated through those earlier queries. This explains why
postprocessing can make every sample feasible without fixing its distribution.

## 3. A targeted geometric repair

For exactly two independent affine hyperplanes, compute two full sweeps and set

```text
z1 = F(d)
z2 = F(z1)
z_acc = z1 + (z2-z1)/(1-q).
```

Since z2-p=q(z1-p), z_acc=p=P_joint(d) in exact arithmetic. Tangent coordinates
are unchanged. The implementation normalizes the supplied normals and computes
1-q as ||n1-(n1^T n2)n2||² to avoid subtracting nearly equal scalars. It rejects
numerically parallel normals. Roundoff is amplified by 1/sin²(theta). Default experiments keep float64 projection states.

The repair reads only constraint normals/rhs and the endpoint. It uses four
family projections, two population sweeps and one extrapolation per endpoint.
It resets at each new endpoint. For these small constraints, the available direct
joint solve remains a strong and usually cheaper control.

This is a specialization of established acceleration.
[Bauschke et al. (2003), Definition 3.1 and the paragraph before Definition 3.2](https://cdn.blot.im/blog_ae8712159a464c2587bb10e2e0b396cc/folder/v-ba72a2a8/Files/papers/025.pdf)
explicitly discuss acceleration after an initial sweep and finite convergence for
two lines in the normal plane. [Pang (2014), Algorithm 2.5](https://arxiv.org/pdf/1406.4012)
uses remembered supporting hyperplanes and small intersection projections. Our scalar angle
formula applies to two affine hyperplanes.

## 4. Fixing the surrounding stochastic sampler is separate

Even with exact projection, M3 reuses the original source and inserts conditional
endpoint means as if they were clean endpoints. For rho=0 its free scalar update
has the exact recurrence

```text
alpha_0=1,
alpha_(n+1)=(1-s)+s [t/((1-t)^2+t^2)] alpha_n,
x_free_final=alpha_N xi_free.
```

The resulting variance alpha_N² need not be the target variance 1. Hence geometric
repair alone can still leave a feasible but overdispersed conditional law.

The existing F0 comparator introduces local uncertainty and refreshes the source.
For any exact affine Euclidean projector P,

```text
P(d+nu eta) = P(d)+nu P_T eta,
eta,epsilon independent N(0,I), fresh at every step,
x_next=(1-s)epsilon+s P(d+nu eta).
```

Thus replacing P with the exact two-sweep accelerated operator recovers the same
declared affine F0 update without constructing its tangent noise via a joint null
basis. It uses only family operations and constraint angles. Using finite eight
sweeps instead is explicitly an approximate local-conditioning ablation.
The geometry repair and uncertainty/refresh changes are evaluated separately.
[FLOWER v2, equations 10–13 and Algorithm 1](https://arxiv.org/html/2509.26287v2)
is the source of F0’s uncertainty-and-refresh construction. The composition
recovers the affine F0 update and retains its local Gaussian approximation.

## Falsifiable checks

- If accelerated M3 differs substantially from joint M3, the repair or numerical
  implementation is wrong on this affine problem.
- If accelerated F0 differs substantially from joint F0 under paired noise, its
  stochastic projection implementation is wrong here.
- If rho=0 still shows extra tangent error from finite splitting under the exact
  oracle, the feedback explanation is incomplete or the implementation is wrong.
- If repairing geometry alone matches the true conditional, the claimed separate
  sampler bias is unsupported in that setting.
- If acceleration does not improve actual cost/fidelity over finite or capped
  residual sweeps, retain that outcome and its cost. Include the direct joint solve
  in every comparison.
