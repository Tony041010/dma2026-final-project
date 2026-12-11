# Reference mathematics and controls

[Documentation map](../README.md)

These definitions support the active specification and experiment controls. Use float64 for initial
reference algebra, stable solves, and explicit rank/condition-number checks.
Index coordinates from 1 in equations and document any zero-based code indexing.

## 1. Affine Gaussian conditional

For `X ~ N(mu,Sigma)`, SPD Sigma, full-row-rank `A in R^(kxd)`, let:

```text
G = A Sigma A^T
K = Sigma A^T solve(G, I)
mu_c = mu + K (b - A mu)
Sigma_c = Sigma - K A Sigma.
```

Use solve-based expressions. Sigma_c is singular
in the ambient space. Let Q have orthonormal columns spanning `null(A)` and
`x_ref` satisfy `Ax_ref=b`; sample in free coordinates with mean
`Q^T(mu_c-x_ref)` and covariance `Q^T Sigma_c Q`, then map back as `x_ref+Qz`.
Symmetrize roundoff-level covariance asymmetry, diagnose genuinely negative
spectra and check `A Sigma_c ~ 0`.
Direct conditional samples are R0 and use privileged true data parameters.

### Euclidean terminal projection

```text
K_E = A^T solve(A A^T, I)
P_E(X) = X + K_E(b - A X)
E[P_E(X)] = mu + K_E(b - A mu)
Cov[P_E(X)] = (I-K_E A) Sigma (I-K_E A)^T.
```

This is generally a different Gaussian from the conditional, despite exact
feasibility. In the bivariate example with `U=b`, projected V has mean 0,
variance 1; the conditional mean/variance are `rho*b`, `1-rho^2`.
Their one-dimensional population squared Wasserstein-2 distance is
`(rho*b)^2 + (1-sqrt(1-rho^2))^2`. This formula provides a predictable Gaussian
bias curve.

### Known covariance-aware sample correction (R1)

For an unconditional draw X use:

```text
T(X) = X + Sigma A^T solve(A Sigma A^T, b - A X).
```

T(X) has exactly the Gaussian conditional law and satisfies the constraint.
This is the classical Gaussian conditioning/Matheron update. A primary reference for its sampling form is
[Wilson et al., 2020, Theorem 1](https://proceedings.mlr.press/v119/wilson20a.html).
Its exactness requires the correct covariance and a true Gaussian input law;
a learned approximate draw or global mixture covariance removes that guarantee.
Known moments, a training-fitted covariance, and denoiser-derived local covariance
are different information settings and must have separate labels.

## 2. Gaussian mixture reference

For components `(pi_j,mu_j,Sigma_j)` and the same A,b, define
`G_j=A Sigma_j A^T`. Conditional component probabilities are proportional to

```text
pi_j * GaussianDensity(b; A mu_j, G_j).
```

Compute and normalize log weights. Each component has the conditional mean and
covariance from Section 1; sample a component with the UPDATED weights, then its
conditional law. Reusing the original pi_j and projecting each component is
incorrect in general. Fix the tube/residual convention and check full-rank G_j.
An independent reference pool has its own seeds. A finite-width unconditional
rejection check is only an approximate cross-check and needs width sensitivity.

## 3. Analytic unconditional FM endpoint and velocity

For a Gaussian component and independent `X0 ~ N(0,I)`:

```text
V_j(t) = (1-t)^2 I + t^2 Sigma_j
D_j(x,t) = mu_j + t Sigma_j solve(V_j(t), x - t mu_j)
v_j(x,t) = mu_j + (t Sigma_j - (1-t) I) solve(V_j(t), x - t mu_j).
```

Check `D_j = x+(1-t)v_j` for interior times. The direct velocity expression avoids
an unstable division by `1-t`. For the unconditional mixture:

```text
gamma_j(x,t) proportional to pi_j * GaussianDensity(x; t mu_j, V_j(t))
D*(x,t) = sum_j gamma_j D_j(x,t)
v*(x,t) = sum_j gamma_j v_j(x,t).
```

Use stable log responsibilities. At t=0, D* is the unconditional data mean.
The formulas describe unconditional path posteriors. A conditional-data oracle built from R0's law is a privileged additional
control; do not substitute it for the unconditional oracle in the main comparison.

For a single Gaussian, an exact unconditional endpoint map for this independent
isotropic-source path is `mu + Sigma^(1/2) xi`, using the symmetric PSD square
root. It checks vanilla ODE integration at time one. A Gaussian mixture's vector
field is analytic but its integrated flow is not declared analytically solvable;
refine the numerical solver and compare distributions to known direct draws.

## 4. Angle representation and actual geometric error

Canonical conditions are `x1=b1, x2=b2` in d=4. Replace their representation with
normals `e1` and `cos(theta)e1+sin(theta)e2`, with correspondingly transformed rhs.
For nonzero theta these define the SAME affine set and normalized conditional.
The canonical Euclidean distance is `sqrt((x1-b1)^2+(x2-b2)^2)` regardless of
supplied residual scaling. Record both supplied and canonical residuals.

Correlate constrained/free coordinates in Sigma. A simple proposed SPD family
pairs coordinates (1,3) and (2,4) with correlation rho and unit variances; its
eigenvalues are `1-rho` and `1+rho`. At rho=0 the independence control is deliberate.
For rho>0 the conditional tangent law is affected by the observed coordinates.

A finite S-sweep map need not be feasible or idempotent. Check exact per-family
projectors separately and convergence of the composition as S increases.
Dykstra's correction vectors belong to one fixed projection problem. Keeping
those vectors after the endpoint input changes requires a new algorithm analysis.

## 5. Population Gaussian metrics versus sample estimates

For known Gaussian laws use

```text
W2^2 = ||mu_1-mu_2||^2
       + tr(Sigma_1+Sigma_2 - 2 sqrt(sqrt(Sigma_1) Sigma_2 sqrt(Sigma_1))).
```

The formula permits PSD singular covariances with appropriate square roots.
For learned/nonlinear outputs, replacing the law by fitted Gaussian moments
creates a Gaussian moment diagnostic. Pair it with sample
metrics and reference-versus-reference floors. Report residuals alongside tangent
metrics; discarding constrained coordinates alone can conceal infeasibility.
Histogram TV depends on bins; empirical W1 estimates population W1 from samples.

## 6. Sphere support and nonlinear tubes

For uniform S^2 conditioned on z=c, |c|<1, draw an independent uniform angle and
set `(x,y,z)=(sqrt(1-c^2)cos(phi), sqrt(1-c^2)sin(phi), c)`. Orthogonal plane
projection preserves the original x,y, whose radius is random; azimuth stays
uniform. The output is not concentrated on the correct circle. A sphere-aware
radial correction to its target radius recovers uniform angle in this symmetric
case and is therefore a strong privileged illustration control.

For ambient full-density nonlinear cases the coarea factor is
`sqrt(det(J_C J_C^T))`. Fix the actual residual tube, not only the feasible set.
Constant nonsingular linear residual transforms have constant volume factors
that cancel in the regular zero-width conditional. State-dependent transforms
can have nonconstant factors along the set and alter its weighting. Tube-based
references require declared norm, width, acceptance, effective sample size,
independent seeds, and width-refinement sensitivity; call them approximate.

## 7. What terminal split projection can change in the affine case

Let all affine family rows belong to the row space of the canonical stacked A,
and let the families have the same nonempty intersection. Every Euclidean family
correction lies in `range(A^T)`. For a fixed endpoint d and any finite composition
F of these family projectors, with joint orthogonal projector P_A:

```text
Q^T F(d) = Q^T d
P_A(F(d)) = P_A(d).
```

The first identity follows from `Q^T A^T=0`; the second from the joint projector
annihilating any added normal correction. Thus standalone terminal splitting
changes feasibility but not tangential coordinates, and a subsequent exact joint
projection removes its difference entirely. This elementary identity is a
control for Euclidean projections and fixed affine families.

Inside an iterative sampler the normal error changes later model queries. For
query perturbation `delta_x=t_next*e_N`, a first-order tangent perturbation of the
next endpoint prediction is `Q^T J_D(x,t) delta_x`. For a Gaussian oracle,
`J_D=t Sigma solve(V(t),I)`, known analytically. This provides a way to diagnose
normal-to-tangent feedback. It is an analysis tool; using a joint solution to
measure e_N is privileged diagnostic access, with its own projection cost.
MAFM, MintFlow, and covariance-guidance work must be checked before claiming
novelty for a derivative-based feedback diagnostic or adaptation.
