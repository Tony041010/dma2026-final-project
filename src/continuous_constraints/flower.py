"""F0: FLOWER 2509.26287v2 §3/Algorithm 1, declared noiseless affine limit.

Only local isotropic uncertainty is used; no true Gaussian covariance is read.
See docs/archive/PILOT.md. Exact local conditioning is not exact global sampling.
"""
from time import perf_counter
from typing import Callable
import numpy as np
from .accounting import Cost
from .constraints import Affine, Array
from .sampling import SampleResult, Trace, Velocity, evaluate, project, validate


def uncertainty(t: float) -> float:
    if not 0 <= t < 1:
        raise ValueError('F0 query time must be in [0,1)')
    return (1-t)/np.sqrt(t*t+(1-t)**2)


def noisy_local(d: Array, c: Affine, t: float, sigma: float) -> tuple[Array, Array]:
    """Positive-noise local substep ONLY, for checking its affine limit.

    Null/row-space decomposition avoids subtracting nearly equal covariances.
    This helper is not a noisy-posterior experimental sampler.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    nu2 = uncertainty(t)**2
    gram = sigma*sigma*np.eye(len(c.b), dtype=d.dtype) + nu2*c.gram
    mean = d + nu2*np.linalg.solve(gram, (c.b-d@c.A.T).T).T@c.A
    covariance = nu2*c.null_projector + nu2*sigma*sigma*c.A.T @ np.linalg.solve(gram, c.normal_gain.T)
    return mean, (covariance+covariance.T)/2


def flower(oracle: Velocity, source: Array, steps: int, batch: int, constraint: Affine,
           eta_rng: np.random.Generator, epsilon_rng: np.random.Generator,
           trace_count: int = 8, *,
           correction: Callable[[Array, int, Cost], Array] | None = None) -> SampleResult:
    """gamma=1. Independent eta and refreshed epsilon on every iteration."""
    validate(source, steps, batch)
    if eta_rng is epsilon_rng:
        raise ValueError('use separate eta and epsilon generators')
    cost = Cost(steps=steps)
    start = perf_counter()
    x = source.copy()
    trace = Trace(source, constraint, trace_count)
    for i in range(steps):
        t, s = i/steps, (i+1)/steps
        d = x + (1-t)*evaluate(oracle, x, t, batch, cost)
        mean = project(constraint, d, batch, cost) if correction is None else None
        # Whole-population draws make results independent of oracle batching.
        eta = eta_rng.standard_normal(source.shape).astype(source.dtype)
        epsilon = epsilon_rng.standard_normal(source.shape).astype(source.dtype)
        cost.normal_draws += 2*source.size
        if correction is None:
            z = mean + uncertainty(t)*(eta@constraint.null_projector.T)
        else:
            # For exact affine P, P(d+nu eta)=P(d)+nu P_null eta.
            # Finite splitting is an explicitly approximate local conditioning ablation.
            z = correction(d+uncertainty(t)*eta,batch,cost)
        x = (1-s)*epsilon + s*z
        trace.add(s, x, d, z, query_time=t)
    cost.wall_seconds = perf_counter()-start
    return SampleResult(x, cost, trace.arrays())
