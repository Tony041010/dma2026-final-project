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
    return endpoint_sampler(oracle, source, steps, batch, constraint, eta_rng, epsilon_rng,
                            trace_count, correction=correction)


def endpoint_sampler(oracle: Velocity, source: Array, steps: int, batch: int, constraint: Affine,
                     eta_rng: np.random.Generator | None, epsilon_rng: np.random.Generator | None,
                     trace_count: int = 8, *, repeats: int = 1,
                     correction: Callable[[Array, int, Cost], Array] | None = None) -> SampleResult:
    """Factorial FM update. None disables endpoint noise or reuses the initial source.

    Each grid interval has repeats-1 same-time project/renoise updates before
    advancing. Counts include every model evaluation and final unused epsilon.
    """
    validate(source, steps, batch)
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be a positive integer')
    if eta_rng is not None and eta_rng is epsilon_rng:
        raise ValueError('use separate eta and epsilon generators')
    cost = Cost(steps=steps*repeats)
    start = perf_counter()
    x = source.copy()
    trace = Trace(source, constraint, trace_count)
    for j in range(steps*repeats):
        t = (j // repeats) / steps
        s = ((j+1) // repeats) / steps
        d = x + (1-t)*evaluate(oracle, x, t, batch, cost)
        # Independent role streams preserve pairing when either factor is disabled.
        if eta_rng is not None:
            eta = eta_rng.standard_normal(source.shape).astype(source.dtype)
            cost.normal_draws += source.size
        if correction is None:
            z = project(constraint, d, batch, cost)
            if eta_rng is not None:
                z += uncertainty(t)*(eta@constraint.null_projector.T)
        else:
            # With exact affine P, P(d+nu eta)=P(d)+nu P_null eta.
            # Finite sweeps can leave normal noise in the endpoint.
            raw = d if eta_rng is None else d + uncertainty(t)*eta
            z = correction(raw, batch, cost)
        epsilon = source
        if epsilon_rng is not None:
            epsilon = epsilon_rng.standard_normal(source.shape).astype(source.dtype)
            cost.normal_draws += source.size
        x = (1-s)*epsilon + s*z
        trace.add(s, x, d, z, query_time=t)
    cost.wall_seconds = perf_counter()-start
    return SampleResult(x, cost, trace.arrays())
