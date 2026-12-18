"""Paired 4D ablations using the existing endpoint sampler and projection backends."""
import numpy as np
from .angle_metrics import directions
from .flower import endpoint_sampler

FACTORS = ('fixed', 'eta', 'fresh', 'both')
BACKENDS = ('joint', 'split8', 'accelerated')


def factorial(velocity, source, config, constraint, split8, accelerated, rng, secondary):
    """A role generator restarts for every method. Disabled streams consume no draws."""
    results, settings, comparisons = {}, {}, []
    grids = [(config.steps, 1, '')]
    if secondary:
        grids.extend([(32, 1, '-32x1'), (32, 2, '-32x2')])
    for steps, repeats, suffix in grids:
        for factor in FACTORS:
            noisy = factor in ('eta', 'both')
            fresh = factor in ('fresh', 'both')
            if suffix and not fresh:
                continue
            for backend, correction in zip(BACKENDS, (None, split8, accelerated)):
                key = f'{factor}-{backend}{suffix}'
                settings[key] = dict(endpoint_noise=noisy, refresh=fresh, projector=backend,
                                     grid_steps=steps, repeats=repeats)
                results[key] = endpoint_sampler(
                    velocity, source, steps, config.batch, constraint,
                    rng(4) if noisy else None, rng(5) if fresh else None,
                    config.trace_count, repeats=repeats, correction=correction)
            comparisons.append((f'{factor}-accelerated{suffix}', f'{factor}-joint{suffix}'))
    return results, settings, comparisons


def refresh_intervals(outputs: dict, reference: np.ndarray, repeats: int, seed: int) -> dict:
    """Percentile CIs for refresh on minus off, pairing all four cells by source index.

    The 10k reference has an integer number of order statistics per 2k sample.
    Sorting once per resampled projection gives exact empirical 1D W1.
    """
    if not repeats:
        return {'status': 'disabled'}
    n = len(outputs['fixed-joint'])
    if len(reference) % n:
        raise ValueError('bootstrap requires a reference count divisible by sample count')
    axes = directions(2).T
    ref = np.sort(reference[:, 2:] @ axes, axis=0).reshape(n, -1, axes.shape[1])
    intervals = {}
    for backend in BACKENDS:
        points = [outputs[f'{f}-{backend}'] for f in FACTORS]
        if any(not np.isfinite(x).all() for x in points):
            intervals[backend] = {'status': 'undefined: nonfinite attempts retained'}
            continue
        projected = [x[:, 2:] @ axes for x in points]
        def scores(ix):
            return np.array([np.abs(np.sort(x[ix], axis=0)[:, None, :] - ref).mean()
                             for x in projected])
        rng = np.random.default_rng(seed)
        draws = np.array([scores(rng.integers(n, size=n)) for _ in range(repeats)])
        contrasts = draws[:, 2:] - draws[:, :2]
        effects = np.column_stack((contrasts, contrasts[:, 1]-contrasts[:, 0]))
        intervals[backend] = dict(zip(('fresh-fixed', 'both-eta', 'interaction'),
                                      np.quantile(effects, [.025, .975], axis=0).T))
    return {'status': 'paired percentile 95%, fixed reference, one training seed, no multiplicity adjustment',
            'repeats': repeats, 'seed': seed, 'refresh_delta_free_sliced_w1': intervals}
