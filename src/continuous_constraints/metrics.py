"""All-attempt feasibility, explicit finite subsets, and empirical distances."""
import numpy as np
from .constraints import Affine, Array


def wasserstein1(x: Array, y: Array) -> float:
    """Exact distance between two 1D empirical measures (unequal sizes allowed)."""
    x, y = np.sort(np.asarray(x).ravel()), np.sort(np.asarray(y).ravel())
    if not len(x) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('W1 requires nonempty finite samples')
    grid = np.sort(np.concatenate([x, y]))
    delta = np.diff(grid)
    cdf = np.searchsorted(x, grid[:-1], side='right')/len(x) - np.searchsorted(y, grid[:-1], side='right')/len(y)
    return float(delta@np.abs(cdf))


def _mean_absolute(x: Array, y: Array) -> float:
    y = np.sort(y)
    prefix = np.concatenate([[0.], np.cumsum(y, dtype=np.float64)])
    k = np.searchsorted(y, x)
    total = x*k-prefix[k] + prefix[-1]-prefix[k]-x*(len(y)-k)
    return float(total.sum()/(len(x)*len(y)))


def energy1(x: Array, y: Array) -> float:
    """Biased empirical energy distance (not squared-rooted), fixed Euclidean metric."""
    return max(0., 2*_mean_absolute(x,y)-_mean_absolute(x,x)-_mean_absolute(y,y))


def summarize(samples: Array, reference: Array, c: Affine, target_mean: Array,
              target_covariance: Array, tolerance: float) -> dict:
    finite = np.isfinite(samples).all(axis=1)
    x = samples[finite]
    n, nf = len(samples), len(x)
    result = {'attempts': n, 'finite': nf, 'nonfinite': n-nf,
              'nonfinite_fraction': (n-nf)/n, 'metric_population': 'all finite attempts; no feasibility filtering',
              'support': 'ambient Gaussian support is all R^d; no support-distance score'}
    residual = np.linalg.norm(c.residual(x), axis=1)
    feasible = int((residual <= tolerance).sum())
    result.update({'feasible_count': feasible, 'feasible_fraction_all_attempts': feasible/n,
                   'tolerance': tolerance})
    if not nf:
        result.update({key: None for key in ['residual_mean','residual_p99','residual_max',
                       'canonical_distance_mean','free_mean','free_variance','free_mean_error',
                       'free_variance_error','free_w1','free_energy','ambient_sliced_w1']})
        return result
    if c.Q.shape[1] != 1:
        raise ValueError('first-check metrics require one free coordinate')
    free, ref = c.free(x)[:,0], c.free(reference)[:,0]
    tm = float(c.free(target_mean[None])[0,0])
    tv = float((c.Q.T@target_covariance@c.Q)[0,0])
    # Fixed, declared directions; retain normal mismatch in ambient comparison.
    directions = np.array([[1.,0.],[0.,1.],[1.,1.],[1.,-1.]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    result.update({'residual_mean': float(residual.mean()), 'residual_p99': float(np.quantile(residual,.99)),
                   'residual_max': float(residual.max()), 'canonical_distance_mean': float(c.distance(x).mean()),
                   'free_mean': float(free.mean()), 'free_variance': float(free.var()),
                   'free_mean_error': float(free.mean()-tm), 'free_variance_error': float(free.var()-tv),
                   'free_w1': wasserstein1(free,ref), 'free_energy': energy1(free,ref),
                   'ambient_sliced_w1': float(np.mean([wasserstein1(x@a,reference@a) for a in directions])),
                   'variance_convention': 'population plug-in (ddof=0)',
                   'ambient_directions': directions.tolist()})
    return result


def paired_intervals(methods: dict[str, Array], reference: Array, c: Affine,
                     rng: np.random.Generator, repeats: int) -> dict:
    """Paired source resampling; reference fixed, training/extra-noise uncertainty excluded."""
    if repeats == 0:
        return {'status': 'disabled; no comparison confidence intervals'}
    baseline = methods['M1']
    ref = c.free(reference)[:,0]
    out = {}
    # Missing rows are never silently removed to obtain a favorable interval.
    if any(not np.isfinite(x).all() for x in methods.values()):
        return {'status': 'undefined: nonfinite attempt in paired population'}
    draws = {key: [] for key in methods if key != 'M1'}
    for _ in range(repeats):
        index = rng.integers(0, len(baseline), len(baseline))
        base = wasserstein1(c.free(baseline[index])[:,0], ref)
        for key in draws:
            draws[key].append(wasserstein1(c.free(methods[key][index])[:,0],ref)-base)
    for key, values in draws.items():
        out[key+'_minus_M1_free_W1'] = np.quantile(values,[.025,.975]).tolist()
    return {'status': 'descriptive paired percentile bootstrap', 'repeats': repeats,
            'population': 'paired initial indices including each fixed F0 random path',
            'limitations': 'reference fixed; excludes new F0 streams and training uncertainty; no multiplicity correction',
            'intervals_95_percent': out}
