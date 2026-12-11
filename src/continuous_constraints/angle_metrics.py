"""Fixed 4D ambient / 2D canonical tangent diagnostics; no validity filtering."""
import numpy as np
from .constraints import Affine, Array
from .gaussian import psd_root
from .metrics import wasserstein1, energy1


def directions(dimension: int) -> Array:
    if dimension == 2:
        t = np.arange(16)*np.pi/16
        return np.column_stack([np.cos(t), np.sin(t)])
    rows = list(np.eye(dimension))
    for i in range(dimension):
        for j in range(i+1, dimension):
            for sign in [-1, 1]:
                row = np.zeros(dimension)
                row[i], row[j] = 1., sign
                rows.append(row/np.sqrt(2))
    return np.array(rows)


def sliced_w1(x: Array, y: Array) -> float:
    return float(np.mean([wasserstein1(x@a, y@a) for a in directions(x.shape[1])]))


def moment_w2(mean: Array, cov: Array, target_mean: Array, target_cov: Array) -> float:
    root = psd_root(target_cov)
    square = np.sum((mean-target_mean)**2) + np.trace(cov+target_cov-2*psd_root(root@cov@root))
    return float(np.sqrt(max(0., square)))


def summarize_angle(samples: Array, reference: Array, canonical: Affine, supplied: Affine,
                    target_mean: Array, target_cov: Array, tolerance: float) -> dict:
    finite = np.isfinite(samples).all(axis=1)
    x = samples[finite]
    out = dict(attempts=len(samples), finite=int(finite.sum()), nonfinite=int((~finite).sum()),
               metric_population='all finite attempts; no feasibility filtering', tolerance=tolerance,
               support='SPD Gaussian has full ambient support; conditional support is the fixed affine plane')
    if not len(x):
        out.update(canonical_feasible_fraction=0., supplied_feasible_fraction=0.,
                   canonical_distance_mean=None, supplied_residual_mean=None, free_mean=None,
                   free_covariance=None, free_sliced_w1=None, free_sliced_energy=None,
                   ambient_sliced_w1=None, free_moment_w2=None)
        return out
    normal = canonical.distance(x)
    residual = np.linalg.norm(supplied.residual(x), axis=1)
    f, r = x[:,2:], reference[:,2:]
    cov = (f-f.mean(0)).T@(f-f.mean(0))/len(f)
    out.update(canonical_feasible_fraction=float(np.sum(normal<=tolerance)/len(samples)),
               supplied_feasible_fraction=float(np.sum(residual<=tolerance)/len(samples)),
               canonical_residual_mean=float(np.linalg.norm(canonical.residual(x),axis=1).mean()),
               canonical_distance_mean=float(normal.mean()), canonical_distance_max=float(normal.max()),
               canonical_distance_p99=float(np.quantile(normal,.99)), supplied_residual_mean=float(residual.mean()),
               supplied_residual_max=float(residual.max()), free_mean=f.mean(0), free_covariance=cov,
               free_mean_error_norm=float(np.linalg.norm(f.mean(0)-target_mean[2:])),
               free_covariance_error_fro=float(np.linalg.norm(cov-target_cov[2:,2:])),
               free_sliced_w1=sliced_w1(f,r),
               free_sliced_energy=float(np.mean([energy1(f@a,r@a) for a in directions(2)])),
               free_moment_w2=moment_w2(f.mean(0),cov,target_mean[2:],target_cov[2:,2:]),
               ambient_sliced_w1=sliced_w1(x,reference))
    return out


def paired_angle_intervals(outputs: dict[str, Array], reference: Array, repeats: int, seed: int, baseline: str = 'M3-base') -> dict:
    """Pair by source index; conditional on reference and saved F0 paths."""
    if not repeats:
        return {'status':'disabled'}
    if any(not np.isfinite(x).all() for x in outputs.values()):
        return {'status':'undefined: nonfinite attempts retained'}
    rng = np.random.default_rng(seed)
    values = {k:[] for k in outputs if k != baseline}
    for _ in range(repeats):
        ix = rng.integers(len(outputs[baseline]),size=len(outputs[baseline]))
        base = sliced_w1(outputs[baseline][ix,2:],reference[:,2:])
        for key in values:
            values[key].append(sliced_w1(outputs[key][ix,2:],reference[:,2:])-base)
    return {'status':'paired percentile bootstrap, difference from '+baseline, 'baseline':baseline, 'repeats':repeats,
            'limitations':'fixed references and F0 paths; excludes new streams/training seeds; no multiplicity correction',
            'free_sliced_w1_difference_95':{k:np.quantile(v,[.025,.975]) for k,v in values.items()}}
