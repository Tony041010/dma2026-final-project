"""Sample-level diversity and reference-distribution comparisons at fixed area.

Vendi: Friedman & Dieng, https://arxiv.org/abs/2210.02410
MMD: Gretton et al., https://jmlr.org/papers/v13/gretton12a.html
Coverage: adapted from Naeem et al., https://proceedings.mlr.press/v119/naeem20a.html
Our coverage uses closed kNN balls (ties occur on discrete grids); calibrate it
against independent reference samples rather than assuming a universal optimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_audit import describe

SHAPE_FEATURES = ("perimeter_per_area", "compactness", "thin_cell_fraction", "interior_cell_fraction",
                  "articulation_fraction", "bottleneck_severity", "holes_per_area",
                  "largest_hole_per_area", "bbox_fill", "log_aspect_ratio")


def hamming_diversity(grids: np.ndarray) -> float | None:
    if len(grids) < 2:
        return None
    ones = grids.reshape(len(grids), -1).sum(axis=0).astype(float)
    return float(2 * (ones * (len(grids) - ones)).sum() / (len(grids) * (len(grids) - 1) * grids[0].size))


def shape_vectors(grids: np.ndarray) -> np.ndarray:
    """Ten interpretable shape features; position and orientation are excluded.

    Must receive nonempty connected grids, since graph cut features refer to one
    component. Shape-feature fidelity supplements, but cannot replace, raw-grid
    distribution comparisons: many different shapes share these descriptors.
    """
    rows = []
    for grid in grids:
        record = describe(grid)
        if not record["connected"]:
            raise ValueError("Shape diversity expects connected layouts")
        area = record["area"]
        rows.append([record["perimeter"] / (4 * area), record["compactness"],
                     record["thin_cell_fraction"], record["interior_cell_fraction"],
                     record["articulation_fraction"], record["bottleneck_severity"],
                     record["holes"] / area, record["largest_hole_area"] / area,
                     record["bbox_fill"], np.log(record["covariance_aspect_ratio"])])
    return np.array(rows, dtype=float).reshape(len(grids), len(SHAPE_FEATURES))


def squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.maximum((left ** 2).sum(1)[:, None] + (right ** 2).sum(1)[None, :] - 2 * left @ right.T, 0)


def vendi(kernel: np.ndarray) -> float:
    """Effective number of distinct samples; kernel must be PSD with unit diagonal."""
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or not len(kernel):
        raise ValueError("Expected a nonempty square similarity matrix")
    if not np.allclose(kernel, kernel.T) or not np.allclose(np.diag(kernel), 1):
        raise ValueError("Similarity must be symmetric with unit diagonal")
    eigenvalues = np.linalg.eigvalsh(kernel / len(kernel))
    if eigenvalues.min() < -1e-8:
        raise ValueError("Similarity matrix must be positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0)
    eigenvalues /= eigenvalues.sum()
    positive = eigenvalues[eigenvalues > 1e-14]
    return float(np.exp(-np.sum(positive * np.log(positive))))


def mmd_unbiased(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray) -> float:
    """Unbiased MMD-squared estimator; negative finite-sample values are retained."""
    n, m = len(kxx), len(kyy)
    if min(n, m) < 2:
        raise ValueError("MMD requires at least two samples from each set")
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def reference_coverage(reference_distances: np.ndarray, cross_distances: np.ndarray, k: int = 5) -> float:
    """Fraction of reference kNN closed balls containing at least one generated point."""
    distances = reference_distances.copy()
    np.fill_diagonal(distances, np.inf)
    radius = np.partition(distances, min(k, len(distances) - 1) - 1, axis=1)[:, min(k, len(distances) - 1) - 1]
    return float(np.mean(cross_distances.min(axis=1) <= radius + 1e-12))


@dataclass
class Calibration:
    grid_shape: tuple[int, int]
    area: int
    pixel_bandwidth: float
    shape_mean: np.ndarray
    shape_scale: np.ndarray
    shape_bandwidth: float

    @classmethod
    def fit(cls, grids: np.ndarray) -> "Calibration":
        if len(grids) < 2 or len(np.unique(grids.sum((1, 2)))) != 1:
            raise ValueError("Calibration needs >=2 connected grids of the same area")
        flat = grids.reshape(len(grids), -1).astype(float)
        pixel_distance = squared_distances(flat, flat) / grids[0].size
        positive = pixel_distance[np.triu_indices(len(grids), 1)]
        positive = positive[positive > 1e-12]
        bandwidth = float(np.median(positive)) if len(positive) else 1.0
        shape = shape_vectors(grids)
        mean, scale = shape.mean(0), shape.std(0)
        scale[scale < 1e-8] = 1
        normalized = (shape - mean) / scale
        distances = squared_distances(normalized, normalized)
        upper = distances[np.triu_indices(len(grids), 1)]
        upper = upper[upper > 1e-12]
        return cls(tuple(grids.shape[1:]), int(grids[0].sum()), bandwidth, mean, scale,
                   float(np.median(upper)) if len(upper) else 1.0)

    def as_dict(self) -> dict:
        return {"grid_shape": list(self.grid_shape), "area": self.area,
                "pixel_bandwidth": self.pixel_bandwidth, "shape_features": list(SHAPE_FEATURES),
                "shape_mean": self.shape_mean.tolist(), "shape_scale": self.shape_scale.tolist(),
                "shape_bandwidth": self.shape_bandwidth,
                "kernel": "exp(-squared_distance / bandwidth); pixel distance is normalized Hamming"}


def compare_sets(samples: np.ndarray, reference: np.ndarray, calibration: Calibration,
                 sample_size: int = 64, seed: int = 0) -> dict:
    """Compare matched-size independent subsets using validation-frozen kernels.

    Insufficient valid samples yield an explicit unavailable result, not an
    inflated diversity score from changing the requested sample size per method.
    """
    if sample_size < 2:
        raise ValueError("Comparison sample_size must be at least two")
    if min(len(samples), len(reference)) < sample_size:
        return {"status": "insufficient_valid_samples_or_reference", "sample_size": sample_size,
                "available_samples": len(samples), "available_reference": len(reference)}
    sample_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    reference_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    samples = samples[sample_rng.choice(len(samples), sample_size, replace=False)]
    reference = reference[reference_rng.choice(len(reference), sample_size, replace=False)]
    for values in (samples, reference):
        if values.shape[1:] != calibration.grid_shape or not (values.sum((1, 2)) == calibration.area).all():
            raise ValueError("Metrics must use the calibration's grid shape and occupied count")
    pixel_x = samples.reshape(sample_size, -1).astype(float)
    pixel_y = reference.reshape(sample_size, -1).astype(float)
    shape_x = (shape_vectors(samples) - calibration.shape_mean) / calibration.shape_scale
    shape_y = (shape_vectors(reference) - calibration.shape_mean) / calibration.shape_scale
    report = {"status": "available", "sample_size": sample_size,
              "unique_fraction": len({x.tobytes() for x in samples}) / sample_size,
              "reference_unique_fraction": len({x.tobytes() for x in reference}) / sample_size,
              "hamming_diversity": hamming_diversity(samples), "reference_hamming_diversity": hamming_diversity(reference)}
    for name, x, y, bandwidth, distance_scale in (
        ("pixel", pixel_x, pixel_y, calibration.pixel_bandwidth, samples[0].size),
        ("shape", shape_x, shape_y, calibration.shape_bandwidth, 1),
    ):
        dxx, dyy, dxy = (squared_distances(a, b) / distance_scale for a, b in ((x, x), (y, y), (x, y)))
        kxx, kyy, kxy = (np.exp(-distance / bandwidth) for distance in (dxx, dyy, dxy))
        # Set exact diagonal to remove tiny floating-point roundoff.
        np.fill_diagonal(kxx, 1)
        np.fill_diagonal(kyy, 1)
        report[name] = {"vendi": vendi(kxx), "reference_vendi": vendi(kyy),
                        "mmd_squared_unbiased": mmd_unbiased(kxx, kyy, kxy),
                        "coverage_knn_closed": reference_coverage(dyy, dxy.T),
                        "kernel_bandwidth": bandwidth}
    return report
