"""Shared inexpensive grid features for evaluation and data diagnostics."""

import numpy as np


def features(grids: np.ndarray) -> np.ndarray:
    """Occupied map, exposed-edge perimeter, compactness 4*pi*area/perimeter^2."""
    values = grids.astype(np.float64)
    padded = np.pad(values, ((0, 0), (1, 1), (1, 1)))
    perimeter = (np.abs(np.diff(padded, axis=1)).sum(axis=(1, 2))
                 + np.abs(np.diff(padded, axis=2)).sum(axis=(1, 2)))
    area = values.sum(axis=(1, 2))
    compactness = np.divide(4 * np.pi * area, perimeter ** 2,
                            out=np.zeros_like(area), where=perimeter > 0)
    return np.column_stack((values.reshape(len(values), -1), perimeter, compactness))
