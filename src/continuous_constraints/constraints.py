"""Affine equalities. Array samples use shape (n,d), zero-based coordinates."""
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


@dataclass
class Affine:
    A: Array
    b: Array

    def __post_init__(self) -> None:
        self.A = np.array(self.A, copy=True)
        self.b = np.array(self.b, dtype=self.A.dtype, copy=True)
        if self.A.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('A must be float32 or float64')
        if self.A.ndim != 2 or self.b.shape != (self.A.shape[0],):
            raise ValueError('expected A=(k,d), b=(k,)')
        k, d = self.A.shape
        if not 0 < k < d or not np.isfinite(self.A).all() or not np.isfinite(self.b).all():
            raise ValueError('require finite A,b and 0 < k < d')
        _, singular, vh = np.linalg.svd(self.A, full_matrices=True)
        tol = np.finfo(self.A.dtype).eps * max(self.A.shape) * singular[0]
        if singular[-1] <= tol:
            raise ValueError('rank-deficient affine constraint')
        self.condition = float(singular[0] / singular[-1])
        self.Q = vh[k:].T.copy()
        # Fix null-basis signs for reproducible diagnostics.
        for j in range(self.Q.shape[1]):
            pivot = np.argmax(np.abs(self.Q[:, j]))
            if self.Q[pivot, j] < 0:
                self.Q[:, j] *= -1
        self.gram = self.A @ self.A.T
        self.normal_gain = np.linalg.solve(self.gram, self.A).T
        self.null_projector = self.Q @ self.Q.T
        self.origin = self.normal_gain @ self.b

    def residual(self, x: Array) -> Array:
        return x @ self.A.T - self.b

    def project(self, x: Array) -> Array:
        # One multi-right-hand-side solve per call (counted by caller).
        return x + np.linalg.solve(self.gram, -self.residual(x).T).T @ self.A

    def free(self, x: Array) -> Array:
        return (x - self.origin) @ self.Q

    def distance(self, x: Array) -> Array:
        # Canonical Euclidean distance, independent of residual row scaling.
        return np.linalg.norm(self.residual(x) @ self.normal_gain.T, axis=1)


def angle_constraints(theta: float, target: Array) -> tuple[Affine, Affine, tuple[Affine, ...]]:
    """4D fixed intersection; theta in degrees, family order first then second."""
    if not np.isfinite(theta) or not 0 < theta <= 90:
        raise ValueError('require 0 < theta <= 90 degrees')
    target = np.asarray(target)
    if target.shape != (2,):
        raise ValueError('target must contain two coordinates')
    canonical = Affine(np.eye(4, dtype=target.dtype)[:2], target)
    t = np.deg2rad(theta)
    transform = np.array([[1., 0.], [np.cos(t), np.sin(t)]], dtype=target.dtype)
    supplied = Affine(transform @ canonical.A, transform @ target)
    families = tuple(Affine(supplied.A[i:i+1], supplied.b[i:i+1]) for i in range(2))
    return canonical, supplied, families
