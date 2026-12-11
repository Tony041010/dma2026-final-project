"""Privileged true Gaussian references. Never passed into F0 conditioning."""
from dataclasses import dataclass
import numpy as np
from .constraints import Affine, Array


def psd_root(matrix: Array) -> Array:
    matrix = (matrix + matrix.T) / 2
    eig, vec = np.linalg.eigh(matrix)
    tol = 100 * np.finfo(matrix.dtype).eps * max(1., float(np.linalg.norm(matrix, 2)))
    if eig.min() < -tol:
        raise ValueError('covariance has materially negative eigenvalues')
    return (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T


@dataclass
class Gaussian:
    mean: Array
    covariance: Array

    def __post_init__(self) -> None:
        self.mean = np.array(self.mean, copy=True)
        self.covariance = np.array(self.covariance, dtype=self.mean.dtype, copy=True)
        d = self.mean.size
        if self.mean.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('Gaussian dtype must be float32 or float64')
        if self.mean.shape != (d,) or self.covariance.shape != (d, d):
            raise ValueError('inconsistent Gaussian shapes')
        if not np.isfinite(self.mean).all() or not np.isfinite(self.covariance).all():
            raise ValueError('nonfinite Gaussian parameters')
        if not np.allclose(self.covariance, self.covariance.T):
            raise ValueError('covariance must be symmetric')
        np.linalg.cholesky(self.covariance)  # strictly SPD ambient data
        self.root = psd_root(self.covariance)

    def from_source(self, source: Array) -> Array:
        """Exact Gaussian ODE endpoint map and exact unconditional draws."""
        return self.mean + source @ self.root.T

    def draw(self, rng: np.random.Generator, n: int) -> Array:
        return self.from_source(rng.standard_normal((n, self.mean.size)).astype(self.mean.dtype))

    def conditional(self, c: Affine) -> tuple[Array, Array]:
        gain = np.linalg.solve(c.A @ self.covariance @ c.A.T,
                               c.A @ self.covariance).T
        mean = self.mean + gain @ (c.b - c.A @ self.mean)
        cov = self.covariance - gain @ c.A @ self.covariance
        return mean, (cov + cov.T) / 2

    def conditional_draw(self, c: Affine, rng: np.random.Generator, n: int) -> Array:
        """R0: sample in null coordinates, avoiding ambient singular Cholesky."""
        mean, cov = self.conditional(c)
        root = psd_root(c.Q.T @ cov @ c.Q)
        z = rng.standard_normal((n, c.Q.shape[1])).astype(self.mean.dtype)
        return mean + z @ root.T @ c.Q.T

    def matheron(self, x: Array, c: Affine) -> Array:
        """R1: exact only for true Gaussian x with this true covariance."""
        correction = np.linalg.solve(c.A @ self.covariance @ c.A.T,
                                     (c.b - x @ c.A.T).T).T
        return x + correction @ c.A @ self.covariance
