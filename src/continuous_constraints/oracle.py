"""Unconditional independent-path oracle, not the conditional flow."""
from dataclasses import dataclass
import numpy as np
from .gaussian import Gaussian
from .constraints import Array


@dataclass
class GaussianOracle:
    data: Gaussian

    def velocity(self, x: Array, t: float) -> Array:
        if not 0 <= t <= 1:
            raise ValueError('time must be in [0,1]')
        identity = np.eye(self.data.mean.size, dtype=x.dtype)
        variance = (1-t)**2 * identity + t*t * self.data.covariance
        centered = np.linalg.solve(variance, (x-t*self.data.mean).T).T
        return self.data.mean + centered @ (t*self.data.covariance-(1-t)*identity).T

    def endpoint(self, x: Array, t: float) -> Array:
        if not 0 <= t <= 1:
            raise ValueError('time must be in [0,1]')
        identity = np.eye(self.data.mean.size, dtype=x.dtype)
        variance = (1-t)**2 * identity + t*t * self.data.covariance
        centered = np.linalg.solve(variance, (x-t*self.data.mean).T).T
        return self.data.mean + t * centered @ self.data.covariance.T
