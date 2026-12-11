"""Two-hyperplane geometric repairs; no model or true-data parameters accessed."""
from dataclasses import dataclass
import numpy as np
from .constraints import Affine, Array
from .accounting import Cost
from .sampling import split_project


@dataclass
class TwoPlaneCorrection:
    families: tuple[Affine, Affine]
    mode: str = 'accelerated'
    max_sweeps: int = 256
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if len(self.families)!=2 or any(c.A.shape[0]!=1 for c in self.families):
            raise ValueError('requires exactly two affine hyperplanes')
        if self.families[0].A.shape!=self.families[1].A.shape:
            raise ValueError('incompatible dimensions')
        if self.mode not in ('accelerated','adaptive') or type(self.max_sweeps) is not int or self.max_sweeps<1:
            raise ValueError('invalid mode or sweep cap')
        if not np.isfinite(self.tolerance) or self.tolerance<=0:
            raise ValueError('invalid tolerance')
        norms = np.array([np.linalg.norm(c.A) for c in self.families])
        self.normalized_A = np.vstack([c.A[0]/n for c,n in zip(self.families,norms)])
        self.normalized_b = np.array([c.b[0]/n for c,n in zip(self.families,norms)])
        u,v = self.normalized_A
        dot = float(u@v)
        self.gap = float((u-dot*v)@(u-dot*v))  # stable sin^2(theta), avoid 1-cos^2 cancellation
        if self.gap<=100*np.finfo(self.normalized_A.dtype).eps:
            raise ValueError('hyperplanes are numerically parallel for extrapolation')
        self.contraction = dot*dot
        # sigma_min of normalized two-row stack; rationalized to avoid cancellation.
        self.sigma_min = np.sqrt(self.gap/(1+abs(dot)))

    def residual_bound(self, x: Array, cost: Cost) -> Array:
        cost.residual_calls += 1
        cost.residual_examples += len(x)
        return np.linalg.norm(x@self.normalized_A.T-self.normalized_b,axis=1)/self.sigma_min

    def __call__(self, x: Array, batch: int, cost: Cost) -> Array:
        if self.mode=='accelerated':
            z = split_project(x,self.families,1,batch,cost)
            w = split_project(z,self.families,1,batch,cost)
            cost.extrapolation_calls += 1
            cost.extrapolation_examples += len(x)
            with np.errstate(all='ignore'):
                return z+(w-z)/self.gap
        z = x.copy()
        finite = np.isfinite(z).all(1)
        active = finite & (self.residual_bound(z,cost)>self.tolerance)
        for _ in range(self.max_sweeps):
            if not active.any():
                break
            ix = np.flatnonzero(active)
            z[ix] = split_project(z[ix],self.families,1,batch,cost)
            bound = self.residual_bound(z[ix],cost)
            active[ix] = np.isfinite(z[ix]).all(1) & (bound>self.tolerance)
        cost.exhausted_projection_examples += int(active.sum())
        return z
