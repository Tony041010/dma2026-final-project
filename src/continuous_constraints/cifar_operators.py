"""Two pairs of affine measurements, with one cached joint solve per geometry."""
from time import perf_counter
import numpy as np
import torch
from torch import Tensor

from .cifar_ppr import blocks, pixels, rms


def second_rows(problem: str, sigma: float) -> Tensor:
    """Return the second observation in the block ordering used by CIFAR PPR."""
    if problem == 'C':
        w = np.zeros((7, 32))
        for i in range(7):
            w[i, 2+4*i:6+4*i] = .25
    elif problem == 'D' and sigma > 0:
        # Half-integer sample locations, ten taps, no repeated edge pixel.
        d = np.arange(-4, 36)[None, :] - np.arange(1.5, 32, 4)[:, None]
        w = np.exp(-.5*(d/sigma)**2)*(np.abs(d) < 5)
        w = w @ np.pad(np.eye(32), ((4, 4), (0, 0)), mode='reflect')
        w /= w.sum(1, keepdims=True)
    else:
        raise ValueError('expected C or D and positive sigma')
    h = np.kron(w, w).reshape(-1, 8, 4, 8, 4).transpose(0, 1, 3, 2, 4)
    return torch.from_numpy(h.reshape(-1, 1024).copy())


class Coupled:
    """All projection inputs use (draw, channel, block, position) ordering."""
    def __init__(self, truth: Tensor, mask: Tensor, problem: str, sigma: float, copies: int):
        start = perf_counter()
        self.problem = problem
        self.copies = copies
        if len(truth) % copies or truth.dtype != torch.float64:
            raise ValueError('expected whole groups of float64 draws')
        z = blocks(truth)
        self.h = second_rows(problem, sigma)
        self.ht = self.h.T.contiguous()
        self.b = z.flatten(2) @ self.ht
        if problem == 'C':
            self.a = z.mean(-1, keepdim=True)
            self.mask = torch.zeros_like(mask)
            self.rank = 3*(64+49)
        else:
            if not (mask.sum(-1) == 12).all() or not torch.equal(
                    mask, mask[::copies].repeat_interleave(copies, 0)):
                raise ValueError('expected 12 known positions per block, shared across draws')
            self.mask = mask
            self.free = (~mask).double()
            self.a = z*mask
            self.rank = 3*(768+64)
        self.nscore = 3072 if problem == 'C' else 768
        common = perf_counter()-start
        start = perf_counter()
        gram = self.h @ self.ht
        self.family_gain = (16*self.h if problem == 'C' else torch.linalg.solve(gram, self.h))
        split = perf_counter()-start
        # N is the first family's null projector. G = H N H^T is SPD
        # iff the second family remains independent after enforcing the first.
        start = perf_counter()
        if problem == 'C':
            rows = self.h.reshape(-1, 64, 16)
            hn = (rows-rows.mean(-1, keepdim=True)).flatten(1)
        else:
            hn = self.h[None]*self.free[::copies].flatten(2)
        g = hn @ self.ht
        chol = torch.linalg.cholesky(g)
        self.gain = torch.cholesky_solve(hn, chol).contiguous()
        joint = perf_counter()-start
        start = perf_counter()
        # Squared principal cosines of the two normal spaces.
        l = torch.linalg.cholesky(gram)
        a = torch.linalg.solve_triangular(l, g, upper=False)
        whitened = torch.linalg.solve_triangular(l, a.transpose(-1, -2), upper=False)
        eigen = torch.linalg.eigvalsh(whitened)
        self.q = float(1-eigen.min())
        if not 0 < self.q < 1:
            raise ValueError('invalid contraction bound')
        self.meta = dict(rank=self.rank, free=3072-self.rank, q=self.q,
                         q_min=float(1-eigen.max()), min_schur_eigen=float(torch.linalg.eigvalsh(g).min()),
                         common_seconds=common, split_setup_seconds=split, joint_setup_seconds=joint,
                         spectrum_seconds=perf_counter()-start, factorizations=1 if problem == 'C' else len(truth)//copies,
                         joint_gain_bytes=self.gain.numel()*8)
        self._validate(z)

    def _validate(self, z):
        # Reconstruct the noiseless observations of the input, never expose
        # the unobserved truth to the projection methods.
        if (self.joint(z)-z).abs().max() > 1e-10:
            raise ValueError('input not fixed by joint')
        test = self.joint(torch.zeros_like(z))
        if max(v.max().item() for v in self.residuals(test)) > 1e-10:
            raise ValueError('inaccurate cached solve')

    def first(self, z):
        if self.problem == 'C':
            return z+(self.a-z.mean(-1, keepdim=True))
        return z*self.free+self.a

    def second(self, z):
        flat = z.flatten(2)
        return z+((self.b-flat@self.ht)@self.family_gain).reshape_as(z)

    def sweep(self, z):
        return self.second(self.first(z))

    def gain_apply(self, residual):
        if self.problem == 'C':
            return residual @ self.gain
        grouped = residual.reshape(len(self.gain), self.copies*3, -1)
        return torch.bmm(grouped, self.gain).reshape(-1, 3, 1024)

    def joint(self, z):
        y = self.first(z)
        return y+self.gain_apply(self.b-y.flatten(2)@self.ht).reshape_as(y)

    def tangent(self, x):
        z = blocks(x)
        y = z-z.mean(-1, keepdim=True) if self.problem == 'C' else z*self.free
        return pixels(y-self.gain_apply(y.flatten(2)@self.ht).reshape_as(y))

    def error(self, z):
        return rms(z-self.first(z))

    def residuals(self, z):
        a = (z.mean(-1, keepdim=True)-self.a if self.problem == 'C' else z*self.mask-self.a)
        b = z.flatten(2)@self.ht-self.b
        return a.flatten(1).norm(dim=1), b.flatten(1).norm(dim=1)
