"""FM-time PPR with split or joint targets for two exact RGB observations."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from .sensitivity_schedule import allocate
from .sweep_schedule import choose


def blocks(x: Tensor) -> Tensor:
    return x.reshape(-1, 3, 8, 4, 8, 4).transpose(3, 4).reshape(-1, 3, 64, 16)


def pixels(x: Tensor) -> Tensor:
    return x.reshape(-1, 3, 8, 8, 4, 4).transpose(3, 4).reshape(-1, 3, 32, 32)


def rms(x: Tensor) -> Tensor:
    return x.flatten(1).square().mean(1).sqrt()


class Observations:
    """Store only measured values. All residuals use the [-1,1] image scale."""
    def __init__(self, truth: Tensor, mask: Tensor):
        if mask.shape != (len(truth), 1, 64, 16) or mask.dtype != torch.bool:
            raise ValueError('expected a shared RGB mask in block coordinates')
        m = int(mask[0, 0, 0].sum())
        if not 0 < m < 15 or not (mask.sum(-1) == m).all():
            raise ValueError('require a common count leaving tangent freedom')
        self.mask, self.q = mask, m/16
        self.free = (~mask).double()
        self.known = blocks(truth)*mask
        self.avg = blocks(truth).mean(-1, keepdim=True)
        self.missing = 16-m
        self.rank = 3*64*(m+1)

    def tangent(self, x: Tensor) -> Tensor:
        z = blocks(x)*self.free
        return pixels((z-z.sum(-1, keepdim=True)/self.missing)*self.free)

    def joint(self, z: Tensor) -> Tensor:
        y = self.known+z*self.free
        return y+self.free*((16*self.avg-y.sum(-1, keepdim=True))/self.missing)

    def sweep(self, z: Tensor) -> Tensor:
        y = self.known+z*self.free
        return y+(self.avg-y.mean(-1, keepdim=True))

    def error(self, y: Tensor) -> Tensor:
        # On the mean plane after one sweep, known and unknown normal
        # components have a fixed norm ratio. No joint solve required.
        return rms(y*self.mask-self.known)/(1-self.q)**.5


@dataclass
class Cost:
    model_calls: int = 0
    vjps: int = 0
    sweeps: int = 0
    joint: int = 0
    residuals: int = 0
    seconds: float = 0.


def methods(cfg: dict, curve: dict) -> dict:
    steps, reserve = cfg['steps'], cfg['reserve']
    q = cfg['known']/16
    s, e = (np.array(curve[k][:-1]) for k in ('sensitivity', 'error'))
    out = {('joint', 0): [0]*steps}
    # Keep the coarse historical grid as well as the small image budgets.
    for k in sorted(set(cfg['sweeps']).union(range(10, 101, 10))):
        out['uniform', k] = [k]*steps
    for k in cfg['budgets']:
        extra = round(k*2/3)
        out['increasing', k] = [k-extra]*21+[k]*22+[k+extra]*21
        budget = k*steps-reserve
        for name, w in [('flat-reserve', np.ones_like(s)), ('s-only', s), ('offline', s*e)]:
            out[name, k] = allocate(w, budget, q)+[reserve]
        # Early, middle and late prefix windows have 21 steps each.
        weights = np.repeat([1., 3., 5.], 21)
        cuts = np.rint(np.cumsum(weights)*budget/weights.sum()).astype(int)
        out['increasing-reserve', k] = np.diff(np.r_[0, cuts]).tolist()+[reserve]
        if k == 30:
            out['combined', k] = [10]*21+[15]*22+[50]*20+[380]
            out['legacy-residual', k] = None
        for name in ('error-only', 's-adaptive', 'transfer'):
            out[name, k] = None
    return out


class Policy:
    def __init__(self, obs, cfg, name, k, plan, curve=None):
        self.obs, self.cfg, self.plan = obs, cfg, plan
        self.counts, self.errors = [], []
        self.legacy = name == 'legacy-residual'
        self.log_mean = 0.
        self.left = k*cfg['steps']
        if plan is None:
            self.w = np.array(curve['transfer' if name == 'transfer' else 'sensitivity'][:-1])
            if name == 'error-only':
                self.w = np.ones_like(self.w)
            self.forecast = np.array(curve['error'][:-1])

    def apply(self, raw: Tensor, i: int, cost: Cost, probe=False) -> Tensor:
        o = self.obs
        if self.plan is not None and self.plan[i] == 0:
            cost.joint += 1
            self.counts.append(0)
            return o.joint(raw)
        y = o.sweep(raw)
        live = self.plan is None and (self.legacy or i < self.cfg['steps']-1)
        if live or probe:
            err = float(o.error(y).mean())
            self.errors.append(err)
            cost.residuals += 1
        if self.legacy:
            current = np.log(max(err, 1e-15)) if np.isfinite(err) else self.log_mean
            n = choose(self.left, self.cfg['steps']-i-1, current-self.log_mean if i else 0.)
            self.log_mean += (current-self.log_mean)/(i+1)
        elif live:
            e = self.forecast[i:].copy()
            if np.isfinite(err):
                e[0] = err
            n = allocate(self.w[i:]*e, self.left-self.cfg['reserve'], o.q)[0]
        else:
            n = self.cfg['reserve'] if self.plan is None else self.plan[i]
        if n < 1:
            raise ValueError('positive sweep count required')
        for _ in range(n-1):
            y = o.sweep(y)
        cost.sweeps += n
        self.left -= n
        self.counts.append(n)
        return y


def velocity(model, x: Tensor, t: float, cost: Cost) -> Tensor:
    cost.model_calls += 1
    return model(x.float(), torch.full((len(x), 1, 1, 1), t)).double()


def step(model, x: Tensor, i: int, noise: Tensor, policy: Policy, cost: Cost,
         probe=False, delta=0.) -> Tensor:
    """Predict, take one VJP toward the detached projected estimate, renoise."""
    cfg, obs = policy.cfg, policy.obs
    t, u = i/cfg['steps'], (i+1)/cfg['steps']
    with torch.no_grad():
        y = x + velocity(model, x, t, cost)/cfg['steps']
    clean = i == cfg['steps']-1
    if clean:
        d = y
    else:
        y.requires_grad_(True)
        d = y+(1-u)*velocity(model, y, u, cost)
    raw = blocks(d.detach())
    target = policy.apply(raw, i, cost, probe)
    if delta:
        # Calibration only. Perturb each target along its remaining normal.
        normal = target-obs.joint(raw)
        cost.joint += 1
        norm = rms(normal)
        if (norm < 1e-14).any():
            raise ValueError('undefined calibration direction')
        target = target+delta*normal/norm[:, None, None, None]
    if clean:
        return pixels(target)
    grad, = torch.autograd.grad(d, y, d.detach()-pixels(target))
    cost.vjps += 1
    updated = y.detach()-cfg['gradient_scale']*u*grad
    with torch.no_grad():
        estimate = updated+(1-u)*velocity(model, updated, u, cost)
        return u*estimate+(1-u)*noise


def rollout(model, source, noises, policy, start=0, delta=0., cache=None):
    cost = Cost()
    x = source
    begin = perf_counter()
    for i in range(start, policy.cfg['steps']):
        if cache is not None:
            cache.append(x)
        x = step(model, x, i, noises[i], policy, cost, cache is not None,
                 delta if i == start else 0.)
    cost.seconds = perf_counter()-begin
    return x, cost
