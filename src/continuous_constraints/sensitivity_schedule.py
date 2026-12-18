"""Allocate paid sweeps using independent response curves and online residuals."""
import heapq
import json
from pathlib import Path

import numpy as np

from .sampling import split_project
from .sweep_schedule import BUDGET, STEPS, Schedule, study_plans


def allocate(weights: np.ndarray, budget: int, q: float) -> list[int]:
    """One sweep minimum. Each extra sweep discounts that step's priority by q."""
    if (not 0 < q < 1 or not len(weights) or budget < len(weights)
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError('invalid allocation')
    counts = [1]*len(weights)
    heap = [(-float(w), i) for i, w in enumerate(weights)]
    heapq.heapify(heap)
    for _ in range(budget-len(weights)):
        score, i = heap[0]
        counts[i] += 1
        heapq.heapreplace(heap, (score*q, i))
    return counts


class Feedback(Schedule):
    def __init__(self, c, families, sensitivity, forecast, reserve, q):
        super().__init__(c, families, None)
        self.sensitivity, self.forecast = sensitivity, forecast
        self.reserve, self.q = reserve, q

    def __call__(self, x, batch, cost):
        i = len(self.counts)
        if i == STEPS-1:
            self.counts.append(self.reserve)
            return split_project(x, self.families, self.reserve, batch, cost)
        y = split_project(x, self.families, 1, batch, cost)
        err = float(np.linalg.norm(self.c.residual(y), axis=1).mean())
        cost.residual_calls += 1
        cost.residual_examples += len(x)
        self.errors.append(err)
        estimates = self.forecast[i:].copy()
        if np.isfinite(err):
            estimates[0] = err
        remaining = BUDGET-self.reserve-sum(self.counts)
        k = allocate(self.sensitivity[i:]*estimates, remaining, self.q)[0]
        self.counts.append(k)
        return y if k == 1 else split_project(y, self.families, k-1, batch, cost)


def controllers(curve: dict, reserve: int, c, families) -> dict:
    q = float(np.cos(np.deg2rad(curve['angle']))**2)
    s = np.array(curve['sensitivity'][0][:-1])
    e = np.array(curve['error'][:-1])
    if len(s) != STEPS-1 or len(e) != len(s) or reserve < 1:
        raise ValueError('invalid curve or reserve')
    base = study_plans({'followup': True}, curve['angle'])
    result = {'joint': None}
    for name in ('uniform', 'increasing', 'combined'):
        result[name] = Schedule(c, families, base[name])
    result['adaptive'] = Schedule(c, families, None)
    for name, weights in [('flat-reserve', np.ones_like(s)), ('s-only', s), ('offline', s*e)]:
        plan = allocate(weights, BUDGET-reserve, q) + [reserve]
        result[name] = Schedule(c, families, plan)
    result['error-only'] = Feedback(c, families, np.ones_like(s), e, reserve, q)
    result['s-adaptive'] = Feedback(c, families, s, e, reserve, q)
    return result


def read_curves(path: Path, cfg: dict) -> dict:
    def read(file):
        return json.loads((path/file).read_text())
    if (read('config.json') != cfg or read('status.json')['state'] != 'complete'
            or read('provenance.json')['checkpoint']['sha256'] != cfg['checkpoint_sha256']
            or any(abs(s-cfg['validation_seed']) < 6 for s in cfg['seeds'])):
        raise ValueError('require matching independent validation')
    return {(a, m): read(f'{a}-{m}/curve.json') for a in cfg['angles'] for m in ('both', 'fixed')}
