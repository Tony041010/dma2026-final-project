"""Fixed-work scheduling experiment for the 64-step two-plane study."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from .accounting import Cost
from .angle_budget import inputs, measure, sample, sorted_free
from .artifacts import fresh_directory, provenance, write_json
from .constraints import Affine, Array, angle_constraints
from .sampling import split_project, terminal

STEPS = 64
BUDGET = 30 * STEPS


def plans(probes: bool) -> dict[str, list[int]]:
    plans = {
        'uniform': [30]*64,
        'increasing': [10]*21 + [30]*22 + [50]*21,
        'decreasing': [50]*21 + [30]*22 + [10]*21,
        'middle-heavy': [10]*21 + [50] + [70]*20 + [50] + [10]*21,
        'reserve': [15]*21 + [30]*42 + [345],
    }
    if probes:
        for start in range(0, 63, 9):
            counts = [32]*63 + [30]
            counts[start:start+9] = [18]*9
            plans[f'cut-{start+1:02d}'] = counts
    return plans


def study_plans(cfg: dict, angle: int) -> dict[str, list[int] | None]:
    if cfg.get('followup'):
        base = plans(False)
        return {'joint': None, 'uniform': base['uniform'], 'increasing': base['increasing'],
                'reserve': base['reserve'], 'combined': [10]*21 + [15]*22 + [50]*20 + [380]}
    return {'joint': None, **plans(angle == cfg['probe_angle']), 'adaptive': None}


def choose(remaining: int, future: int, log_ratio: float) -> int:
    """Keep every future step attainable, even for extreme residuals."""
    lo = max(10, remaining - 50*future)
    hi = min(50, remaining - 10*future)
    if lo > hi:
        raise ValueError('unattainable budget')
    return min(hi, max(lo, round(remaining/(future+1) + 15*log_ratio)))


class Schedule:
    """One batch-wide controller per trajectory. None selects residual feedback."""
    def __init__(self, c: Affine, families: tuple[Affine, ...], plan: list[int] | None):
        if plan is not None and (len(plan) != STEPS or sum(plan) != BUDGET or
                                 any(type(k) is not int or k < 1 for k in plan)):
            raise ValueError('invalid sweep plan')
        self.c, self.families, self.plan = c, families, plan
        self.counts: list[int] = []
        self.errors: list[float] = []
        self.log_mean = 0.

    def __call__(self, x: Array, batch: int, cost: Cost) -> Array:
        i = len(self.counts)
        if i >= STEPS or batch < len(x):
            raise ValueError('expected 64 population batches')
        if self.plan is None:
            x = split_project(x, self.families, 1, batch, cost)
            err = float(np.linalg.norm(self.c.residual(x), axis=1).mean())
            cost.residual_calls += 1
            cost.residual_examples += len(x)
            self.errors.append(err)
            # Preserve failed samples. Fall back to even spending on invalid feedback.
            log_e = np.log(max(err, 1e-15)) if np.isfinite(err) else self.log_mean
            ratio = log_e - self.log_mean if i else 0.
            k = choose(BUDGET - sum(self.counts), STEPS-i-1, ratio)
            self.log_mean += (log_e - self.log_mean)/(i+1)
            self.counts.append(k)
            return split_project(x, self.families, k-1, batch, cost)
        k = self.plan[i]
        self.counts.append(k)
        return split_project(x, self.families, k, batch, cost)


def run(config: Path, checkpoint: Path, output: Path, validation: Path | None = None) -> None:
    import torch
    from .model import load_checkpoint
    torch.set_num_threads(1)
    cfg = tomllib.loads(config.read_text())
    model, meta = load_checkpoint(checkpoint)
    if meta['sha256'] != cfg['checkpoint_sha256']:
        raise ValueError('unexpected checkpoint')
    model.velocity(np.zeros((1, 4)), 0.)
    if validation:
        from .sensitivity_schedule import controllers, read_curves
        curves = read_curves(validation, cfg)
    elif 'validation_seed' in cfg:
        raise ValueError('provide --validation for the sensitivity study')
    path = fresh_directory(output, 'schedule')
    print(path, flush=True)
    prov = provenance(Path(__file__).resolve().parents[2])
    write_json(path/'provenance.json', dict(prov, checkpoint=meta, learned_model=True))
    target = np.array([2., 2.])
    write_json(path/'config.json', dict(cfg, validation=str(validation) if validation else None, target=target, rho=.9, steps=STEPS, budget=BUDGET,
               dtype='float64', batch=cfg['samples'], checkpoint=meta,
               roles='source +0, reference +1, control +2, eta +4, epsilon +5'))
    pools, _, _ = inputs(path, cfg)
    for angle in cfg['angles']:
        start = perf_counter()
        can, c, families = angle_constraints(angle, target)
        write_json(path/f'geometry-{angle}.json', dict(setup_seconds=perf_counter()-start,
                   A=c.A, b=c.b, condition=c.condition, rank=np.linalg.matrix_rank(c.A)))
        for seed, (src, _, ref) in pools.items():
            for mode in ('both', 'fixed'):
                folder = path/f'{angle}-{seed}-{mode}'
                folder.mkdir()
                start = perf_counter()
                if validation:
                    schedules = controllers(curves[angle, mode], cfg['reserve'], c, families)
                else:
                    schedules = {name: None if name == 'joint' else Schedule(c, families, plan)
                                 for name, plan in study_plans(cfg, angle).items()}
                write_json(folder/'setup.json', dict(controller_seconds=perf_counter()-start))
                for name, ctrl in schedules.items():
                    result = sample(model, src, seed, mode, STEPS, c, ctrl)
                    x = result.samples
                    if ctrl is None:
                        joint = sorted_free(x)
                    post = terminal(x, c, len(src))
                    np.savez(folder/f'{name}.npz', pre=x, post=post.samples, **result.trace)
                    row = dict(angle=angle, mode=mode, seed=seed, name=name,
                               counts=ctrl.counts if ctrl else [], feedback=ctrl.errors if ctrl else [],
                               cost=asdict(result.cost), terminal=asdict(post.cost))
                    for label, arr in [('pre', x), ('post', post.samples)]:
                        row[label] = measure(arr, can, c, cfg['tolerance'], ref, joint)
                    write_json(folder/f'{name}.json', row)
                    if ctrl and (sum(ctrl.counts) != BUDGET or result.cost.sweeps != BUDGET):
                        raise RuntimeError('budget mismatch')
                print(folder.name, flush=True)
    write_json(path/'status.json', dict(state='complete'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--output', type=Path, default=Path('local/runs'))
    run(**vars(parser.parse_args()))
