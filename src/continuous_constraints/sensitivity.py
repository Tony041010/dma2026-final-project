"""Experiment A. Paired endpoint perturbations on independent validation paths."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from .angle_budget import finite_map, sample
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .constraints import angle_constraints
from .sweep_schedule import STEPS


def outward(x: np.ndarray, angle: float) -> np.ndarray:
    """After P2 P1, the remaining normal error is parallel to (-sin, cos)."""
    t = np.deg2rad(angle)
    direction = np.array([-np.sin(t), np.cos(t)])
    sign = np.where((x[:, :2]-2) @ direction < 0, -1., 1.)
    return sign[:, None]*direction


def probe(model, source, seed, angle, mode, deltas, folder):
    folder.mkdir()
    start = perf_counter()
    target = np.array([2., 2.])
    _, c, _ = angle_constraints(angle, target)
    project = finite_map(angle, target, 30)
    first = finite_map(angle, target, 1)
    setup = perf_counter()-start
    costs, errors, outputs = [], [], []
    for step, h in [(0, 0.)] + [(i, h) for h in deltas for i in range(1, STEPS+1)]:
        def correct(x, batch, cost):
            if step == 0:
                # A separate diagnostic map measures the one-sweep residual.
                y = first(x, batch, cost)
                errors.append(np.linalg.norm(c.residual(y), axis=1).mean())
                cost.residual_calls += 1
                cost.residual_examples += len(x)
            z = project(x, batch, cost)
            if step and cost.projection_calls == step:
                z[:, :2] += h*outward(z, angle)
            return z

        result = sample(model, source, seed, mode, STEPS, c, correct)
        costs.append(dict(step=step, delta=h, **asdict(result.cost)))
        outputs.append(result.samples)
    base = outputs[0]
    shifted = np.asarray(outputs[1:]).reshape(len(deltas), STEPS, *base.shape)
    shift = np.linalg.norm(shifted[..., 2:]-base[:, 2:], axis=-1)
    paired = shift/np.asarray(deltas)[:, None, None]
    np.savez(folder/'paths.npz', baseline=base, shifted=shifted, paired=paired)
    write_json(folder/'costs.json', costs)
    if not np.isfinite(outputs).all() or np.any(paired[:, -1]):
        raise RuntimeError('inspect saved validation paths')
    record = dict(angle=angle, mode=mode, A=c.A, b=c.b, condition=c.condition,
                  rank=np.linalg.matrix_rank(c.A), deltas=deltas, sensitivity=paired.mean(2),
                  error=errors, setup_seconds=setup, elapsed_seconds=perf_counter()-start,
                  model_calls=sum(r['model_calls'] for r in costs),
                  model_examples=sum(r['model_examples'] for r in costs),
                  map_calls=sum(r['projection_calls'] for r in costs))
    write_json(folder/'curve.json', record)
    return record


def run(config: Path, checkpoint: Path, output: Path):
    import torch
    from .model import load_checkpoint
    torch.set_num_threads(1)
    cfg = tomllib.loads(config.read_text())
    model, meta = load_checkpoint(checkpoint)
    if meta['sha256'] != cfg['checkpoint_sha256']:
        raise ValueError('unexpected checkpoint')
    path = fresh_directory(output, 'sensitivity')
    print(path, flush=True)
    seed = cfg['validation_seed']
    source = np.random.default_rng(seed).standard_normal((cfg['validation_samples'], 4))
    np.save(path/'source.npy', source)
    write_json(path/'config.json', cfg)
    prov = provenance(Path(__file__).resolve().parents[2])
    write_json(path/'provenance.json', dict(prov, checkpoint=meta, learned_model=True,
               dtype='float64', steps=STEPS, source=array_hash(source), roles='source +0 eta +4 epsilon +5'))
    for angle in cfg['angles']:
        for mode in ('both', 'fixed'):
            probe(model, source, seed, angle, mode, cfg['deltas'], path/f'{angle}-{mode}')
            print(angle, mode, flush=True)
    write_json(path/'status.json', dict(state='complete'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('local/runs'))
    run(**vars(parser.parse_args()))
