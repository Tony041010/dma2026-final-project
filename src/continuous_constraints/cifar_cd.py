"""CIFAR-10 PPR with overlapping sensor grids and masked blur measurements."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import torch

from .artifacts import array_hash, fresh_directory, provenance, write_json
from .cifar_model import ARCHIVE_MD5, digest, images, network
from .cifar_operators import Coupled
from .cifar_ppr import blocks, pixels, rms, Policy, rollout
from .sensitivity_schedule import allocate


def read(path):
    return json.loads(path.read_text())


def pool(arr, cfg, seed, copies, folder):
    folder.mkdir()
    mask = np.random.default_rng(seed).random((len(arr), 1, 64, 16)).argsort(-1) < 12
    truth = (torch.tensor(arr).double()/127.5-1).repeat_interleave(copies, 0)
    src = np.random.default_rng(seed+1).standard_normal(tuple(truth.shape))
    noises = np.random.default_rng(seed+2).standard_normal((cfg['steps'], *truth.shape))
    data = dict(images=arr, mask=mask, source=src, noises=noises)
    np.savez(folder/'inputs.npz', **data)
    write_json(folder/'inputs.json', dict(seed=seed, copies=copies, normal_draws=src.size+noises.size,
               hashes={k: array_hash(v) for k, v in data.items()}))
    return truth, torch.tensor(mask).repeat_interleave(copies, 0), torch.from_numpy(src), torch.from_numpy(noises)


class TimedPolicy(Policy):
    projection_seconds = 0.

    def apply(self, *args, **kwargs):
        start = perf_counter()
        y = super().apply(*args, **kwargs)
        self.projection_seconds += perf_counter()-start
        return y


def calibrate(model, cfg, obs, src, noises, folder):
    begin = perf_counter()
    plan = [8]*cfg['steps']
    base = TimedPolicy(obs, cfg, 'uniform', 8, plan)
    cache = []
    x, cost = rollout(model, src, noises, base, cache=cache)
    costs = [asdict(cost)]
    probes, curves = [], []
    for h in (cfg['delta'], cfg['delta']/2):
        outputs = []
        for i, state in enumerate(cache):
            ctrl = TimedPolicy(obs, cfg, 'uniform', 8, plan)
            y, cost = rollout(model, state, noises, ctrl, start=i, delta=h)
            costs.append(asdict(cost))
            outputs.append(y)
        probes.append(torch.stack(outputs).numpy())
        curves.append(torch.stack([rms(obs.tangent(y-x)) for y in outputs]).mean(1).numpy()/h)
    np.savez(folder/'probes.npz', base=x.numpy(), full=probes[0], half=probes[1])
    write_json(folder/'costs.json', costs)
    if not np.isfinite(curves).all() or max(v[-1] for v in curves) > 1e-10:
        raise RuntimeError('inspect saved response')
    for v in curves:
        v[-1] = 0.
    curve = dict(sensitivity=curves[0], half=curves[1], error=base.errors,
                 seconds=perf_counter()-begin, model_examples=len(src)*sum(c['model_calls'] for c in costs),
                 vjps=sum(c['vjps'] for c in costs), sweeps=sum(c['sweeps'] for c in costs),
                 joint_diagnostics=sum(c['joint'] for c in costs))
    write_json(folder/'curve.json', curve)
    print(obs.problem, 'peaks', [int(v.argmax()+1) for v in curves], 'time', curve['seconds'], flush=True)


def schedules(cfg, curve, q):
    n = cfg['steps']
    weights = np.array(curve['sensitivity'][:-1])*curve['error'][:-1]
    target = 1+int(np.ceil(np.log(1e-12)/np.log(q)))
    plans = {('joint', 0): (0, [0]*n)}
    for b in cfg['budgets']:
        if b % n or b < 2*n:
            raise ValueError('expected whole sweep budgets')
        r = min(b//2, target)
        plans['uniform', b] = (0, [b//n]*n)
        plans['flat', b] = (r, allocate(np.ones(n-1), b-r, q)+[r])
        plans['offline', b] = (r, allocate(weights, b-r, q)+[r])
        plans['adaptive', b] = (r, None)
        if b in (512, 1920):
            plans['fixed112', b] = (112, None)
    return plans


def score(x, truth, obs, joint, tol):
    z = blocks(x)
    r1, r2 = obs.residuals(z)
    supplied = torch.hypot(r1, r2)
    distance = (z-obs.joint(z)).flatten(1).norm(dim=1)
    valid = x.isfinite().flatten(1).all(1)
    passed = valid & (distance <= tol) & (supplied <= tol)
    err = (z-blocks(truth))*(~obs.mask)
    mse = err.flatten(1).square().sum(1)/(4*obs.nscore)
    diff = obs.tangent(x-joint).flatten(1).norm(dim=1)/(2*np.sqrt(obs.nscore))
    sibling = x.reshape(-1, 2, 3, 32, 32).flip(1).reshape_as(x)
    spread = obs.tangent(x-sibling).flatten(1).norm(dim=1)/(2*np.sqrt(obs.nscore))
    values = dict(psnr=-10*torch.log10(mse), rmse=mse.sqrt(), to_joint=diff, diversity=spread,
                  first=r1, second=r2, supplied=supplied, mcv=distance,
                  outside=(x.abs()>1).double().flatten(1).mean(1))
    return dict(finite=int(valid.sum()), failed=int((~valid).sum()), passed=int(passed.sum()),
                feasible=float(passed.double().mean()), max_distance=float(distance[valid].max()) if valid.any() else None,
                **{k: float(v[valid].mean()) for k, v in values.items()},
                per_draw={k: v.numpy() for k, v in values.items()})


def run(config: Path, checkpoint: Path, data: Path, output: Path, validation: Path | None):
    cfg = tomllib.loads(config.read_text())
    if digest(checkpoint) != cfg['checkpoint_sha256'] or digest(data, 'md5') != ARCHIVE_MD5:
        raise ValueError('input changed')
    torch.set_num_threads(cfg['threads'])
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = network(saved['config']['width'])
    model.load_state_dict(saved['weights'])
    model.requires_grad_(False).eval()
    if validation:
        hashes = read(validation/'status.json')
        if read(validation/'config.json') != cfg or any(
                hashes[p] != digest(validation/p/'curve.json') for p in 'CD'):
            raise ValueError('invalid calibration')
    path = fresh_directory(output, 'cd-test' if validation else 'cd-curve')
    print(path, flush=True)
    write_json(path/'config.json', cfg)
    write_json(path/'provenance.json', dict(provenance(Path(__file__).resolve().parents[2]),
               learned_model=True, checkpoint=cfg['checkpoint_sha256'], update=saved['update'],
               torch=torch.__version__, dtype='float64', model_dtype='float32', archive_md5=ARCHIVE_MD5,
               validation=str(validation) if validation else None, seeds='mask +0, source +1, noise +2'))
    if not validation:
        raw = images(data, 'data_batch_1')
        if array_hash(raw) != saved['train_batch_hash']:
            raise ValueError('training batch changed')
        i = cfg['calibration_start']
        truth, mask, src, noise = pool(raw[i:i+cfg['calibration_size']], cfg, cfg['calibration_seed'], 1, path/'pool')
        for p in 'CD':
            folder = path/p
            folder.mkdir()
            obs = Coupled(truth, mask, p, cfg['sigma'], 1)
            write_json(folder/'geometry.json', obs.meta)
            calibrate(model, cfg, obs, src, noise, folder)
        write_json(path/'status.json', {p: digest(path/p/'curve.json') for p in 'CD'})
    else:
        from .cifar_cd_test import compare
        compare(model, cfg, validation, images(data, 'test_batch'), path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('config', 'checkpoint', 'data'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('local/runs'))
    parser.add_argument('--validation', type=Path)
    run(**vars(parser.parse_args()))
