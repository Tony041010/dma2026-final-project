"""Calibrate on train data, then compare paired PPR reconstructions on test data."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import array_hash, fresh_directory, provenance, write_json
from .cifar_model import ARCHIVE_MD5, digest, images, network
from .cifar_ppr import Observations, Policy, blocks, methods, pixels, rms, rollout


def pool(arr: np.ndarray, cfg: dict, seed: int, copies: int, folder: Path):
    folder.mkdir()
    rng = np.random.default_rng(seed)
    mask = rng.random((len(arr), 1, 64, 16)).argsort(-1) < cfg['known']
    truth = torch.tensor(arr).double()/127.5-1
    truth = truth.repeat_interleave(copies, 0)
    obs = Observations(truth, torch.tensor(mask).repeat_interleave(copies, 0))
    shape = tuple(truth.shape)
    source = np.random.default_rng(seed+1).standard_normal(shape)
    noises = np.random.default_rng(seed+2).standard_normal((cfg['steps'], *shape))
    np.savez(folder/'input.npz', images=arr, mask=mask, source=source, noises=noises)
    write_json(folder/'input.json', dict(images=array_hash(arr), mask=array_hash(mask),
               source=array_hash(source), noises=array_hash(noises), rank=obs.rank,
               free=3072-obs.rank, q=obs.q, seed=seed, copies=copies,
               normal_draws=source.size+noises.size))
    return truth, obs, torch.from_numpy(source), torch.from_numpy(noises)


def calibrate(model, train, cfg, path):
    begin = perf_counter()
    offset = cfg['train_size']+cfg['validation_size']
    arr = train[offset:offset+cfg['calibration_size']]
    _, obs, src, noises = pool(arr, cfg, cfg['calibration_seed'], 1, path/'validation')
    plan = [8]*cfg['steps']
    base = Policy(obs, cfg, 'uniform', 8, plan)
    cache = []
    ref, cost = rollout(model, src, noises, base, cache=cache)
    costs, probes = [asdict(cost)], []
    for h in (cfg['delta'], cfg['delta']/2):
        shifted = []
        for i, state in enumerate(cache):
            ctrl = Policy(obs, cfg, 'uniform', 8, plan)
            out, cost = rollout(model, state, noises, ctrl, start=i, delta=h)
            costs.append(asdict(cost))
            shifted.append(out)
        probes.append(torch.stack(shifted))
    np.savez(path/'probes.npz', reference=ref.numpy(), full=probes[0].numpy(), half=probes[1].numpy())
    write_json(path/'costs.json', costs)
    curves = []
    for j, probe in enumerate(probes):
        paired = torch.stack([rms(obs.tangent(x-ref)) for x in probe])/(cfg['delta']/2**j)
        if not paired.isfinite().all() or paired[-1].max() > 1e-10:
            raise RuntimeError('invalid response, inspect probes')
        curves.append(paired.mean(1).numpy())
    curves[0][-1] = curves[1][-1] = 0.
    record = dict(error=base.errors, sensitivity=curves[0], half=curves[1],
                  examples=sum(c['model_calls'] for c in costs)*len(src),
                  vjps=sum(c['vjps'] for c in costs), seconds=perf_counter()-begin)
    write_json(path/'curve.json', record)
    print('peak', np.argmax(curves[0])+1, 'half', np.argmax(curves[1])+1,
          'max difference', abs(curves[0]-curves[1]).max(), 'seconds', record['seconds'], flush=True)


def score(x, truth, obs, joint, tol):
    """Raw, unclipped images. Differences to joint use the tangent component."""
    z = blocks(x)
    known = (z*obs.mask-obs.known).flatten(1).norm(dim=1)
    low = (z.mean(-1, keepdim=True)-obs.avg).flatten(1).norm(dim=1)
    supplied = torch.hypot(known, low)
    dist = (z-obs.joint(z)).flatten(1).norm(dim=1)
    valid = x.isfinite().flatten(1).all(1)
    passed = valid & (dist <= tol) & (supplied <= tol)
    mse = ((z-blocks(truth))*obs.free).square().flatten(1).mean(1)/(1-obs.q)/4
    tangent = obs.tangent(x-joint)
    difference = rms(tangent)/(1-obs.q)**.5/2
    spread = rms(obs.tangent(x-x.reshape(-1, 2, 3, 32, 32).flip(1).reshape_as(x)))/(1-obs.q)**.5/2

    def mean(v):
        return float(v[valid].mean())

    return dict(finite=int(valid.sum()), nonfinite=int((~valid).sum()), feasible=float(passed.double().mean()),
                mcv=mean(dist), max_distance=float(dist[valid].max()) if valid.any() else None,
                supplied=mean(supplied), known=mean(known), low=mean(low),
                hidden_psnr=mean(-10*torch.log10(mse)), hidden_rmse=mean(mse.sqrt()),
                to_joint=mean(difference), diversity=mean(spread),
                outside=mean((x.abs()>1).double().flatten(1).mean(1)),
                by_draw=dict(hidden_mse=mse.numpy(), to_joint=difference.numpy(),
                             distance=dist.numpy(), supplied=supplied.numpy()))


def evaluate(model, test, cfg, path, curve):
    n = cfg['images']
    for j, seed in enumerate(cfg['seeds']):
        folder = path/str(seed)
        truth, obs, src, noises = pool(test[n*j:n*(j+1)], cfg, seed, cfg['draws'], folder)
        begin = perf_counter()
        plans = methods(cfg, curve)
        write_json(folder/'setup.json', dict(plan_seconds=perf_counter()-begin, first=j*n, stop=(j+1)*n))
        # Independent simple reconstruction uses only the observed block sum and pixels.
        fill = pixels(obs.joint(torch.zeros_like(blocks(src))))
        write_json(folder/'fill.json', score(fill, truth, obs, fill, cfg['tolerance']))
        for (name, k), plan in plans.items():
            policy = Policy(obs, cfg, name, k, plan, curve)
            x, cost = rollout(model, src, noises, policy)
            if name == 'joint':
                joint = x
            start = perf_counter()
            post = pixels(obs.joint(blocks(x)))
            terminal_seconds = perf_counter()-start
            tag = f'{name}-{k}'
            np.savez(folder/(tag+'.npz'), pre=x.numpy(), post=post.numpy())
            record = dict(name=name, k=k, seed=seed, cost=asdict(cost),
                          model_examples=cost.model_calls*len(src), family_calls=2*cost.sweeps,
                          terminal_seconds=terminal_seconds, terminal_calls=1, counts=policy.counts,
                          errors=policy.errors, pre=score(x, truth, obs, joint, cfg['tolerance']),
                          post=score(post, truth, obs, joint, cfg['tolerance']))
            write_json(folder/(tag+'.json'), record)
            if cost.sweeps != k*cfg['steps'] or cost.vjps != cfg['steps']-1:
                raise RuntimeError('budget mismatch')
            print(seed, tag, 'seconds', round(cost.seconds, 3), flush=True)


def run(checkpoint: Path, data: Path, output: Path, validation: Path | None):
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    cfg = saved['config']
    torch.set_num_threads(cfg['threads'])
    sha = digest(checkpoint)
    if json.loads((checkpoint.parent/'status.json').read_text())['sha256'] != sha:
        raise ValueError('checkpoint changed')
    model = network(cfg['width'])
    model.load_state_dict(saved['weights'])
    model.requires_grad_(False).eval()
    model(torch.zeros(2, 3, 32, 32), torch.zeros(2, 1, 1, 1))
    train = images(data, 'data_batch_1')
    if array_hash(train) != saved['train_batch_hash']:
        raise ValueError('training batch changed')
    if validation:
        if digest(data, 'md5') != ARCHIVE_MD5:
            raise ValueError('official archive checksum mismatch')
        meta = json.loads((validation/'provenance.json').read_text())
        if (meta['checkpoint'] != sha or json.loads((validation/'config.json').read_text()) != cfg
                or json.loads((validation/'status.json').read_text())['curve'] != digest(validation/'curve.json')):
            raise ValueError('validation run changed')
    path = fresh_directory(output, 'cifar-test' if validation else 'cifar-curve')
    print(path, flush=True)
    write_json(path/'config.json', cfg)
    write_json(path/'provenance.json', dict(provenance(Path(__file__).resolve().parents[2]),
               checkpoint=sha, checkpoint_path=str(checkpoint), torch=torch.__version__,
               learned_model=True, dtype='float64', model_dtype='float32', update=saved['update'],
               validation=str(validation) if validation else None, archive_md5=ARCHIVE_MD5 if validation else None,
               roles='mask +0, source +1, refresh +2, last refresh unused'))
    if validation:
        baseline = Path(__file__).resolve().parents[2]/'docs/experiments/sensitivity/curves.csv'
        with baseline.open() as f:
            transfer = [float(r['sensitivity']) for r in csv.DictReader(f)
                        if r['angle'] == '15' and r['mode'] == 'both']
        if len(transfer) != cfg['steps']:
            raise ValueError('missing 4D response')
        write_json(path/'transfer.json', dict(transfer=transfer, sha256=digest(baseline)))
        curve = json.loads((validation/'curve.json').read_text())
        evaluate(model, images(data, 'test_batch'), cfg, path, dict(curve, transfer=transfer))
    else:
        calibrate(model, train, cfg, path)
    write_json(path/'status.json', dict(state='complete', curve=digest((validation or path)/'curve.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--output', type=Path, default=Path('local/runs'))
    run(**vars(parser.parse_args()))
