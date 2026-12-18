"""Post-study timing check with warm-up and balanced run positions."""
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from .artifacts import array_hash, fresh_directory, provenance, write_json
from .cifar_model import digest, network
from .cifar_ppr import Observations, Policy, methods, rollout
from .sweep_report import read


def run(study: Path, output: Path):
    cfg, prov = read(study/'config.json'), read(study/'provenance.json')
    torch.set_num_threads(cfg['threads'])
    checkpoint = Path(prov['checkpoint_path'])
    if digest(checkpoint) != prov['checkpoint']:
        raise ValueError('checkpoint changed')
    model = network(cfg['width'])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['weights'])
    model.requires_grad_(False).eval()
    curve = read(Path(prov['validation'])/'curve.json')
    curve['transfer'] = read(study/'transfer.json')['transfer']
    folder = study/str(cfg['seeds'][0])
    meta = read(folder/'input.json')
    with np.load(folder/'input.npz') as f:
        if any(array_hash(f[k]) != meta[k] for k in f.files):
            raise ValueError('input mismatch')
        src, noise = torch.from_numpy(f['source']), torch.from_numpy(f['noises'])
        x = torch.tensor(f['images']).double()/127.5-1
        obs = Observations(x.repeat_interleave(2, 0), torch.tensor(f['mask']).repeat_interleave(2, 0))
    plans = methods(cfg, curve)
    keys = [('joint', 0), ('uniform', 8), ('offline', 8), ('s-adaptive', 8)]
    path = fresh_directory(output, 'cifar-timing')
    print(path, flush=True)
    write_json(path/'provenance.json', dict(provenance(Path(__file__).resolve().parents[2]),
               study=str(study), config=cfg, input=meta, learned_model=True,
               checkpoint=prov['checkpoint'], torch=torch.__version__))
    rows = []
    for i in range(-1, len(keys)):
        order = keys if i < 0 else keys[i:]+keys[:i]
        for position, (name, k) in enumerate(order):
            policy = Policy(obs, cfg, name, k, plans[name, k], curve)
            y, cost = rollout(model, src, noise, policy)
            with np.load(folder/f'{name}-{k}.npz') as f:
                diff = np.max(abs(y.numpy()-f['pre']))
            rows.append(dict(round=i, position=position, name=name, k=k,
                             max_change=diff, output=array_hash(y.numpy()), **asdict(cost)))
            write_json(path/'timings.json', rows)
            if not np.isfinite(diff) or diff > 1e-10:
                raise ValueError('replay mismatch')
    for name, _ in keys:
        print(name, np.median([r['seconds'] for r in rows if r['name'] == name and r['round'] >= 0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('local/runs'))
    run(**vars(parser.parse_args()))
