"""Sequential held-out C/D comparisons. Keep data and solve diagnostics out of sampling time."""
from dataclasses import asdict
from time import perf_counter
import numpy as np
import torch

from .artifacts import write_json
from .cifar_cd import pool, read, schedules, score, TimedPolicy
from .cifar_operators import Coupled
from .cifar_ppr import blocks, pixels, rollout


def compare(model, cfg, validation, test, path):
    count = 0
    for j, seed in enumerate(cfg['seeds']):
        start = cfg['test_start']+j*cfg['images']
        root = path/str(seed)
        truth, mask, src, noise = pool(test[start:start+cfg['images']], cfg, seed, cfg['draws'], root)
        for problem in ('CD' if j % 2 == 0 else 'DC'):
            folder = root/problem
            folder.mkdir()
            obs = Coupled(truth, mask, problem, cfg['sigma'], cfg['draws'])
            curve = read(validation/problem/'curve.json')
            t0 = perf_counter()
            plans = schedules(cfg, curve, obs.q)
            write_json(folder/'geometry.json', dict(obs.meta, plan_seconds=perf_counter()-t0))
            order = list(plans)
            offset = j*len(order)//len(cfg['seeds'])
            order = order[offset:]+order[:offset]
            # Untimed for the comparison. Log these calls separately.
            warmup = []
            for key in [('joint', 0), ('adaptive', 256)]:
                r, plan = plans[key]
                ctrl = TimedPolicy(obs, dict(cfg, reserve=r), key[0], key[1]//64, plan, curve)
                w, cost = rollout(model, src, noise, ctrl)
                warmup.append(dict(name=key[0], cost=asdict(cost), finite=int(w.isfinite().flatten(1).all(1).sum())))
            write_json(folder/'warmup.json', warmup)
            raw = {}
            for position, (name, b) in enumerate(order):
                r, plan = plans[name, b]
                policy = TimedPolicy(obs, dict(cfg, reserve=r), name, b//64, plan, curve)
                out, cost = rollout(model, src, noise, policy)
                raw[name, b] = (out, dict(problem=problem, seed=seed, name=name, budget=b,
                    position=position, reserve=r, counts=policy.counts, errors=policy.errors,
                    cost=asdict(cost), projection_seconds=policy.projection_seconds,
                    family_calls=cost.sweeps*2, model_examples=len(src)*cost.model_calls))
                if cost.sweeps != b or len(policy.counts) != 64 or cost.vjps != 63 or cost.model_calls != 190:
                    raise RuntimeError('invalid sampler budget')
                count += 1
            joint = raw['joint', 0][0]
            for (name, b), (x, row) in raw.items():
                start_post = perf_counter()
                post = pixels(obs.joint(blocks(x)))
                row.update(terminal_seconds=perf_counter()-start_post, terminal_calls=1)
                stem = f'{name}-{b}'
                np.savez(folder/(stem+'.npz'), pre=x.numpy(), post=post.numpy())
                for phase, y in [('pre', x), ('post', post)]:
                    row[phase] = score(y, truth, obs, joint, cfg['tolerance'])
                write_json(folder/(stem+'.json'), row)
            print(seed, problem, 'complete', round(obs.q, 5), flush=True)
    write_json(path/'status.json', dict(state='complete', trajectories=count))
