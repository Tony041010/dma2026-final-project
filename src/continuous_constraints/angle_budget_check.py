"""Re-evaluate the common grid boundaries using explicit centered coordinate updates."""
import argparse
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from .angle_budget import measure, passes, sorted_free, sample
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .constraints import angle_constraints
from .sampling import terminal


def read(path):
    return json.loads(path.read_text())


def boundaries(path, mode, angle, cfg):
    records = [read(path/f'{mode}-{angle:02d}-{s}'/'grid.json') for s in cfg['seeds']]
    for rows in records:
        assert passes(rows[-1]['pre'],cfg)
        assert not any(passes(r['pre'],cfg) for r in rows[:-1])
        assert [r['sweeps'] for r in rows] == list(range(cfg['increment'],rows[-1]['sweeps']+1,cfg['increment']))
    budgets = {}
    for limit in (.02,cfg['close'],.005):
        budgets[str(limit)] = next(col[0]['sweeps'] for col in zip(*records)
                                   if all(r['pre']['direct']<=limit for r in col))
    budgets['strict'] = max(rows[-1]['sweeps'] for rows in records)
    return budgets


def centered(angle, k):
    # In centered coordinates P1 resets x1 to zero each sweep. P2 then
    # subtracts (cos,sin) times the current residual sin*x2.
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    def apply(x,batch,cost):
        z = x.copy()
        y = x[:,1] - 2.
        for _ in range(k):
            r = s*y
            y -= s*r
        z[:,0] = 2.-c*r
        z[:,1] = 2.+y
        cost.sweeps += k
        cost.sweep_examples += k*len(x)
        cost.projection_calls += 2*k
        cost.projection_examples += 2*k*len(x)
        cost.family_projection_calls += 2*k
        cost.family_projection_examples += 2*k*len(x)
        return z
    return apply


def check(job):
    mode,a,seed,k = job
    prefix = _path/f'{mode}-{a:02d}-{seed}'
    src,ref = _inputs[seed]
    can,c,_ = angle_constraints(a,np.array([2.,2.]))
    with np.load(prefix/'0.npz') as joint:
        j = sorted_free(joint['pre'])
    run = sample(_model,src,seed,mode,_cfg['steps'],c,centered(a,k))
    post = terminal(run.samples,c,len(src))
    out = dict(mode=mode,angle=a,seed=seed,sweeps=k,cost=asdict(run.cost),terminal=asdict(post.cost),
               pre=measure(run.samples,can,c,_cfg['tolerance'],ref,j),
               post=measure(post.samples,can,c,_cfg['tolerance'],ref,j))
    fast = prefix/f'{k}.npz'
    if fast.exists():
        with np.load(fast) as data:
            out['max_delta'] = float(np.max(np.abs(data['pre']-run.samples)))
    np.savez_compressed(_dest/f'{prefix.name}-{k}.npz',pre=run.samples,post=post.samples)
    return out


def verify(path, checkpoint, output, workers):
    global _model,_path,_inputs,_cfg,_dest
    from .model import load_checkpoint
    import torch
    torch.set_num_threads(1)
    _path = path
    _cfg = read(path/'config.json')
    assert read(path/'status.json')['state']=='complete'
    _model,meta = load_checkpoint(checkpoint)
    assert meta['sha256']==_cfg['checkpoint']['sha256']
    _inputs = {}
    for seed in _cfg['seeds']:
        with np.load(path/f'inputs-{seed}.npz') as data:
            src,ref = data['source'],data['reference']
        hashes = read(path/f'inputs-{seed}.json')
        assert hashes['source']==array_hash(src) and hashes['reference']==array_hash(ref)
        _inputs[seed]=(src,sorted_free(ref))
    jobs=[]
    limits={}
    inc = _cfg['increment']
    for a in _cfg['angles']:
        for mode in ('both','fixed'):
            b = boundaries(path,mode,a,_cfg)
            limits[f'{mode}-{a}'] = b
            for k in sorted({b['strict'],b['strict']-inc,b[str(_cfg['close'])],b[str(_cfg['close'])]-inc} - {0}):
                jobs.extend((mode,a,s,k) for s in _cfg['seeds'])
    _dest = fresh_directory(output,'angle-check')
    print(_dest,flush=True)
    write_json(_dest/'config.json',dict(parent=str(path),workers=workers,checkpoint=meta,limits=limits))
    prov = provenance(Path(__file__).resolve().parents[2])
    prov.update(learned_model=True,checkpoint=meta)
    write_json(_dest/'provenance.json',prov)
    with get_context('fork').Pool(workers) as pool:
        rows=list(pool.imap_unordered(check,jobs))
    write_json(_dest/'checks.json',rows)
    for name,b in limits.items():
        case = [r for r in rows if f"{r['mode']}-{r['angle']}"==name]
        for key,criterion in [('strict',lambda x: passes(x,_cfg)),
                              (str(_cfg['close']),lambda x: x['direct']<=_cfg['close'])]:
            for k in [b[key],b[key]-inc]:
                if k:
                    group = [r for r in case if r['sweeps']==k]
                    assert len(group)==len(_cfg['seeds'])
                    assert all(criterion(r['pre']) for r in group)==(k==b[key]),(name,key,k)
    write_json(_dest/'status.json',dict(state='complete',count=len(rows),
               max_delta=max(r.get('max_delta',0) for r in rows)))
    print(read(_dest/'status.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--path',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('local/runs'))
    p.add_argument('--workers',type=int,default=6)
    verify(**vars(p.parse_args()))
