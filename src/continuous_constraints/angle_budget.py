"""Paired 4D angle and sweep study. Use one BLAS thread per CPU worker."""
import argparse
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import tomllib
import numpy as np
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .angle_metrics import directions, sliced_w1, summarize_angle
from .angle_study import gaussian4
from .constraints import angle_constraints
from .flower import flower
from .sampling import reinterpolate, split_project, terminal


def finite_map(angle, target, sweeps):
    """Return the S-fold ordered map about the common origin, without extrapolation."""
    if not 0 < angle <= 90 or type(sweeps) is not int or sweeps < 1:
        raise ValueError('positive angle <=90 and positive integer sweeps required')
    _, _, families = angle_constraints(angle, target)
    m = np.eye(2)
    for c in families:
        n = c.A[0,:2]
        m = (np.eye(2) - np.outer(n,n)/(n@n)) @ m
    power = np.linalg.matrix_power(m, sweeps)

    def apply(x, batch, cost):
        if batch < len(x):
            raise ValueError('one population batch required')
        z = x.copy()
        z[:,:2] = (x[:,:2]-target) @ power.T + target
        cost.projection_calls += 1
        cost.projection_examples += len(x)
        return z
    return apply


def sorted_free(x):
    return np.sort(x[:,2:] @ directions(2).T, axis=0)


def free_distance(x, sorted_y):
    """Equal-size empirical SW1, also valid for integer reference size ratios."""
    if len(sorted_y) % len(x):
        raise ValueError('reference size must be a multiple of sample size')
    return float(np.abs(sorted_free(x)[:,None,:] -
                        sorted_y.reshape(len(x), -1, sorted_y.shape[1])).mean())


def sample(model, source, seed, mode, steps, c, correction):
    args = (model, source, steps, len(source), c)
    if mode == 'fixed':
        return reinterpolate(*args, correction=correction)
    if mode != 'both':
        raise ValueError(mode)
    return flower(*args, np.random.default_rng(seed+4), np.random.default_rng(seed+5),
                  correction=correction)


def inputs(path, cfg):
    data = gaussian4(.9)
    target = np.array([2.,2.])
    canonical = angle_constraints(90, target)[0]
    mean, cov = data.conditional(canonical)
    pools = {}
    for seed in cfg['seeds']:
        start = perf_counter()
        src = np.random.default_rng(seed).standard_normal((cfg['samples'],4))
        ref = data.conditional_draw(canonical,np.random.default_rng(seed+1),cfg['references'])
        ctrl = data.conditional_draw(canonical,np.random.default_rng(seed+2),len(src))
        elapsed = perf_counter()-start
        np.savez(path/f'inputs-{seed}.npz',source=src,reference=ref,control=ctrl)
        write_json(path/f'inputs-{seed}.json',dict(
            source=array_hash(src),reference=array_hash(ref),control=array_hash(ctrl),
            setup_and_sampling_seconds=elapsed,normal_draws=src.size+2*(len(ref)+len(ctrl)),
            control_sw1=sliced_w1(ctrl[:,2:],ref[:,2:]),target_mean=mean,target_covariance=cov))
        pools[seed]=(src,ref,sorted_free(ref))
    return pools, mean, cov


def measure(x, can, c, tol, ref, j):
    finite = np.isfinite(x).all(axis=1)
    y = x[finite]
    out = dict(finite=len(y), nonfinite=len(x)-len(y))
    if not len(y):
        return dict(**out, direct=None, sw1=None, feasible=0., supplied=0.)
    d = can.distance(y)
    r = np.linalg.norm(c.residual(y),axis=1)
    return dict(**out, direct=free_distance(y,j) if finite.all() else None,
                sw1=free_distance(y,ref) if finite.all() else None,
                feasible=float((d<=tol).sum()/len(x)), supplied=float((r<=tol).sum()/len(x)),
                max_distance=d.max(), mean_distance=d.mean(), max_residual=r.max(),
                mean=y[:,2:].mean(0), cov=np.cov(y[:,2:].T,ddof=0))


def passes(metrics, cfg):
    return (metrics['direct'] is not None and metrics['direct'] <= cfg['close']
            and metrics['feasible']==metrics['supplied']==1.)


def evaluate_case(model, cfg, path, pool, seed, mode, angle, phase, mean, cov):
    src, ref, ref_order = pool
    target = np.array([2.,2.])
    start = perf_counter()
    can, c, families = angle_constraints(angle,target)
    setup_time = perf_counter()-start
    prefix = path/f'{mode}-{angle:02d}-{seed}'
    prefix.mkdir(exist_ok=True)
    rows = []
    if phase == 'grid':
        with np.load(prefix/'0.npz') as saved:
            j = sorted_free(saved['pre'])
        budgets = range(cfg['increment'],cfg['cap']+1,cfg['increment'])
    else:
        budgets = [0,cfg['baseline']]
    for k in budgets:
        start = perf_counter()
        if k == 0:
            correction = None
        elif phase == 'base':
            def correction(x, batch, cost):
                return split_project(x, families, k, batch, cost)
        else:
            correction = finite_map(angle,target,k)
        setup = perf_counter()-start
        result = sample(model,src,seed,mode,cfg['steps'],c,correction)
        x = result.samples
        if k == 0:
            j = sorted_free(x)
        post = terminal(x,c,len(src))
        pre_m = measure(x,can,c,cfg['tolerance'],ref_order,j)
        post_m = measure(post.samples,can,c,cfg['tolerance'],ref_order,j)
        row = dict(seed=seed,mode=mode,angle=angle,sweeps=k,phase=phase,
                   implementation='joint' if not k else ('literal' if phase=='base' else 'matrix_power'),
                   geometry_seconds=setup_time if not rows else 0., map_setup_seconds=setup,
                   equivalent_family_projections_per_sample=2*k*cfg['steps'],
                   cost=asdict(result.cost),terminal=asdict(post.cost),pre=pre_m,post=post_m)
        if phase == 'base':
            for key, arr in [('before',x),('after',post.samples)]:
                row[key] = summarize_angle(arr,ref,can,c,mean,cov,cfg['tolerance'])
            np.savez_compressed(prefix/f'{k}.npz',pre=x,post=post.samples,**result.trace)
        else:
            np.savez(prefix/f'{k}.npz',pre=x,post=post.samples)
        rows.append(row)
        if phase=='grid' and passes(pre_m,cfg):
            break
    write_json(prefix/f'{phase}.json',rows)
    return (mode,angle,seed,phase,k,round(float(pre_m['direct']),7),passes(pre_m,cfg))


def grid_job(job):
    mode,angle,seed=job
    return evaluate_case(_model,_cfg,_path,_pools[seed],seed,mode,angle,'grid',_mean,_cov)


def run(config, checkpoint, output, workers):
    global _model,_cfg,_path,_pools,_mean,_cov
    import torch
    from .model import load_checkpoint
    torch.set_num_threads(1)
    _cfg = tomllib.loads(config.read_text())
    _model, meta = load_checkpoint(checkpoint)
    if meta['architecture']['dimension']!=4 or meta['training_config']['rho'] != .9:
        raise ValueError('requires 4D rho=.9 checkpoint')
    _model.velocity(np.zeros((1,4)),0.)
    _path = fresh_directory(output,'angle-budget')
    print(_path,flush=True)
    write_json(_path/'config.json',dict(**_cfg,workers=workers,batch=_cfg['samples'],
               rho=.9,target=[2,2],dtype='float64',torch_threads=1,checkpoint=meta,
               seeds_by_role='source 0, reference +1, control +2, eta +4, epsilon +5'))
    prov=provenance(Path(__file__).resolve().parents[2])
    prov.update(learned_model=True,checkpoint=meta)
    write_json(_path/'provenance.json',prov)
    _pools,_mean,_cov = inputs(_path,_cfg)
    jobs=[(m,a,s) for a in _cfg['angles'] for s in _cfg['seeds'] for m in ('both','fixed')]
    write_json(_path/'status.json',dict(state='base'))
    for m,a,s in jobs:
        print(evaluate_case(_model,_cfg,_path,_pools[s],s,m,a,'base',_mean,_cov),flush=True)
    write_json(_path/'status.json',dict(state='grid'))
    # Linux CPU only. The warmed checkpoint and input arrays are read-only across forks.
    with get_context('fork').Pool(workers) as pool:
        for result in pool.imap_unordered(grid_job,jobs):
            print(result,flush=True)
    write_json(_path/'status.json',dict(state='complete',cases=len(jobs)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('local/runs'))
    parser.add_argument('--workers',type=int,default=6)
    run(**vars(parser.parse_args()))
