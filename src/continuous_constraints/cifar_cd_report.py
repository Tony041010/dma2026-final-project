"""Independent QR checks, paired summaries and figures for the CIFAR C/D study."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from .artifacts import array_hash, write_json
from .cifar_cd import read, schedules
from .cifar_model import digest
from .sweep_report import table

TEAL, RED, GRAY = '#00776b', '#ba4b24', '#506783'


def load_input(folder):
    meta = read(folder/'inputs.json')
    with np.load(folder/'inputs.npz') as f:
        if any(array_hash(f[k]) != v for k, v in meta['hashes'].items()):
            raise ValueError('input hash')
        truth = np.repeat(f['images'].astype(float)/127.5-1, meta['copies'], axis=0)
        mask = f['mask'].reshape(-1, 8, 8, 4, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 1024)
    return truth, np.repeat(mask, meta['copies'], axis=0)


class Check:
    """Build an independent row-space basis in raster order."""
    def __init__(self, problem, mask, sigma):
        self.problem = problem
        self.mask = mask if problem == 'D' else np.zeros_like(mask)
        self.n = 3*int((~self.mask[0]).sum())
        if problem == 'C':
            a = np.kron(np.eye(8), np.ones((1, 4))/4)
            b = np.pad(np.kron(np.eye(7), np.ones((1, 4))/4), ((0, 0), (2, 2)))
            self.h = np.vstack([np.kron(a, a), np.kron(b, b)])
            self.q, _ = np.linalg.qr(self.h.T)
        else:
            from numpy.lib.stride_tricks import sliding_window_view
            padded = np.pad(np.eye(32), ((3, 3), (0, 0)), mode='reflect')
            w = np.exp(-.5*((np.arange(10)-4.5)/sigma)**2)
            h = sliding_window_view(padded, 10, axis=0)[::4]@(w/w.sum())
            self.h = np.kron(h, h)
            self.q, _ = np.linalg.qr((self.h[None]*(~mask[:, None, :])).transpose(0, 2, 1))

    def free(self, x):
        z = x.reshape(-1, 3, 1024)*(~self.mask[:, None, :])
        return z-(z@self.q)@self.q.swapaxes(-1, -2)

    def tangent_rms(self, x):
        return np.linalg.norm(self.free(x).reshape(len(x), -1), axis=1)/np.sqrt(3072)

    def verify(self, arr, truth, joint, rec, tol):
        if not np.isfinite(arr).all():
            raise ValueError('inspect failed images in run')
        norm = lambda x: np.linalg.norm(x.reshape(len(arr), -1), axis=1)
        z = (arr-truth).reshape(-1, 3, 1024)
        d = norm(z-self.free(z))
        supplied = np.hypot(norm(z@self.h.T), norm(z*self.mask[:, None]))
        error = norm(z*(~self.mask[:, None]))/(2*np.sqrt(self.n))
        delta = norm(self.free(arr-joint))/(2*np.sqrt(self.n))
        for k, v in dict(mcv=d, supplied=supplied, rmse=error, psnr=-20*np.log10(error),
                         to_joint=delta).items():
            np.testing.assert_allclose(v, rec['per_draw'][k], rtol=1e-9, atol=2e-12)
        if int(((d <= tol) & (supplied <= tol)).sum()) != rec['passed']:
            raise ValueError('feasibility disagreement')


def probe_report(path, cfg, problem):
    curve = read(path/problem/'curve.json')
    _, mask = load_input(path/'pool')
    check = Check(problem, mask, cfg['sigma'])
    with np.load(path/problem/'probes.npz') as f:
        for key, label, delta in [('full', 'sensitivity', cfg['delta']), ('half', 'half', cfg['delta']/2)]:
            base = f['base']
            actual = [check.tangent_rms(out-base).mean()/delta for out in f[key]]
            np.testing.assert_allclose(actual, curve[label], atol=1e-11)
    return curve


def reconstruction(study, cfg, problem, output):
    folder = study/str(cfg['seeds'][0])
    x, mask = load_input(folder)
    check = Check(problem, mask, cfg['sigma'])
    obs = x.reshape(-1, 3, 1024)@check.h.T
    if problem == 'C':
        first = ('Aligned 8×8', obs[:, :, :64].reshape(-1, 3, 8, 8))
        second = ('Shifted 7×7', obs[:, :, 64:].reshape(-1, 3, 7, 7))
    else:
        first = ('Known pixels', x*mask.reshape(-1, 1, 32, 32))
        second = ('Blurred 8×8', obs.reshape(-1, 3, 8, 8))
    panels = [('Original', x), first, second]
    for title, key in [('Uniform 256', 'uniform-256'), ('Adaptive 256', 'adaptive-256'),
                       ('Adaptive 1,920', 'adaptive-1920'), ('Joint', 'joint-0')]:
        with np.load(folder/problem/(key+'.npz')) as data:
            panels.append((title, data['pre']))
    fig, axes = plt.subplots(4, len(panels), figsize=(11.5, 6.9), layout='constrained')
    fig.suptitle({'C': 'C   /   Overlapping block averages', 'D': 'D   /   Known pixels and blurred samples'}[problem],
                 fontweight='bold', color='#17354b', fontsize=15)
    for col, (title, arr) in enumerate(panels):
        axes[0, col].set_title(title, fontsize=10)
        for i in range(4):
            axes[i, col].imshow(np.clip(.5+.5*arr[2*i].transpose(1, 2, 0), 0, 1), interpolation='nearest')
            axes[i, col].set_axis_off()
    fig.savefig(output/f'reconstruction-{problem}.png', dpi=155)
    plt.close(fig)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.22)


def figures(groups, curves, summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4), layout='constrained')
    for ax, (problem, color) in zip(axes, [('C', TEAL), ('D', RED)]):
        style(ax)
        v = np.array(curves[problem]['sensitivity'])
        peak = int(v.argmax()+1)
        ax.set(title='C  ·  Overlapping averages' if problem == 'C' else 'D  ·  Blur and known pixels',
               xlabel='Sampling step', xlim=(1, 64), xticks=[1, 16, 32, 48, 64], ylim=(-.001, v.max()*1.23))
        ax.plot(range(1, 65), v, color=color, lw=2.5, label='Perturbation 0.010')
        ax.plot(range(1, 65), curves[problem]['half'], color=GRAY, lw=1, ls='--', label='Perturbation 0.005')
        ax.scatter(peak, v.max(), color=color, zorder=5)
        ax.annotate(f'Step {peak}  ·  {v.max():.4f}', (peak, v.max()), xytext=(-6, 12),
                    textcoords='offset points', ha='right', color=color, weight='bold')
        ax.legend(frameon=False, loc='upper left', fontsize=9)
        ax.set_ylabel('Tangent RMS change / perturbation')
    fig.savefig(output/'sensitivity.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.1), layout='constrained')
    for r, p in enumerate('CD'):
        for j, (key, label) in enumerate([('to_joint', 'Tangent RMSE to joint'),
                                            ('mcv', 'Mean constraint violation'),
                                            ('seconds', 'Sampler seconds / 24 draws')]):
            ax = axes[r, j]
            style(ax)
            for name, color, marker in [('uniform', GRAY, 'o'), ('flat', '#9369b1', 's'),
                                        ('offline', RED, '^'), ('adaptive', TEAL, 'D')]:
                subset = [v for v in summary if v['problem']==p and v['name']==name]
                ax.plot([v['budget'] for v in subset], [v[key] for v in subset], marker=marker,
                        color=color, ms=5, lw=1.6, label='Flat + reserve' if name=='flat' else name.title(),
                        markerfacecolor='none' if name=='adaptive' else color)
            if j < 2:
                ax.set_yscale('log')
                if j == 1:
                    ax.axhline(1e-10, color='#656565', ls=':', lw=1.1)
            else:
                joint = next(v[key] for v in summary if v['problem']==p and v['name']=='joint')
                ax.axhline(joint, label='Joint', color='black', ls='--')
                ax.legend(frameon=False, fontsize=8, ncol=2)
            ax.set(title=f'{p}   /   {label}', xlabel='Total sweeps', xticks=[256, 512, 1024, 1920])
    fig.savefig(output/'budget.png', dpi=155)
    plt.close(fig)


def paired(groups, output):
    rng = np.random.default_rng(20262250)
    rows = []
    for (p, name, b), data in groups.items():
        if name != 'adaptive':
            continue
        for control in ('uniform', 'flat', 'offline', 'joint', 'fixed112'):
            other = groups.get((p, control, 0 if control=='joint' else b))
            if not other:
                continue
            for metric in ('psnr', 'to_joint'):
                def means(group):
                    arr = np.array([x['pre']['per_draw'][metric] for x in group])
                    return arr.reshape(-1, 2).mean(1)
                d = means(data)-means(other)
                limits = np.quantile(rng.choice(d, (2000, len(d))).mean(1), [.025, .975])
                rows.append(dict(problem=p, budget=b, control=control, metric=metric,
                                 delta=d.mean(), low=limits[0], high=limits[1],
                                 wins=int((d>0 if metric=='psnr' else d<0).sum())))
    table(output/'paired.csv', rows)


def run(study: Path, output: Path):
    cfg, prov = read(study/'config.json'), read(study/'provenance.json')
    validation = Path(prov['validation'])
    if (read(study/'status.json')['state'] != 'complete' or read(validation/'config.json') != cfg
            or read(validation/'provenance.json')['checkpoint'] != prov['checkpoint']):
        raise ValueError('incompatible inputs')
    output.mkdir(parents=True, exist_ok=True)
    index = dict(study=str(study), calibration=str(validation), config=cfg, bootstrap_seed=20262250,
                 validation_inputs=read(validation/'pool'/'inputs.json'), inputs={}, geometries={}, probes={})
    curves, rows, summary, groups, signals = {}, [], [], {}, []
    for problem in 'CD':
        if digest(validation/problem/'curve.json') != read(validation/'status.json')[problem]:
            raise ValueError('curve changed')
        curve = curves[problem] = probe_report(validation, cfg, problem)
        index['probes'][problem] = {k: v for k, v in curve.items() if not isinstance(v, list)}
        for i, val in enumerate(curve['sensitivity']):
            signals.append(dict(problem=problem, step=i+1, sensitivity=val, half=curve['half'][i],
                                error=curve['error'][i], priority=val*curve['error'][i]))
        for seed in cfg['seeds']:
            root = study/str(seed)
            folder = root/problem
            index['inputs'][seed] = read(root/'inputs.json')
            geom = index['geometries'][f'{problem}-{seed}'] = read(folder/'geometry.json')
            truth, mask = load_input(root)
            check = Check(problem, mask, cfg['sigma'])
            with np.load(folder/'joint-0.npz') as f:
                joint = f['pre']
            for (name, b), (reserve, plan) in schedules(cfg, curve, geom['q']).items():
                stem = f'{name}-{b}'
                rec = read(folder/(stem+'.json'))
                cost = rec['cost']
                if (sum(rec['counts']) != b or cost['sweeps'] != b or len(rec['counts'])!=64
                        or (plan is not None and rec['counts'] != plan)
                        or (reserve and rec['counts'][-1] != reserve) or (b and min(rec['counts'])<1)
                        or cost['model_calls'] != 190 or cost['vjps'] != 63
                        or cost['joint'] != (64 if not b else 0)
                        or cost['residuals'] != (63 if plan is None else 0)):
                    raise ValueError(stem)
                row = dict(problem=problem, seed=seed, name=name, budget=b, reserve=reserve,
                           position=rec['position'], projection_seconds=rec['projection_seconds'],
                           terminal_seconds=rec['terminal_seconds'], family_calls=rec['family_calls'],
                           model_examples=rec['model_examples'], **cost)
                with np.load(folder/(stem+'.npz')) as data:
                    for phase in ('pre', 'post'):
                        check.verify(data[phase], truth, joint, rec[phase], cfg['tolerance'])
                        row.update({phase+'_'+k: v for k,v in rec[phase].items() if k != 'per_draw'})
                if rec['post']['feasible'] != 1:
                    raise ValueError('terminal repair failed')
                rows.append(dict(row, counts=' '.join(map(str, rec['counts']))))
                groups.setdefault((problem, name, b), []).append(rec)
        reconstruction(study, cfg, problem, output)
    for (problem, name, b), group in groups.items():
        row = dict(problem=problem, name=name, budget=b)
        for phase in ('pre', 'post'):
            for key in ('feasible', 'mcv', 'supplied', 'psnr', 'rmse', 'to_joint', 'diversity', 'outside'):
                row[('' if phase=='pre' else 'post_')+key] = np.mean([v[phase][key] for v in group])
        row['max_distance'] = max(v['pre']['max_distance'] for v in group)
        row['seconds'] = np.median([v['cost']['seconds'] for v in group])
        row['projection_seconds'] = np.median([v['projection_seconds'] for v in group])
        row['other_seconds'] = np.median([v['cost']['seconds']-v['projection_seconds'] for v in group])
        row['terminal_seconds'] = np.median([v['terminal_seconds'] for v in group])
        summary.append(row)
    if len(rows) != read(study/'status.json')['trajectories']:
        raise ValueError('incomplete report')
    table(output/'sensitivity.csv', signals)
    table(output/'metrics.csv', rows)
    table(output/'summary.csv', summary)
    write_json(output/'run-index.json', index)
    paired(groups, output)
    figures(groups, curves, summary, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(**vars(parser.parse_args()))
