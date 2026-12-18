"""Independent block-coordinate checks and compact evidence for CIFAR PPR."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .artifacts import array_hash, write_json
from .cifar_model import ARCHIVE_MD5, digest
from .cifar_ppr import methods
from .sweep_report import read, table


def block(x):
    return x.reshape(-1, 3, 8, 4, 8, 4).swapaxes(3, 4).reshape(-1, 3, 64, 16)


def image(x):
    return x.reshape(-1, 3, 8, 8, 4, 4).swapaxes(3, 4).reshape(-1, 3, 32, 32)


def component(z, mask):
    missing = ~mask
    return missing*(z-(z*missing).sum(-1, keepdims=True)/missing.sum(-1, keepdims=True))


def norm(z):
    return np.linalg.norm(z.reshape(len(z), -1), axis=1)


def check_input(folder):
    meta = read(folder/'input.json')
    with np.load(folder/'input.npz') as f:
        if any(array_hash(f[k]) != meta[k] for k in f.files):
            raise ValueError('input mismatch')
        return (np.repeat(f['images'].astype(float)/127.5-1, meta['copies'], axis=0),
                np.repeat(f['mask'], meta['copies'], axis=0))


def check_samples(path, record, x, mask, joint, tol):
    """Use the feasible original as an independent origin for the tangent plane."""
    with np.load(path) as f:
        pre, post = f['pre'], f['post']
    if not np.isfinite(pre).all() or not np.isfinite(post).all():
        raise ValueError(f'inspect retained nonfinite outputs at {path}')
    for label, y in [('pre', pre), ('post', post)]:
        rec = record[label]
        err = block(y-x)
        normal = err-component(err, mask)
        supplied = np.hypot(norm(err*mask), norm(err.mean(-1)))
        distance = norm(normal)
        n = np.sqrt((~mask).sum((1, 2, 3))*3)
        delta = norm(component(block(y-joint), mask))/(2*n)
        rmse = norm(err*(~mask))/(2*n)
        passed = (supplied <= tol) & (distance <= tol)
        np.testing.assert_allclose([distance.mean(), delta.mean(), rmse.mean(),
                                    (-20*np.log10(rmse)).mean(), passed.mean()],
                                   [rec[k] for k in ('mcv', 'to_joint', 'hidden_rmse',
                                                    'hidden_psnr', 'feasible')], atol=2e-12, rtol=1e-11)
        np.testing.assert_allclose(delta, rec['by_draw']['to_joint'], atol=2e-13)
        if label == 'post' and not passed.all():
            raise ValueError('repair failed')
    np.testing.assert_allclose(component(block(pre-post), mask), 0., atol=1e-13)


def calibration(validation, curve, transfer, output):
    _, mask = check_input(validation/'validation')
    with np.load(validation/'probes.npz') as data:
        for label, key, h in [('full', 'sensitivity', .01), ('half', 'half', .005)]:
            observed = [(norm(component(block(y-data['reference']), mask))/np.sqrt(3072)/h).mean()
                        for y in data[label]]
            np.testing.assert_allclose(observed, curve[key], atol=1e-12)
    s, e = np.array(curve['sensitivity']), np.array(curve['error'])
    table(output/'sensitivity.csv', [dict(step=i+1, sensitivity=v, half_delta=curve['half'][i],
          error=e[i], product=v*e[i], gaussian15=transfer[i]) for i, v in enumerate(s)])


def differences(groups, output):
    # Average draws within each image before resampling paired test images.
    rng = np.random.default_rng(20262150)
    results = []
    for (name, k), current in groups.items():
        if name != 's-adaptive':
            continue
        for (control, b), other in groups.items():
            if b != k or control == name:
                continue
            for key in ('to_joint', 'hidden_mse'):
                def values(items):
                    v = np.concatenate([r['pre']['by_draw'][key] for r in items])
                    return (-10*np.log10(v) if key == 'hidden_mse' else v).reshape(-1, 2).mean(1)
                d = values(current)-values(other)
                means = rng.choice(d, (2000, len(d))).mean(1)
                results.append(dict(budget=k*64, control=control,
                    metric='hidden_psnr' if key == 'hidden_mse' else key,
                    delta=d.mean(), low=np.quantile(means, .025), high=np.quantile(means, .975),
                    wins=int((d > 0 if key == 'hidden_mse' else d < 0).sum())))
    table(output/'paired.csv', results)


def plots(curve, transfer, groups, summary, study, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout='constrained')
    teal, red, gray = '#00766c', '#b44920', '#506683'
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.23)
    for ax in axes[:2]:
        ax.set(xlim=(1, 64), xticks=[1, 16, 32, 48, 61], xlabel='Sampling step')
    for v, color, label in [(transfer, gray, '4D, Both (15°)'),
                             (curve['sensitivity'], teal, 'CIFAR-10, PPR'),
                             (np.multiply(curve['sensitivity'], curve['error']), red, 'CIFAR-10, S × error')]:
        axes[0].plot(range(1, 65), v/np.max(v), lw=2, color=color, label=label)
    axes[0].set(title='When does an error matter?', ylabel='Fraction of each peak')
    for name, color, label in [('flat-reserve', gray, 'Flat + reserve'),
                               ('transfer', red, '4D sensitivity'), ('s-adaptive', teal, 'CIFAR-10 sensitivity')]:
        avg = np.mean([r['counts'] for r in groups[name, 8]], axis=0)
        axes[1].step(range(1, 64), avg[:-1], where='mid', color=color, lw=2, label=label)
    axes[1].set(title='512 sweeps, 112 reserved for step 64', ylabel='Mean sweeps on steps 1–63')
    points = [r for r in summary if r['name'] == 'uniform']
    axes[2].semilogy([r['k'] for r in points], [r['to_joint'] for r in points], 'o-', color=gray, label='Uniform')
    for name, color, label in [('offline', red, 'Offline'), ('s-adaptive', teal, 'S adaptive')]:
        part = [r for r in summary if r['name'] == name]
        axes[2].semilogy([r['k'] for r in part], [r['to_joint'] for r in part],
                         's--', color=color, label=label, markerfacecolor='none', markersize=8)
    axes[2].set(xlabel='Average sweeps per step', ylabel='Paired tangent RMSE to joint',
                title='Agreement with joint projection', xticks=[1, 8, 16, 30, 48, 64])
    for ax in axes:
        ax.legend(loc='upper left' if ax != axes[2] else 'upper right', frameon=False, fontsize=9)
    fig.savefig(output/'scheduling.png', dpi=170)
    plt.close(fig)

    # First draw of first four images, fixed regardless of quality.
    seed = read(study/'config.json')['seeds'][0]
    folder = study/str(seed)
    x, mask = check_input(folder)
    shown = [('Original', x), ('8×8 means', block(x).mean(-1).reshape(-1, 3, 8, 8)),
             ('Known pixels', image(mask*block(x)))]
    for title, tag in [('Uniform · 1', 'uniform-1'), ('Uniform · 8', 'uniform-8'),
                       ('S adaptive · 8', 's-adaptive-8'), ('Joint', 'joint-0')]:
        with np.load(folder/(tag+'.npz')) as f:
            shown.append((title, f['pre']))
    fig, axes = plt.subplots(4, len(shown), figsize=(11.2, 6.6), layout='constrained')
    for i, (title, arr) in enumerate(shown):
        axes[0, i].set_title(title, fontsize=11)
        for j in range(4):
            axes[j, i].imshow(np.clip(arr[2*j].transpose(1, 2, 0)/2+.5, 0, 1), interpolation='nearest')
            axes[j, i].set_axis_off()
    fig.savefig(output/'reconstructions.png', dpi=155)
    plt.close(fig)


def run(study: Path, output: Path, timing: Path):
    cfg, prov = read(study/'config.json'), read(study/'provenance.json')
    validation = Path(prov['validation'])
    train = Path(prov['checkpoint_path']).parent
    if (read(study/'status.json')['curve'] != digest(validation/'curve.json')
            or prov['checkpoint'] != read(validation/'provenance.json')['checkpoint']
            or digest(train/'checkpoint.pt') != prov['checkpoint'] or prov['archive_md5'] != ARCHIVE_MD5):
        raise ValueError('inconsistent run metadata')
    output.mkdir(parents=True, exist_ok=True)
    curve = read(validation/'curve.json')
    transfer = read(study/'transfer.json')
    curve['transfer'] = transfer['transfer']
    calibration(validation, curve, curve['transfer'], output)
    plans = methods(cfg, curve)
    groups = {key: [] for key in plans}
    rows, summary, fills = [], [], []
    for seed in cfg['seeds']:
        folder = study/str(seed)
        x, mask = check_input(folder)
        fills.append(read(folder/'fill.json')['hidden_psnr'])
        with np.load(folder/'joint-0.npz') as f:
            joint = f['pre']
        for (name, k), plan in plans.items():
            tag = f'{name}-{k}'
            rec = read(folder/(tag+'.json'))
            counts, cost = rec['counts'], rec['cost']
            if (len(counts) != 64 or sum(counts) != cost['sweeps'] or sum(counts) != 64*k
                    or (plan is not None and counts != plan) or (k and min(counts) < 1)
                    or cost['model_calls'] != 190 or cost['vjps'] != 63
                    or cost['joint'] != (64 if name == 'joint' else 0)):
                raise ValueError(f'check cost {tag}')
            check_samples(folder/(tag+'.npz'), rec, x, mask, joint, cfg['tolerance'])
            groups[name, k].append(rec)
            row = dict(seed=seed, name=name, k=k, **cost, family_calls=rec['family_calls'],
                       model_examples=rec['model_examples'], terminal_seconds=rec['terminal_seconds'])
            for phase in ('pre', 'post'):
                row.update({phase+'_'+a: v for a, v in rec[phase].items() if a != 'by_draw'})
            rows.append(dict(row, counts=' '.join(map(str, counts))))
    for (name, k), part in groups.items():
        row = dict(name=name, k=k, sweeps=k*64)
        for phase in ('pre', 'post'):
            for key in ('mcv', 'supplied', 'feasible', 'to_joint', 'hidden_rmse', 'hidden_psnr',
                        'diversity', 'outside'):
                row[('' if phase == 'pre' else 'post_')+key] = np.mean([r[phase][key] for r in part])
        row.update(max_distance=max(r['pre']['max_distance'] for r in part),
                   median_seconds=np.median([r['cost']['seconds'] for r in part]))
        summary.append(row)
    times = read(timing/'timings.json')
    if (Path(read(timing/'provenance.json')['study']).resolve() != study.resolve()
            or len(times) != 20 or any(r['max_change'] > 1e-10 for r in times)):
        raise ValueError('timing replay')
    table(output/'timing.csv', times)
    table(output/'metrics.csv', rows)
    table(output/'summary.csv', summary)
    differences(groups, output)
    write_json(output/'run-index.json', dict(study=str(study), timing=str(timing), train=str(train), validation=str(validation),
               config=cfg, training=read(train/'status.json'), archive_md5=ARCHIVE_MD5,
               validation_curve=digest(validation/'curve.json'), transfer=transfer['sha256'],
               bootstrap_seed=20262150, fill_psnr=fills,
               inputs=[read(study/str(s)/'input.json') for s in cfg['seeds']]))
    plots(curve, curve['transfer'], groups, summary, study, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--timing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(**vars(parser.parse_args()))
