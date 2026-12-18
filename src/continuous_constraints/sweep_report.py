"""Audit and export paired scheduling results from saved populations."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .angle_metrics import sliced_w1
from .artifacts import array_hash, write_json
from .sweep_schedule import BUDGET, STEPS, study_plans


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(folder, name, plan, cfg, joint, ref, matrix, rhs):
    r = read(folder/f'{name}.json')
    cost = r['cost']
    n, tol = cfg['samples'], cfg['tolerance']
    total = 0 if name == 'joint' else BUDGET
    calls = 2*total if total else STEPS
    residual_calls = {'adaptive': 64, 'error-only': 63, 's-adaptive': 63}.get(name, 0)
    if (cost['model_calls'] != STEPS or cost['model_examples'] != n*STEPS
            or cost['sweeps'] != total or sum(r['counts']) != total
            or cost['projection_linear_solves'] != calls or cost['family_projection_calls'] != 2*total
            or cost['residual_calls'] != residual_calls
            or r['terminal']['projection_linear_solves'] != 1
            or cost['failed_solves'] or r['terminal']['failed_solves']):
        raise ValueError(f'cost mismatch {folder}/{name}')
    if plan is not None and plan != r['counts']:
        raise ValueError('plan mismatch')
    with np.load(folder/f'{name}.npz') as data:
        pre, post = data['pre'], data['post']
    np.testing.assert_array_equal(pre[:, 2:], post[:, 2:])
    row = {k: r[k] for k in ('angle', 'mode', 'name', 'seed')}
    for prefix, x, m in [('', pre, r['pre']), ('post_', post, r['post'])]:
        d = np.linalg.norm(x[:, :2]-2, axis=1)
        residual = np.linalg.norm(x @ matrix.T-rhs, axis=1)
        passed = (d <= tol) & (residual <= tol)
        if len(x) != n or not np.isfinite(x).all() or (prefix and not passed.all()):
            raise ValueError(f'inspect incomplete population {folder}/{name}')
        np.testing.assert_allclose([d.mean(), d.max(), residual.max()],
                                   [m['mean_distance'], m['max_distance'], m['max_residual']],
                                   rtol=0, atol=1e-14)
        row[prefix+'pass_rate'] = passed.mean()
        for key in ('finite', 'nonfinite', 'sw1', 'direct', 'feasible', 'supplied',
                    'mean_distance', 'max_distance', 'max_residual'):
            row[prefix+key] = m[key]
    np.testing.assert_allclose([row['sw1'], row['direct']],
                               [sliced_w1(pre[:, 2:], y[:, 2:]) for y in (ref, joint)], atol=1e-12, rtol=0)
    row.update(cost, terminal_seconds=r['terminal']['wall_seconds'], counts=' '.join(map(str, r['counts'])))
    return row


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for mode, color, label in [('both', '#00766c', 'Both'), ('fixed', '#ae5025', 'Original')]:
        subset = [r for r in rows if r['mode'] == mode and r['angle'] == 15 and r['phase'] == 'main']
        starts = np.arange(1, 64, 9)
        seeds = sorted({r['seed'] for r in subset})
        by_key = {(r['seed'], r['name']): r['direct'] for r in subset}
        delta = np.array([[by_key[s, f'cut-{i:02d}']-by_key[s, 'uniform'] for i in starts] for s in seeds])
        axes[0].plot(starts, delta.T, color=color, alpha=.22, lw=1)
        axes[0].plot(starts, delta.mean(0), 'o-', color=color, label=label)
    axes[0].axhline(0, color='#666666', lw=.8)
    axes[0].set_xticks(starts, [f'{i}–{i+8}' for i in starts], rotation=25)
    axes[0].set(title='Where does cutting sweeps hurt most?', xlabel='Steps reduced to 18 sweeps',
                ylabel='Change in free SW₁ to joint vs uniform')
    for name, color in [('uniform', '#596273'), ('increasing', '#00766c'), ('adaptive', '#ae5025')]:
        arr = [np.fromstring(r['counts'], sep=' ') for r in rows if r['phase'] == 'main'
               and r['angle'] == 15 and r['mode'] == 'both' and r['name'] == name]
        axes[1].step(range(1, 65), np.mean(arr, axis=0), where='mid', label=name.title(), color=color, lw=2)
    axes[1].axvspan(45.5, 54.5, color='#e6deba', alpha=.45)
    axes[1].set(title='How the same 1,920 sweeps were spent', xlabel='Sampling step',
                ylabel='Sweeps per step, Both', xlim=(1, 64), ylim=(0, 57))
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, loc='upper left')
    fig.savefig(output/'windows.png', dpi=160)
    plt.close(fig)


def run(main: Path, followup: Path, output: Path):
    rows, summary, index = [], [], {}
    used = set()
    for phase, path in [('main', main), ('followup', followup)]:
        cfg = read(path/'config.json')
        if read(path/'status.json')['state'] != 'complete' or used.intersection(cfg['seeds']):
            raise ValueError('require complete independent pools')
        used.update(cfg['seeds'])
        index[phase] = dict(path=str(path), config=cfg, inputs={})
        for seed in cfg['seeds']:
            info = read(path/f'inputs-{seed}.json')
            index[phase]['inputs'][seed] = info
            with np.load(path/f'inputs-{seed}.npz') as data:
                if any(array_hash(data[k]) != info[k] for k in data.files):
                    raise ValueError('input hash')
                ref = data['reference']
            for angle in cfg['angles']:
                geom = read(path/f'geometry-{angle}.json')
                if geom['rank'] != 2:
                    raise ValueError('rank')
                for mode in ('both', 'fixed'):
                    folder = path/f'{angle}-{seed}-{mode}'
                    with np.load(folder/'joint.npz') as data:
                        joint = data['pre']
                    for name, plan in study_plans(cfg, angle).items():
                        row = audit(folder, name, plan, cfg, joint, ref, np.array(geom['A']), geom['b'])
                        rows.append(dict(phase=phase, **row))
    keys = ('phase', 'angle', 'mode', 'name')
    for group in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        part = [r for r in rows if tuple(r[k] for k in keys) == group]
        result = dict(zip(keys, group))
        for k in ('direct', 'sw1', 'mean_distance', 'pass_rate', 'post_mean_distance', 'post_pass_rate'):
            result[k] = np.mean([r[k] for r in part])
        result['worst_direct'] = max(r['direct'] for r in part)
        result['max_distance'] = max(r['max_distance'] for r in part)
        result['median_seconds'] = np.median([r['wall_seconds'] for r in part])
        summary.append(result)
    output.mkdir(parents=True, exist_ok=True)
    table(output/'metrics.csv', rows)
    table(output/'summary.csv', summary)
    write_json(output/'run-index.json', index)
    plot(rows, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('main', 'followup', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
