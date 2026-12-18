"""Check saved paired outputs and export Experiment A and B evidence."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .artifacts import array_hash, write_json
from .constraints import angle_constraints
from .sensitivity_schedule import controllers, read_curves
from .sweep_report import read, table, audit


def check_curve(folder, curve):
    with np.load(folder/'paths.npz') as data:
        d = data['shifted'][..., 2:] - data['baseline'][:, 2:]
        s = np.linalg.norm(d, axis=-1)/np.array(curve['deltas'])[:, None, None]
        np.testing.assert_allclose(s.mean(2), curve['sensitivity'], rtol=1e-12)
        np.testing.assert_array_equal(s[:, -1], 0)
        final = data['shifted'][:, -1, :, :2]-data['baseline'][:, :2]
        np.testing.assert_allclose(np.linalg.norm(final, axis=-1).mean(1), curve['deltas'])
    costs = read(folder/'costs.json')
    if any(c['failed_solves'] or c['model_calls'] != 64 for c in costs):
        raise ValueError('invalid probe')
    return [dict(angle=curve['angle'], mode=curve['mode'], step=i+1,
                 sensitivity=s[0, i].mean(), half_delta=s[1, i].mean(),
                 sample_sd=s[0, i].std(ddof=1), error=e, priority=e*s[0, i].mean())
            for i, e in enumerate(curve['error'])]


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#dbe3ea', lw=.7)
    ax.set_xticks([1, 16, 32, 46, 54, 64])
    ax.set_xlim(1, 64)
    ax.axvspan(45.5, 54.5, color='#f4e4bc', alpha=.55, lw=0)
    ax.set_xlabel('Sampling step')


def plot(curves, rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True, layout='constrained')
    fig.suptitle('Sensitivity of the final free coordinates to a single projection error',
                 fontsize=15, fontweight='bold', color='#18324a')
    for ax, angle in zip(axes, (10, 15, 20)):
        style(ax)
        ax.set_title(f'{angle}° constraint angle', loc='left', pad=12, fontweight='bold')
        for mode, color, label, ls in [('both', '#00766c', 'Both', '-'),
                                       ('fixed', '#b54922', 'Original', '--')]:
            s = np.array(curves[angle, mode]['sensitivity'][0])
            peak = s.argmax()+1
            ax.plot(range(1, 65), s, ls, lw=2.2, color=color, label=f'{label} · peak {peak}')
            ax.scatter(peak, s.max(), color=color, s=32, zorder=4, edgecolor='white')
        ax.legend(loc='upper left', frameon=False, fontsize=9)
        ax.set_ylim(-.004, .115)
    axes[0].set_ylabel('Mean paired displacement / perturbation')
    fig.savefig(output/'sensitivity.png', dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout='constrained')
    fig.suptitle('15°  /  Both     •     Allocation before the 380-sweep final step',
                 fontsize=14, fontweight='bold', color='#18324a')
    s = np.array(curves[15, 'both']['sensitivity'][0])
    e = np.array(curves[15, 'both']['error'])
    for ax in axes:
        style(ax)
    for v, color, label in [(e, '#697c92', 'One-sweep error'), (s, '#b54922', 'Sensitivity'),
                             (e*s, '#00766c', 'Product')]:
        axes[0].plot(range(1, 65), v/v.max(), color=color, lw=2, label=label)
    axes[0].set_ylabel('Fraction of each signal’s peak')
    for name, color, label in [('combined', '#697c92', 'Combined'), ('s-only', '#b54922', 'Sensitivity only'),
                               ('s-adaptive', '#00766c', 'Sensitivity × live error')]:
        counts = [np.fromstring(r['counts'], sep=' ') for r in rows
                  if r['angle'] == 15 and r['mode'] == 'both' and r['name'] == name]
        axes[1].step(range(1, 64), np.mean(counts, axis=0)[:-1], where='mid', label=label, color=color, lw=2)
    axes[1].set_ylabel('Sweeps per step')
    axes[0].legend(frameon=False, loc='center left', fontsize=9)
    axes[1].legend(frameon=False, loc='upper left', fontsize=9)
    fig.savefig(output/'allocation.png', dpi=165)
    plt.close(fig)


def run(validation: Path, study: Path, output: Path):
    cfg = read(study/'config.json')
    base = read(validation/'config.json')
    if (read(study/'status.json')['state'] != 'complete'
            or any(cfg[k] != v for k, v in base.items())
            or cfg['checkpoint']['sha256'] != base['checkpoint_sha256']):
        raise ValueError('incompatible runs')
    curves = read_curves(validation, base)
    if array_hash(np.load(validation/'source.npy')) != read(validation/'provenance.json')['source']:
        raise ValueError('validation source')
    rows, signals, summary = [], [], []
    index = dict(validation=str(validation), study=str(study), config=cfg, inputs={}, probes=[])
    for seed in cfg['seeds']:
        info = read(study/f'inputs-{seed}.json')
        index['inputs'][seed] = info
        with np.load(study/f'inputs-{seed}.npz') as inputs:
            if any(array_hash(inputs[k]) != info[k] for k in inputs.files):
                raise ValueError('input hash')
    for (angle, mode), curve in curves.items():
        signals.extend(check_curve(validation/f'{angle}-{mode}', curve))
        index['probes'].append({k: v for k, v in curve.items() if k not in ('sensitivity', 'error')})
        geom = read(study/f'geometry-{angle}.json')
        _, c, families = angle_constraints(angle, np.array(cfg['target'], float))
        if geom['rank'] != 2 or curve['rank'] != 2:
            raise ValueError('invalid geometry')
        methods = controllers(curve, cfg['reserve'], c, families)
        for seed in cfg['seeds']:
            folder = study/f'{angle}-{seed}-{mode}'
            with np.load(study/f'inputs-{seed}.npz') as data:
                ref = data['reference']
            with np.load(folder/'joint.npz') as data:
                joint = data['pre']
            for name, ctrl in methods.items():
                row = audit(folder, name, ctrl.plan if ctrl else None, cfg, joint, ref, c.A, c.b)
                if name in ('s-adaptive', 'error-only'):
                    counts = list(map(int, row['counts'].split()))
                    if len(counts) != 64 or min(counts) < 1 or counts[-1] != cfg['reserve']:
                        raise ValueError('invalid online allocation')
                rows.append(row)
        for name in methods:
            group = [r for r in rows if (r['angle'], r['mode'], r['name']) == (angle, mode, name)]
            entry = dict(angle=angle, mode=mode, name=name)
            for k in ('direct', 'sw1', 'mean_distance', 'pass_rate', 'post_mean_distance', 'post_pass_rate'):
                entry[k] = np.mean([r[k] for r in group])
            entry['worst_direct'] = max(r['direct'] for r in group)
            entry['max_distance'] = max(r['max_distance'] for r in group)
            entry['median_seconds'] = np.median([r['wall_seconds'] for r in group])
            summary.append(entry)
    output.mkdir(parents=True, exist_ok=True)
    table(output/'curves.csv', signals)
    table(output/'metrics.csv', rows)
    table(output/'summary.csv', summary)
    write_json(output/'run-index.json', index)
    plot(curves, rows, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('validation', 'study', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
