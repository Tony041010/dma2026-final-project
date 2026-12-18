"""Export the paired FM noise study. All comparisons use the same free axes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .angle_metrics import sliced_w1
from .artifacts import array_hash, write_json
from .renoise import FACTORS


def read(path):
    return json.loads(path.read_text())


def plot(path, row, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    titles = ('Fixed source', 'Endpoint noise only', 'Fresh source only', 'Both noises')
    colors = ('#59657d', '#b55d2c', '#066e98', '#00785d')
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.12, top=.825, wspace=.10, hspace=.27)
    fig.text(.05,.942,'Where the free coordinates land',fontsize=19,weight='bold',color='#142945')
    fig.text(.05,.897,f'Frozen 4D model   /   5° constraints   /   {row["steps"]} steps   /   First 512 paired samples'
             '   /   Dashed circle = 95% of the true conditional',fontsize=11,color='#41546a')
    for i, backend in enumerate(('joint','split8')):
        for j, factor in enumerate(FACTORS):
            ax = axes[i,j]
            key = f'{factor}-{backend}'
            with np.load(path/row['case']/f'{key}.npz') as data:
                x = data['pre'][:512,2:]
            target = row['target_mean'][2:]
            diameter = 2*np.sqrt(-2*np.log(.05)*row['target_covariance'][2][2])
            ax.add_patch(Ellipse(target, diameter, diameter, lw=1.5, ls='--',
                                 edgecolor='#172941', facecolor='none', zorder=3))
            ax.scatter(*x.T, s=7, color=colors[j], alpha=.40, linewidth=0)
            ax.set_aspect('equal', adjustable='box')
            ax.spines[['top','right']].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(alpha=.22)
            if not i:
                ax.set_title(titles[j], fontsize=12, weight='bold', color=colors[j], pad=10)
            if not j:
                ax.set_ylabel(('Joint projection' if not i else '8 alternating sweeps')+'   /   x₄',fontsize=11)
            v = row['methods'][key]['pre']['free_sliced_w1']
            ax.set_xlabel(f'x₃      SW₁ = {v:.4f}',fontsize=11)
    # The same extent on both dimensions keeps circles circular and retains all displayed tails.
    bounds = [*axes[0,0].get_xlim(), *axes[0,0].get_ylim()]
    axes[0,0].set(xlim=(min(bounds),max(bounds)),ylim=(min(bounds),max(bounds)))
    fig.text(.05,.028,'SW₁ uses all finite samples. Each column shares initial samples across rows.'
             ' Points show free coordinates before final correction.',fontsize=10,color='#41546a')
    fig.savefig(output/'learned.png',dpi=150)
    plt.close(fig)


def curate(validation: Path, confirmation: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    records, cases = [], []
    for label,path in [('validation',validation), ('confirmation',confirmation)]:
        if read(path/'status.json')['state'] != 'complete':
            raise ValueError('incomplete run')
        src_hash = array_hash(np.load(path/'sources.npy'))
        for row in read(path/'summary.json'):
            with np.load(path/f"inputs-{row['rho']}.npz") as arrays:
                if src_hash != row['source_hash'] or array_hash(arrays['reference']) != row['reference_hash']:
                    raise ValueError('unpaired sources or references')
            info = dict(run=label, velocity=row['velocity_source'], rho=row['rho'], angle=row['theta'])
            cases.append({**info, **{k:row[k] for k in ('source_hash','reference_hash','checkpoint_sha256',
                         'equivalences','paired_intervals','noise_floor','controls','setup_cost')}})
            for key,m in row['methods'].items():
                settings = row['settings_by_method'].get(key, {})
                # Direct discrepancy between output laws, distinct from a difference of errors.
                gap = None
                if settings:
                    joint = key.replace(settings['projector'], 'joint')
                    with np.load(path/row['case']/f'{key}.npz') as left, np.load(path/row['case']/f'{joint}.npz') as right:
                        x,y = left['pre'],right['pre']
                        if np.isfinite(x).all() and np.isfinite(y).all():
                            gap = sliced_w1(x[:,2:],y[:,2:])
                for phase in ('pre','post'):
                    metric = m[phase]
                    record = dict(**info, method=key, phase=phase, grid_steps=settings.get('grid_steps',row['steps']),
                                  repeats=settings.get('repeats',1), refresh=settings.get('refresh'),
                                  endpoint_noise=settings.get('endpoint_noise'), projector=settings.get('projector'),
                                  pre_free_sw1_vs_joint=gap)
                    for name,value in metric.items():
                        if name not in ('support','metric_population'):
                            record[name] = json.dumps(value) if isinstance(value,list) else value
                    for prefix,cost in [('cost_',m['cost_total']), ('terminal_',m['terminal_diagnostic_cost'])]:
                        record.update({prefix+k:v for k,v in cost.items()})
                    records.append(record)
            if info == dict(run='confirmation',velocity='learned',rho=.9,angle=5.):
                plot(confirmation,row,output)
    with (output/'metrics.csv').open('w',newline='') as f:
        keys = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    write_json(output/'run-index.json', {label:{'path':str(path), 'config':read(path/'config.json')}
                for label,path in [('validation',validation),('confirmation',confirmation)]})
    write_json(output/'checks.json', cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('validation','confirmation','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    curate(**vars(parser.parse_args()))
