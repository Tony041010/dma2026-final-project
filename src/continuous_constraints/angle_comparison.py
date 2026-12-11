"""Curate saved angle-study evidence; never launches sampling or training."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from .artifacts import write_json, array_hash


def curate(oracle: Path, learned: Path, training: Path, screen: Path, output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    paths = {'oracle':oracle,'learned':learned,'training':training,'screen':screen}
    for label,path in paths.items():
        if json.loads((path/'status.json').read_text())['state']!='complete':
            raise ValueError(f'{label} run is not complete')
    runs = {k:json.loads((paths[k]/'summary.json').read_text()) for k in ['oracle','learned','screen']}
    # Validate paired source/reference contract across the reported learned setting.
    for row in runs['learned']:
        match = next(r for r in runs['oracle'] if (r['rho'],r['theta'],r['steps'])==(row['rho'],row['theta'],row['steps']))
        if any(row[k]!=match[k] for k in ['source_hash','reference_hash']):
            raise ValueError('oracle/learned source or reference pairing mismatch')
        a = np.load(oracle/'sources.npy')
        b = np.load(learned/'sources.npy')
        np.testing.assert_array_equal(a,b)
    write_json(output/'run-index.json',{k:str(p) for k,p in paths.items()})
    records = []
    exact = []
    for source,rows in runs.items():
        for row in rows:
            exact.append({'run':source,'rho':row['rho'],'theta':row['theta'],'steps':row['steps'],
                          'population':json.loads((paths[source]/row['case']/'oracle-population.json').read_text())})
            for key,method in row['methods'].items():
                for phase in ['pre','post']:
                    metric = method[phase]
                    record = dict(run=source,rho=row['rho'],angle=row['theta'],steps=row['steps'],kind=row['kind'],method=key,phase=phase)
                    record.update({k:metric.get(k) for k in ['attempts','finite','nonfinite','canonical_feasible_fraction',
                        'supplied_feasible_fraction','canonical_distance_mean','canonical_distance_max','supplied_residual_mean',
                        'free_sliced_w1','free_sliced_energy','ambient_sliced_w1','free_moment_w2','free_mean_error_norm','free_covariance_error_fro']})
                    record.update(free_mean=json.dumps(metric.get('free_mean')),free_covariance=json.dumps(metric.get('free_covariance')))
                    record.update({'cost_'+k:v for k,v in method['cost_total'].items()})
                    record.update({'terminal_cost_'+k:v for k,v in method['terminal_diagnostic_cost'].items()})
                    records.append(record)
    with (output/'metrics.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(output/'oracle-population.json',exact)
    write_json(output/'confirmation-summary.json',{k:runs[k] for k in ['oracle','learned']})
    shutil.copy2(oracle/'paired-free.png',output/'oracle-paired.png')
    shutil.copy2(learned/'paired-free.png',output/'learned-paired.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    train_summary = json.loads((training/'summary.json').read_text())
    generation = np.load(training/'generation-validation.npz')
    fig,axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    history = train_summary['history']
    axes[0].plot([r['update'] for r in history],[r['oracle_excess_mse_diagnostic'] for r in history])
    axes[0].set(xlabel='training updates',ylabel='validation MSE to oracle',yscale='log')
    for ax,key in zip(axes[1:],['exact','learned']):
        x = generation[key]
        ax.scatter(x[:512,0],x[:512,2],s=4,alpha=.4)
        ax.set(title=key+' unconditional',xlabel='x1',ylabel='x3',xlim=(-4,4),ylim=(-4,4),aspect='equal')
    fig.savefig(output/'training.png',dpi=160)
    plt.close(fig)
    for source in ['oracle','learned']:
        row = next(r for r in runs[source] if r['rho']==.9 and r['theta']==5. and r['kind']=='main')
        ref = next(np.load(p)['reference'] for p in paths[source].glob('inputs-rho-*.npz')
                   if array_hash(np.load(p)['reference'])==row['reference_hash'])
        keys = ['M1','M3-base','M5-S1','M5-S8','F0']
        points = {k:np.load(paths[source]/row['case']/f'{k}.npz')['pre'][:512,2:] for k in keys}
        combined = np.vstack([ref[:512,2:],*points.values()])
        lo,hi = float(combined.min())-.3,float(combined.max())+.3
        fig,axes = plt.subplots(1,5,figsize=(15,3.5),constrained_layout=True)
        for ax,key in zip(axes,keys):
            x=points[key]
            ax.scatter(ref[:512,2],ref[:512,3],s=3,c='gray',alpha=.3)
            ax.scatter(x[:,0],x[:,1],s=3,alpha=.35)
            for i in range(8):
                ax.annotate(str(i),(x[i,0],x[i,1]),fontsize=6,color='red')
            ax.set(title=key,xlabel='x3',ylabel='x4',xlim=(lo,hi),ylim=(lo,hi),aspect='equal')
        fig.suptitle(source+': first 512 indices, first eight numbered; all displayed tails included; gray=target')
        fig.savefig(output/(source+'-paired-full.png'),dpi=160)
        plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for axrow,source in zip(axes,['oracle','learned']):
        rows = [r for r in runs[source] if r['kind']=='main' and r['rho']==.9]
        keys = ['M1','M3-base','M5-S1','M5-S2','M5-S4','M5-S8','F0']
        for key in keys:
            a = [r['theta'] for r in rows]
            m = [r['methods'][key]['pre'] for r in rows]
            axrow[0].plot(a,[max(x['canonical_distance_mean'],1e-15) for x in m],'.-',label=key)
            axrow[1].plot(a,[x['free_sliced_w1'] for x in m],'.-',label=key)
            axrow[2].plot([r['methods'][key]['cost_total']['wall_seconds']*1000 for r in rows],[x['free_sliced_w1'] for x in m],'.-',label=key)
        floor = rows[0]['noise_floor']['free_sliced_w1']
        axrow[1].axhline(floor,color='gray',ls=':',label='reference floor')
        axrow[0].set(title=source,xlabel='angle (degrees)',ylabel='mean canonical distance',yscale='log')
        axrow[1].set(title=source,xlabel='angle (degrees)',ylabel='free empirical sliced W1')
        axrow[2].set(title=source,xlabel='wall time (ms; single sequential run)',ylabel='free empirical sliced W1')
        axrow[1].legend(fontsize=7)
    fig.savefig(output/'angle-comparison.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for source in ['oracle','learned']:
        rows = sorted([r for r in runs[source] if r['rho']==.9 and r['theta']==5.],key=lambda r:r['steps'])
        for key in ['M3-base','M5-S1','M5-S8','F0']:
            label=source+' '+key
            style='-' if source=='oracle' else '--'
            axes[0].plot([r['steps'] for r in rows],[r['methods'][key]['pre']['free_sliced_w1'] for r in rows],style,marker='.',label=label)
            axes[1].plot([r['steps'] for r in rows],[r['methods'][key]['pre']['free_moment_w2'] for r in rows],style,marker='.',label=label)
        axes[2].plot([r['steps'] for r in rows],[r['M0_exact_map_error_mean'] for r in rows],'.-',label=source)
    axes[0].set(xlabel='steps at 5 degrees',ylabel='free empirical sliced W1')
    axes[1].set(xlabel='steps at 5 degrees',ylabel='free Gaussian moment W2 (learned: approximation)')
    axes[2].set(xlabel='steps at 5 degrees',ylabel='M0 paired exact endpoint error')
    axes[0].legend(fontsize=6)
    axes[2].legend(fontsize=7)
    fig.savefig(output/'refinement.png',dpi=160)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['oracle','learned','training','screen','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    curate(args.oracle,args.learned,args.training,args.screen,args.output)


if __name__=='__main__':
    main()
