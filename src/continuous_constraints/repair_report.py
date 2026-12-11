"""Curate completed split-repair runs and generate quantitative mechanism figures."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .artifacts import write_json,array_hash


def curate(validation: Path, confirmation: Path, output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    runs={}
    records=[]
    for label,path in [('validation',validation),('confirmation',confirmation)]:
        assert json.loads((path/'status.json').read_text())['state']=='complete'
        runs[label]=json.loads((path/'summary.json').read_text())
        for row in runs[label]:
            for key,method in row['methods'].items():
                for phase in ['pre','post']:
                    m=method[phase]
                    record={'run':label,'velocity_source':row['velocity_source'],'rho':row['rho'],'angle':row['theta'],
                            'steps':row['steps'],'method':key,'phase':phase}
                    record.update({k:m.get(k) for k in ['attempts','finite','nonfinite','canonical_feasible_fraction','supplied_feasible_fraction',
                        'canonical_distance_mean','canonical_distance_max','supplied_residual_mean','free_sliced_w1','free_sliced_energy',
                        'ambient_sliced_w1','free_moment_w2','free_mean_error_norm','free_covariance_error_fro']})
                    record.update(free_mean=json.dumps(m['free_mean']),free_covariance=json.dumps(m['free_covariance']))
                    record.update({'cost_'+k:v for k,v in method['cost_total'].items()})
                    record.update({'terminal_cost_'+k:v for k,v in method['terminal_diagnostic_cost'].items()})
                    records.append(record)
    for row in runs['confirmation']:
        if row['velocity_source']=='learned':
            other=next(r for r in runs['confirmation'] if r['velocity_source']=='oracle' and r['rho']==row['rho'] and r['theta']==row['theta'])
            assert row['source_hash']==other['source_hash'] and row['reference_hash']==other['reference_hash']
    with (output/'metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[-1]));writer.writeheader();writer.writerows(records)
    write_json(output/'run-index.json',{'validation':str(validation),'confirmation':str(confirmation)})
    write_json(output/'summary.json',runs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=['M3-base','M5-S8','M5-adaptive','M5-accelerated','F0','F0-split8','F0-accelerated']
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for axrow,kind in zip(axes,['oracle','learned']):
        rows=sorted([r for r in runs['confirmation'] if r['velocity_source']==kind and r['rho']==.9],key=lambda r:r['theta'])
        for key in keys:
            ms=[r['methods'][key]['pre'] for r in rows]
            a=[r['theta'] for r in rows]
            axrow[0].plot(a,[max(m['canonical_distance_mean'],1e-15) for m in ms],'.-',label=key)
            axrow[1].plot(a,[m['free_sliced_w1'] for m in ms],'.-',label=key)
            axrow[2].plot([r['methods'][key]['cost_total']['wall_seconds']*1000 for r in rows],[m['free_sliced_w1'] for m in ms],'.-',label=key)
        axrow[0].set(title=kind,xlabel='angle (degrees)',ylabel='mean canonical distance',yscale='log')
        axrow[1].set(title=kind,xlabel='angle (degrees)',ylabel='free sliced W1')
        axrow[2].set(title=kind,xlabel='sampler time (ms; single sequential run)',ylabel='free sliced W1',xscale='log')
        axrow[1].legend(fontsize=7)
    fig.savefig(output/'repair-comparison.png',dpi=160);plt.close(fig)
    for kind in ['oracle','learned']:
        row=next(r for r in runs['confirmation'] if r['velocity_source']==kind and r['rho']==.9 and r['theta']==5.)
        reference=np.load(confirmation/'inputs-0.9.npz')['reference']
        assert array_hash(reference)==row['reference_hash']
        selected=['M5-S8','M5-accelerated','F0-split8','F0-accelerated','F0']
        points={k:np.load(confirmation/row['case']/f'{k}.npz')['pre'][:512,2:] for k in selected}
        all_points=np.vstack([reference[:512,2:],*points.values()]);lo=float(all_points.min())-.3;hi=float(all_points.max())+.3
        fig,axes=plt.subplots(1,5,figsize=(15,3.5),constrained_layout=True)
        for ax,key in zip(axes,selected):
            x=points[key];ax.scatter(reference[:512,2],reference[:512,3],s=3,c='gray',alpha=.3)
            ax.scatter(x[:,0],x[:,1],s=3,alpha=.35)
            for i in range(8):ax.annotate(str(i),x[i],fontsize=6,color='red')
            ax.set(title=key,xlabel='x3',ylabel='x4',xlim=(lo,hi),ylim=(lo,hi),aspect='equal')
        fig.suptitle(kind+': 5 degrees; first 512 paired indices, first eight numbered; gray=true conditional')
        fig.savefig(output/(kind+'-paired.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for angle in [90.,45.,15.,5.]:
        q=np.cos(np.deg2rad(angle))**2
        j=np.arange(1,257)
        axes[0].plot(j,q**(j-1),label=str(int(angle))+'°')
    axes[0].set(xlabel='fixed-input sweep count',ylabel='normal error / error after first sweep',yscale='log',ylim=(1e-12,1.2));axes[0].legend()
    t=np.linspace(.0001,.9999,500)
    for rho in [0.,.5,.9]:
        a=(1-t)**2;k=t*rho*a/((a+t*t)**2-t**4*rho*rho)
        axes[1].plot(t,k,label='rho='+str(rho))
    axes[1].set(xlabel='query time',ylabel='oracle normal-to-tangent coefficient');axes[1].legend()
    rows=[r for r in runs['confirmation'] if r['velocity_source']=='learned' and r['theta']==5.]
    row=rows[0]
    keys=['M5-S8','M5-accelerated','F0-split8','F0-accelerated']
    axes[2].bar(np.arange(4),[row['methods'][k]['pre']['free_covariance'][1][1] for k in keys])
    axes[2].axhline(.19,color='red',ls='--',label='target variance')
    axes[2].set_xticks(np.arange(4),keys,rotation=30,ha='right');axes[2].set(ylabel='learned variance of x4 at 5 degrees');axes[2].legend()
    fig.savefig(output/'mechanism.png',dpi=160);plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['validation','confirmation','output']:parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args();curate(a.validation,a.confirmation,a.output)


if __name__=='__main__':main()
