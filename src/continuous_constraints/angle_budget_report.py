"""Verify angle study outputs and export tidy tables and figures."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .angle_budget_check import read, boundaries
from .artifacts import write_json
from .angle_metrics import directions


def csvfile(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def info(row):
    pre,post,cost=row['pre'],row['post'],row['cost']
    out={k:row[k] for k in ('mode','angle','seed','sweeps')}
    out['implementation']=row.get('implementation','centered_check')
    for key in ('sw1','direct','feasible','supplied','max_distance','mean_distance','max_residual',
                'finite','nonfinite'):
        out[key]=pre[key]
    for key in ('sw1','feasible','supplied','max_distance','mean_distance','max_residual'):
        out['post_'+key]=post[key]
    for key in ('steps','model_calls','model_examples','projection_calls','projection_linear_solves',
                'sweeps','family_projection_calls','failed_solves','normal_draws','wall_seconds'):
        out['cost_'+key]=cost[key]
    out['terminal_solves']=row['terminal']['projection_linear_solves']
    out['terminal_seconds']=row['terminal']['wall_seconds']
    return out


def ambient(prefix,k):
    with np.load(prefix/f'{k}.npz') as f:
        return np.sort(f['pre'] @ directions(4).T,axis=0)


def summarize(path,check,output):
    cfg=read(path/'config.json')
    status=read(check/'status.json')
    assert status['state']==read(path/'status.json')['state']=='complete'
    assert Path(read(check/'config.json')['parent']).name==path.name
    output.mkdir(parents=True,exist_ok=True)
    controls=[read(path/f'inputs-{seed}.json') for seed in cfg['seeds']]
    base,grid,summary=[],[],[]
    checkrows=[info(r) for r in read(check/'checks.json')]
    for mode in ('both','fixed'):
        for a in cfg['angles']:
            limits=boundaries(path,mode,a,cfg)
            j,s,curves=[],[],[]
            for seed in cfg['seeds']:
                prefix=path/f'{mode}-{a:02d}-{seed}'
                rows=read(prefix/'base.json')
                for row in rows:
                    assert abs(row['pre']['sw1']-row['before']['free_sliced_w1'])<1e-12
                one,two=map(info,rows)
                joint4=ambient(prefix,0)
                one['ambient_direct']=0.
                two['ambient_direct']=float(np.abs(joint4-ambient(prefix,cfg['baseline'])).mean())
                base.extend((one,two))
                j.append(one)
                s.append(two)
                curves.append({r['sweeps']:info(r) for r in read(prefix/'grid.json')})
                for k,record in curves[-1].items():
                    record['ambient_direct']=float(np.abs(joint4-ambient(prefix,k)).mean())
                grid.extend(curves[-1].values())
            mean=lambda rows,key: float(np.mean([r[key] for r in rows]))
            out=dict(mode=mode,angle=a,joint_sw1=mean(j,'sw1'),alt8_sw1=mean(s,'sw1'),
                     alt8_minus_joint=mean(s,'sw1')-mean(j,'sw1'),
                     direct_mean=mean(s,'direct'),direct_max=max(r['direct'] for r in s),
                     joint_mcv=mean(j,'mean_distance'),alt8_mcv=mean(s,'mean_distance'),
                     alt8_feasible=mean(s,'feasible'),alt8_supplied=mean(s,'supplied'),
                     alt8_worst_distance=max(r['max_distance'] for r in s),
                     joint_feasible=mean(j,'feasible'),joint_seconds=mean(j,'cost_wall_seconds'),
                     alt8_seconds=mean(s,'cost_wall_seconds'))
            for key,k in limits.items():
                out['first_'+key]=k
            k=limits[str(cfg['close'])]
            out['alt8_ambient_direct_max']=max(r['ambient_direct'] for r in s)
            out['first_ambient_0.01']=next(n for n in sorted(set.intersection(*(set(c) for c in curves)))
                                           if max(c[n]['ambient_direct'] for c in curves)<=.01)
            out['direct_at_first_close']=max(c[k]['direct'] for c in curves)
            out['direct_at_prev']=max(c[k-cfg['increment']]['direct'] for c in curves) if k>cfg['increment'] else None
            out['first_close_worst_distance']=max(c[k]['max_distance'] for c in curves)
            strict=limits['strict']
            reruns=[r for r in checkrows if r['mode']==mode and r['angle']==a]
            # A seed can stop before the common strict budget. The boundary
            # checks cover every pool at both common budgets with the same map.
            for label, budget in [('first_close',k),('first_strict',strict)]:
                group=[r for r in reruns if r['sweeps']==budget]
                assert sorted(r['seed'] for r in group)==sorted(cfg['seeds'])
                out[label+'_mcv']=mean(group,'mean_distance')
            for label,n in [('first_strict',strict),('prev_strict',strict-cfg['increment'])]:
                out[label+'_worst_distance']=max((r['max_distance'] for r in reruns if r['sweeps']==n),default=None)
            summary.append(out)
    allrows=base+grid+checkrows
    assert all(r['cost_model_examples']==cfg['steps']*cfg['samples'] and
               r['cost_failed_solves']==r['nonfinite']==0 and r['post_feasible']==r['post_supplied']==1
               and r['post_sw1']==r['sw1'] for r in allrows)
    csvfile(output/'summary.csv',summary)
    csvfile(output/'metrics.csv',base+grid)
    csvfile(output/'boundaries.csv',checkrows)
    timings={}
    for m in ('both','fixed'):
        for impl in ('joint','literal'):
            timings[m+'_'+impl]=float(np.median([r['cost_wall_seconds'] for r in base
                                                  if r['mode']==m and r['implementation']==impl]))
    write_json(output/'run-index.json',dict(path=str(path),check=str(check),config=cfg,
             controls=controls,baseline_count=len(base),grid_count=len(grid),rechecks=status,
             median_sampler_seconds=timings))
    print(len(base),len(grid),status,timings)
    return summary,grid


def plot(rows,grid,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    blue,orange,ink,gray='#155B99','#C45022','#172d45','#475F74'
    fig,(left,right)=plt.subplots(1,2,figsize=(13.6,5.9))
    fig.subplots_adjust(left=.071,right=.977,bottom=.205,top=.735,wspace=.23)
    fig.text(.038,.92,'How close are eight sweeps to joint projection?',fontsize=21,color=ink,weight='bold')
    fig.text(.04,.853,'4D Gaussian   /   Both noise sources enabled   /   64 steps   /   3 paired pools of 2,000 samples each',
             fontsize=12,color=gray)
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#b3c1ce')
        ax.tick_params(colors=gray,length=3,labelsize=10)
        ax.grid(axis='y',color='#dae3eb',lw=.85)
        ax.set_axisbelow(True)
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(NullLocator())
    main=[r for r in rows if r['mode']=='both']
    angles=[r['angle'] for r in main]
    left.set_title('A    Error to the true conditional distribution',loc='left',weight='bold',color=ink,pad=12)
    left.plot(angles,[r['alt8_sw1'] for r in main],'-o',ms=5,lw=2.3,color=orange,label='Alternating, 8 sweeps')
    left.plot(angles,[r['joint_sw1'] for r in main],ls='--',lw=2,color=blue,label='Joint')
    left.set_xticks([5,15,25,35,45,55,65,75,85,90])
    left.set_xlim(3,92)
    left.set_ylim(.06,1.02)
    left.set_yticks([.08,.1,.2,.4,.8],['0.08','0.10','0.20','0.40','0.80'])
    left.set_xlabel('Constraint angle (degrees)',color=ink,labelpad=8)
    left.set_ylabel('Mean free-coordinate SW₁',color=ink,labelpad=8)
    left.legend(frameon=False,loc='upper right',labelcolor=ink)
    left.text(48,.093,'Joint average  0.0772',fontsize=11,color=blue)
    right.set_title('B    Distance from alternating to joint projection',loc='left',weight='bold',color=ink,pad=12)
    right.set_xscale('log')
    right.set_ylim(.0015,1.05)
    right.set_xlim(8.7,510)
    right.set_xticks([10,20,40,80,150,300,500],['10','20','40','80','150','300','500'])
    right.xaxis.set_minor_locator(NullLocator())
    right.set_yticks([.002,.005,.01,.03,.1,.3,1],['0.002','0.005','0.01','0.03','0.10','0.30','1'])
    right.axhspan(.0015,.01,color='#e8f5ef')
    right.axhline(.01,ls='--',color='#158063',lw=1.4)
    right.set_xlabel('Sweeps per sampling step',color=ink,labelpad=8)
    right.set_ylabel('Largest direct SW₁ across pools',color=ink,labelpad=8)
    for a,color in zip(range(5,31,5),[orange,'#8346A5',blue,'#008983','#947033','#697b91']):
        series={}
        for r in grid:
            if r['angle']==a and r['mode']=='both' and r['sweeps']<=500:
                series.setdefault(r['sweeps'],[]).append(r['direct'])
        xx=[k for k in sorted(series) if len(series[k])==3]
        yy=[max(series[k]) for k in xx]
        right.plot(xx,yy,color=color,label=f'{a}°',lw=1.9)
        ix=next(i for i,d in enumerate(yy) if d<=.01)
        right.scatter(xx[ix],yy[ix],s=47,color=color,edgecolor='white',lw=1,zorder=4)
    right.legend(ncol=2,loc='upper right',labelcolor=ink,frameon=False,handlelength=1.6,columnspacing=.85)
    fig.text(.04,.035,'Lower is better. Dots in B mark the first 10-sweep grid point at or below 0.01. Both panels measure free coordinates before terminal repair.',
             fontsize=10.5,color=gray)
    fig.savefig(output/'comparison.png',dpi=155)
    plt.close(fig)



def update_readme(output, rows):
    """Refresh only the two marked tables in an existing study README."""
    path = output / 'README.md'
    text = path.read_text()
    fixed = {r['angle']: r for r in rows if r['mode'] == 'fixed'}
    baseline = [
        '| Angle | Both SW₁ | Fixed SW₁ | Direct, both | Feasible, both | MCV, both | MCV, fixed |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    budgets = [
        '| Angle | Close, both | MCV at close, both | Close, fixed | MCV at close, fixed | Strict | MCV at strict, both | MCV at strict, fixed |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for b in rows:
        if b['mode'] != 'both':
            continue
        a = b['angle']
        f = fixed[a]
        if b['first_strict'] != f['first_strict']:
            raise ValueError('Use separate strict sweep columns for unequal thresholds')
        baseline.append(
            f"| {a}° | {b['alt8_sw1']:.6f} | {f['alt8_sw1']:.6f} | {b['direct_max']:.4g} "
            f"| {b['alt8_feasible']:.2%} | {b['alt8_mcv']:.3e} | {f['alt8_mcv']:.3e} |")
        budgets.append(
            f"| {a}° | {b['first_0.01']} | {b['first_close_mcv']:.3e} "
            f"| {f['first_0.01']} | {f['first_close_mcv']:.3e} | {b['first_strict']} "
            f"| {b['first_strict_mcv']:.3e} | {f['first_strict_mcv']:.3e} |")
    for label, table in [('baseline',baseline), ('budgets',budgets)]:
        start, end = f'<!-- {label}:start -->', f'<!-- {label}:end -->'
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f'Missing or duplicated {label} markers in {path}')
        before, rest = text.split(start)
        _, after = rest.split(end)
        text = before + start + '\n\n' + '\n'.join(table) + '\n\n' + end + after
    path.write_text(text)


def plot_mcv(rows, output):
    """Show the scale of the distances even when thresholding gives 0%."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    ink, muted = '#172d45', '#475F74'
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    fig.subplots_adjust(left=.105, right=.97, bottom=.205, top=.76)
    fig.text(.045,.9,'Mean constraint violation after eight sweeps',fontsize=19,weight='bold',color=ink)
    fig.text(.046,.83,'Both noise sources enabled    /    6,000 samples per angle    /    Before terminal correction',
             fontsize=11,color=muted)
    both = [r for r in rows if r['mode']=='both']
    x = [r['angle'] for r in both]
    y = [r['alt8_mcv'] for r in both]
    ax.set_yscale('symlog', linthresh=1e-16, linscale=.8)
    ticks = [0] + [10.**n for n in range(-16,1,2)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels(['0'] + [f'$10^{{{n}}}$' for n in range(-16,1,2)])
    ax.set_xticks(x)
    ax.set_xlim(3,92)
    ax.set_ylim(-2e-17,10)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b3c1ce')
    ax.tick_params(colors=muted,length=3)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe4ec',lw=.7)
    ax.plot(x,y,color='#145e92',marker='o',lw=2,ms=5)
    ax.axhline(1e-10,color='#b44b23',ls='--',lw=1.6)
    ax.text(6,2.5e-10,'Per-sample tolerance',fontsize=10,color='#a14018')
    ax.set_xlabel('Constraint angle (degrees)',color=ink,labelpad=7)
    ax.set_ylabel('Mean distance to the intersection',color=ink,labelpad=8)
    fig.text(.046,.036,'The tolerance applies to each sample. The mean can fall below it while some samples still fail. Scale is linear below 10⁻¹⁶.',
             fontsize=10,color=muted)
    fig.savefig(output/'mcv.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('path','check','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--update-readme',action='store_true',help='refresh marked study tables')
    args=p.parse_args()
    rows,grid=summarize(args.path,args.check,args.output)
    plot(rows,grid,args.output)
    plot_mcv(rows,args.output)
    if args.update_readme:
        update_readme(args.output,rows)
