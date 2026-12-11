"""Curate matched oracle/learned runs into a compact quantitative/visual report."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from .artifacts import write_json
from .constraints import Affine
from .diagnostics import oracle_moments
from .metrics import wasserstein1

METHODS = ['M0','M1','M3-base','F0']


def curate(oracle_path: Path, learned_path: Path, training_path: Path, output: Path) -> None:
    output.mkdir(parents=True,exist_ok=False)
    oracle = json.loads((oracle_path/'summary.json').read_text())
    learned = json.loads((learned_path/'summary.json').read_text())
    training = json.loads((training_path/'summary.json').read_text())
    rows=[]
    populations=[]
    pairs=[]
    for old,new in zip(oracle,learned,strict=True):
        for key in ['rho','b','steps','kind']:
            if old[key]!=new[key]:
                raise ValueError('unmatched case '+key)
        for key in ['source','reference']:
            if old['hashes'][key]!=new['hashes'][key]:
                raise ValueError('unpaired input '+key)
        if new['checkpoint_sha256']!=training['checkpoint']['sha256']:
            raise ValueError('checkpoint mismatch')
        populations.append({'rho':old['rho'],'b':old['b'],'steps':old['steps'],
                            'moments':oracle_moments(old['rho'],old['b'],old['steps'])})
        for family,s in [('oracle',old),('learned',new)]:
            for method,m in s['methods'].items():
                for stage in ['pre','post']:
                    p=m[stage]
                    rows.append({'family':family,'case':s['case'],'kind':s['kind'],'rho':s['rho'],'b':s['b'],
                                 'steps':s['steps'],'method':method,'stage':stage,
                                 'mean':p['free_mean'],'variance':p['free_variance'],'W1':p['free_w1'],
                                 'energy':p['free_energy'],'ambient_sliced_W1':p['ambient_sliced_w1'],
                                 'residual_mean':p['residual_mean'],'residual_max':p['residual_max'],
                                 'feasible_fraction':p['feasible_fraction_all_attempts'],'nonfinite':p['nonfinite'],
                                 'sampler_seconds':m['cost_total_wall_seconds'],
                                 'model_calls':m['cost_total'].get('model_calls',0),
                                 'oracle_calls':m['cost_total'].get('oracle_calls',0),
                                 'projection_solves':m['cost_total']['projection_linear_solves']})
        if old['kind']=='main':
            pairs.append((old,new))
    with (output/'metrics.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/'oracle-population.json',{'role':'privileged exact moments of implemented discrete oracle updates',
        'reference_algebra':'2 small linear solves per time step; outside sampler costs',
        'cases':populations})
    write_json(output/'run-index.json',{'oracle':str(oracle_path),'learned':str(learned_path),'training':str(training_path),
                                      'checkpoint_sha256':training['checkpoint']['sha256']})
    shutil.copyfile(training_path/'training.png',output/'training.png')
    plots(oracle_path,learned_path,pairs,output)
    def fmt(x):
        return f'{x:.4f}' if x is not None else 'undefined'
    lines=['# First Gaussian oracle-versus-learned study','',
           'Exploratory CPU study, one training seed. All samples are synthetic; the target is the true Gaussian conditional.',
           'No mixture, 4D angle study, M5, or new algorithm is included.','',
           '## Frozen model and independent evaluation','',
           f"The network has {training['parameter_count']:,} parameters: input (U,V,t), two width-64 SiLU hidden layers, output two velocities. "
           'It is trained unconditionally with independent-path velocity regression; no target b is supplied.',
           f"A 2,000-update training pilot was extended to 10,000 updates based only on validation. Update {training['checkpoint']['selected_update']} "
           'was selected by minimum independent validation regression loss and frozen before learned steering/held-out results.',
           f"Selected validation MSE to the analytic oracle velocity: {training['selected_validation']['oracle_excess_mse_diagnostic']:.5f}. "
           f"Generation-validation coordinate W1: {training['generation_validation']['coordinate_w1']}. These diagnostics use privileged analytic references.",
           f"Optimization loop: {training['training_cost']['loop_wall_seconds']:.3f} s, "
           f"{training['training_cost']['examples']:,} training examples. This excludes process/import/optimizer startup, data/reference preparation, checkpoint I/O and plotting.",
           '', '![Training and unconditional generation](training.png)','',
           'The held-out configuration was fixed before learned evaluation: rho=0.9, b in {0,2}, '
           '2,000 common initial sources, 10,000 independent references, 64 steps, 128-step refinement at b=2. '
           'Master seed 20261311 differs from training and the 512-source pilot. Oracle/learned source, reference, and F0 noise streams match. '
           'Sampler states/projection use float64; network inference uses float32. CPU, one numerical-library thread.','',
           '## Main held-out results','',
           'All rows below are before the optional common terminal diagnostic. M1 already includes its defining terminal projection. '
           'Mean/variance refer to free coordinate V; W1 is empirical against the true conditional reference. '
           'Fidelity uses all finite attempts without filtering for feasibility. Feasibility denominator includes every attempt; tolerance 1e-10.']
    for old,new in pairs:
        lines += ['',f"### U={old['b']:g}: target V ~ N({.9*old['b']:.2f}, 0.19)",'',
                  '| Model | Method | Feasible | Mean V | Var V | W1 ↓ | Residual mean | Sampler ms |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for family,s in [('Oracle',old),('Learned',new)]:
            for method in METHODS:
                m=s['methods'][method];p=m['pre']
                lines.append(f"| {family} | {method} | {100*p['feasible_fraction_all_attempts']:.1f}% | {fmt(p['free_mean'])} | {fmt(p['free_variance'])} | {fmt(p['free_w1'])} | {p['residual_mean']:.2e} | {1000*m['cost_total_wall_seconds']:.1f} |")
        lines += ['', 'Analytic controls, independent draws (privileged):']
        for key,p in old['controls'].items():
            lines.append(f"- {key}: mean {fmt(p['free_mean'])}, variance {fmt(p['free_variance'])}, W1 {fmt(p['free_w1'])}.")
        floor=old['noise_floors']
        lines += [f"- Reference floor, matched samples versus full reference: W1 {fmt(floor['matched_reference_vs_full_reference']['free_w1'])}; "
                  f"matched reference-versus-reference W1 {fmt(floor['matched_reference_vs_reference']['free_w1'])}."]
        for family,s in [('Oracle',old),('Learned',new)]:
            intervals=s['paired_intervals'].get('intervals_95_percent',{})
            for method in ['M3-base','F0']:
                interval=intervals.get(method+'_minus_M1_free_W1')
                if interval:
                    lines.append(f"- {family} {method} minus M1 W1, paired 95% interval: [{interval[0]:.4f}, {interval[1]:.4f}].")
    lines += ['', '![Conditional distributions](conditional.png)','',
              'Each panel shows empirical densities using the same fixed bins [-5,7] (mass outside the window is not renormalized). '
              'The black curve is the analytic conditional. See figures for plotted/outside counts.','',
              '![Paired sample locations at U=2](paired-samples.png)','',
              'The scatter uses the first 128 original indices for every method, never selected by success. '
              'Gray reference points lie on U=2; dashed lines delimit the target central 95% interval for V. '
              'M0 remains a cloud; feasible rows lie on the equality line, but their spread/center can differ.','',
              '## Refinement and oracle population diagnostics','',
              'The following exact population calculations apply only to the affine analytic-oracle algorithms. '
              'Their Gaussian laws follow by propagating means/covariances through the implemented discrete updates, including F0 fresh noise. '
              'They separate finite-source noise from algorithm bias and do not replace numerical integration or sampler costs.','',
              '| Steps (U=2) | M0 exact-map mean error (sample) | Method | Population mean V | Population var V | Population W1 |',
              '|---:|---:|---|---:|---:|---:|']
    for s in oracle:
        if s['b']!=2:
            continue
        pred=oracle_moments(s['rho'],s['b'],s['steps'])
        for method in ['M1','M3-base','F0']:
            pop=pred[method]
            lines.append(f"| {s['steps']} | {s['M0_exact_map_error']['mean']:.5f} | {method} | {pop['mean'][1]:.4f} | {pop['covariance'][1][1]:.4f} | {pop['free_W1_population']:.4f} |")
    lines += ['', '### Learned refinement at U=2','',
              '| Steps | Method | Mean V | Var V | Empirical W1 |',
              '|---:|---|---:|---:|---:|']
    for case in learned:
        if case['b']==2:
            for method in ['M1','M3-base','F0']:
                item=case['methods'][method]['pre']
                lines.append(f"| {case['steps']} | {method} | {item['free_mean']:.4f} | {item['free_variance']:.4f} | {item['free_w1']:.4f} |")
    total_nonfinite=sum(s['methods'][method]['pre']['nonfinite'] for s in oracle+learned for method in METHODS)
    lines += ['', '![Oracle and learned refinement](refinement-comparison.png)','',
              'The checkpoint is identical across step counts. More steps improve oracle F0 here but worsen learned F0. '
              'A better learned score than the oracle at one step count does not imply a more accurate velocity model: '
              'learning and sampler errors can compensate. The experiment does not establish a general error-cancellation theorem.',
              '', '## Costs, failures, and interpretation','',
              f'Total nonfinite outputs in the four main rows across these recorded cases: {total_nonfinite}. '
              'All 2,000 attempts per row remain in the metrics and arrays.',

              'Full pre/post metrics, empirical energy/ambient distances, counts, failures, and timing are in metrics.csv and raw run summaries. '
              'All four main methods use the same per-example NFE at a selected step count; M1 reuses M0. '
              'M1 total cost includes M0; projection-only cost is recorded separately. '
              'F0 additionally generates two fresh 2D normal arrays per step. Oracle solves and learned network calls are separately counted. '
              'No competing experiment job ran during inference timing; single-run timings include tracing/Python overhead and are descriptive, not stable speed rankings.',
              '', 'The exact Gaussian/Matheron control solves this synthetic problem without FM. '
              'The study diagnoses steering; it does not demonstrate that neural sampling is necessary. '
              'M3 is the specified simplified fixed-source variant, not a faithful PCFM/ECI reproduction. '
              'F0 is FLOWER-noiseless-affine with gamma=1 and local isotropic uncertainty, not the full published noisy imaging method.',
              '', 'Paired intervals condition on this saved reference and F0 noise realization. They exclude fresh reference/noise streams and training-seed variation. '
              'Only one trained seed is used, and training error remains. Do not infer a general method ranking, novelty, or real-data benefit.',
              '', '## Artifacts and reproducibility','',
              f'- Oracle confirmation: `{oracle_path}`',f'- Learned confirmation: `{learned_path}`',
              f'- Selected training run: `{training_path}`',f"- Checkpoint SHA256: `{training['checkpoint']['sha256']}`",
              '- Exact configurations, seeds, source/reference hashes, environment/build/device/dtype/threads, source hashes, and outputs are in those run directories.',
              '- `metrics.csv` retains pre/post rows; `oracle-population.json` retains privileged population diagnostics; `run-index.json` maps raw runs.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')


def plots(oracle_path: Path, learned_path: Path, pairs: list, output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'M0':'#808080','M1':'#d95f02','M3-base':'#7570b3','F0':'#1b9e77'}
    fig,axes=plt.subplots(len(pairs),2,figsize=(12,4*len(pairs)),squeeze=False,constrained_layout=True)
    for row,(old,new) in enumerate(pairs):
        b=old['b'];mean=.9*b;var=.19
        grid=np.linspace(-5,7,500)
        target=np.exp(-.5*(grid-mean)**2/var)/np.sqrt(2*np.pi*var)
        for col,(family,s,base) in enumerate([('Oracle',old,oracle_path),('Learned FM',new,learned_path)]):
            ax=axes[row,col]
            outside=[]
            for method in METHODS:
                with np.load(base/s['case']/(method+'.npz')) as arrays:
                    x=arrays['pre']
                finite=np.isfinite(x).all(axis=1)
                values=x[finite,1]
                ax.hist(values,bins=np.linspace(-5,7,81),weights=np.full(len(values),1/(len(values)*.15)),
                        histtype='step',linewidth=1.6,color=colors[method],label=method)
                outside.append(f'{method}:{int(((values < -5)|(values>7)).sum())}/{len(x)}')
            ax.plot(grid,target,'k-',linewidth=2,label='true conditional')
            ax.set(title=f'{family}, U={b:g}; target mean={mean:.1f}, var=0.19',xlabel='V',ylabel='density',xlim=(-5,7))
            ax.text(.01,.97,'outside window: '+', '.join(outside),transform=ax.transAxes,va='top',fontsize=7)
            ax.legend(fontsize=8)
    fig.savefig(output/'conditional.png',dpi=160)
    plt.close(fig)
    old,new=next((a,b) for a,b in pairs if a['b']==2.)
    fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    for row,(family,s,base) in enumerate([('Oracle',old,oracle_path),('Learned FM',new,learned_path)]):
        with np.load(base/s['case']/'inputs.npz') as arrays:
            ref=arrays['reference'][:128]
        for col,method in enumerate(METHODS):
            with np.load(base/s['case']/(method+'.npz')) as arrays:
                x=arrays['pre'][:128]
            ax=axes[row,col]
            finite=np.isfinite(x).all(axis=1)
            ax.scatter(ref[:,0],ref[:,1],s=18,c='black',alpha=.25,label='reference')
            ax.scatter(x[finite,0],x[finite,1],s=12,c=colors[method],alpha=.6,label=method)
            for y in [1.8-1.96*np.sqrt(.19),1.8+1.96*np.sqrt(.19)]:
                ax.axhline(y,c='black',ls='--',lw=.7)
            ax.axvline(2,c='black',lw=.5)
            ax.set(title=f'{family}: {method}',xlim=(-4,4),ylim=(-5,6),xlabel='U',ylabel='V')
    fig.savefig(output/'paired-samples.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for family,base in [('oracle',oracle_path),('learned',learned_path)]:
        all_cases=json.loads((base/'summary.json').read_text())
        selected=sorted([s for s in all_cases if s['b']==2],key=lambda s:s['steps'])
        for method in ['M1','M3-base','F0']:
            style='--' if family=='oracle' else '-'
            axes[0].plot([s['steps'] for s in selected],
                         [s['methods'][method]['pre']['free_w1'] for s in selected],
                         style,marker='o',color=colors[method],label=f'{family} {method}')
        axes[1].plot([s['steps'] for s in selected],
                     [s['methods']['F0']['pre']['free_mean'] for s in selected],
                     marker='o',label=family+' F0')
    axes[0].set(xlabel='steps',ylabel='empirical W1',title='Fixed checkpoint, held-out U=2')
    axes[1].axhline(1.8,color='black',linestyle=':',label='target mean')
    axes[1].set(xlabel='steps',ylabel='mean V',title='F0 mean shift')
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(output/'refinement-comparison.png',dpi=150)
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['oracle','learned','training','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    curate(args.oracle,args.learned,args.training,args.output)
    print('Report written:',args.output)


if __name__=='__main__':
    main()
