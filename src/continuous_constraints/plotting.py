"""Static evidence plots. Failures and index selection are labeled explicitly."""
from pathlib import Path
import numpy as np
from .constraints import Array
from .sampling import SampleResult


def plot_case(path: Path, summary: dict, outputs: dict[str,Array], reference: Array,
              results: dict[str,SampleResult]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rho, b = summary['rho'], summary['b']
    mean, variance = rho*b, 1-rho*rho
    # Domain/bins fixed by the target law, not tuned to favorable method outputs.
    grid = np.linspace(mean-5*np.sqrt(variance),mean+5*np.sqrt(variance),250)
    density = np.exp(-.5*(grid-mean)**2/variance)/np.sqrt(2*np.pi*variance)
    fig, axes = plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for axis, method in zip(axes.flat,['M0','M1','M3-base','F0']):
        x = outputs[method]
        finite = np.isfinite(x).all(axis=1)
        values = x[finite,1]
        if len(values):
            # Histogram weights retain mass outside the displayed target window.
            axis.hist(values,bins=np.linspace(grid[0],grid[-1],35),
                      weights=np.ones(len(values))/(len(values)*(grid[-1]-grid[0])/34),alpha=.5,label=method)
        axis.plot(grid,density,'k-',label='analytic conditional')
        outside = int(((values<grid[0])|(values>grid[-1])).sum())
        axis.set(title=f'{method}: {finite.sum()}/{len(x)} finite; {outside} outside window',xlabel='V',ylabel='density')
        axis.legend(fontsize=8)
    fig.suptitle(f'rho={rho}, U={b}, steps={summary["steps"]} ({summary["kind"]})')
    fig.savefig(path/'density.png',dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    keys = ['M0','M1','M3-base','F0']
    positions = np.arange(len(keys))
    for stage,offset in [('pre',-.15),('post',.15)]:
        vals = [summary['methods'][k][stage] for k in keys]
        axes[0].bar(positions+offset,[v['free_mean_error'] if v['free_mean_error'] is not None else np.nan for v in vals],.3,label=stage)
        axes[1].bar(positions+offset,[v['free_variance_error'] if v['free_variance_error'] is not None else np.nan for v in vals],.3,label=stage)
        axes[2].bar(positions+offset,[v['residual_mean'] if v['residual_mean'] is not None else np.nan for v in vals],.3,label=stage)
    for ax,title in zip(axes,['free mean error','free variance error','mean supplied residual']):
        ax.set(title=title,xticks=positions,xticklabels=keys)
        ax.tick_params(axis='x',rotation=20)
        ax.legend()
    fig.savefig(path/'metrics.png',dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for key in keys:
        x = outputs[key][:8]  # same original indices across methods
        good = np.isfinite(x).all(axis=1)
        axes[0].scatter(x[good,0],x[good,1],label=key,s=20)
        trace = results[key].trace
        if trace and 'state_residual_mean' in trace:
            axes[1].plot(trace['time'],trace['state_residual_mean'],label=key)
    axes[0].axvline(b,color='black',linestyle=':')
    axes[0].set(title='first 8 paired indices; finite shown',xlabel='U',ylabel='V')
    axes[1].set(title='noisy query/state residual (not endpoint feasibility)',xlabel='time',ylabel='mean residual on finite attempts')
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(path/'paired.png',dpi=140)
    plt.close(fig)


def plot_overview(path: Path, summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    main = [s for s in summaries if s['kind']=='main']
    keys = ['M0','M1','M3-base','F0']
    fig,axes = plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for method in keys:
        for ax,metric in zip(axes,['free_mean_error','free_variance_error','free_w1']):
            ax.plot(range(len(main)),[s['methods'][method]['pre'][metric] for s in main],marker='o',label=method)
            ax.set(title=metric,xticks=range(len(main)),xticklabels=[f'r={s["rho"]}, b={s["b"]}' for s in main])
            ax.tick_params(axis='x',rotation=25)
    axes[-1].legend(fontsize=8)
    fig.savefig(path/'overview.png',dpi=140)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(6,4),constrained_layout=True)
    for method in keys:
        ax.scatter([s['methods'][method]['cost_total_wall_seconds'] for s in main],
                   [s['methods'][method]['pre']['free_w1'] for s in main],label=method)
    ax.set(xlabel='sampler wall seconds (includes M0 for M1)',ylabel='empirical free-coordinate W1',
           title='Different settings; common NFE does not imply equal cost')
    ax.legend()
    fig.savefig(path/'cost-fidelity.png',dpi=140)
    plt.close(fig)
    refine = [s for s in summaries if s['rho']==.9 and s['b']==2.]
    if len(refine)>1:
        refine.sort(key=lambda s:s['steps'])
        fig,axes = plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
        axes[0].plot([s['steps'] for s in refine],[s['M0_exact_map_error']['mean'] for s in refine],marker='o')
        axes[0].set(xlabel='Euler steps',ylabel='paired exact flow-map error',title='M0 integration check')
        for method in keys:
            axes[1].plot([s['steps'] for s in refine],[s['methods'][method]['pre']['free_w1'] for s in refine],marker='o',label=method)
        axes[1].set(xlabel='steps',ylabel='empirical free W1',title='Refinement spot check')
        axes[1].legend(fontsize=8)
        fig.savefig(path/'refinement.png',dpi=140)
        plt.close(fig)
