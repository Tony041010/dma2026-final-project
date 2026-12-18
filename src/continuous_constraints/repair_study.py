"""Run the bounded geometric-repair / uncertainty factorial study on fresh pools."""
from dataclasses import asdict
import argparse
from pathlib import Path
import os
import tomllib
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .angle_study import AngleConfig
from time import perf_counter


def run(config: 'AngleConfig', output: Path, root: Path, checkpoint: Path | None = None,
        *, renoise: bool = False) -> Path:
    import numpy as np
    from .accounting import Cost
    from .artifacts import fresh_directory,provenance,write_json,array_hash
    from .constraints import angle_constraints
    from .angle_study import gaussian4
    from .angle_metrics import summarize_angle,paired_angle_intervals
    from .angle_diagnostics import population
    from .oracle import GaussianOracle
    from .sampling import ode,terminal,reinterpolate,split_project
    from .flower import flower
    from .split_repair import TwoPlaneCorrection
    config.validate()
    learned,metadata=None,None
    if checkpoint:
        import torch
        from .model import load_checkpoint
        torch.set_num_threads(config.threads)
        learned,metadata=load_checkpoint(checkpoint)
        if metadata['architecture']['dimension']!=4 or metadata['training_config']['rho']!=.9:
            raise ValueError('requires frozen rho=.9 4D checkpoint')
        learned.velocity(np.zeros((1,4),dtype=config.dtype),0.)
    if renoise and (config.sweeps != (8,) or config.refinement_steps):
        raise ValueError('renoise study requires sweeps=[8] and no refinement_steps')
    path=fresh_directory(output,'renoise' if renoise else 'split-repair')
    write_json(path/'config.json',{**asdict(config),'checkpoint':metadata,
        **({'study': 'endpoint noise x source refresh x projector',
            'secondary': 'at 64 steps rho=.9 angle=5, also 32x1 and 32x2 for fresh and both',
            'intervals': 'refresh on minus off, 5 degrees, rho=.9, main grid only'}
           if renoise else {'adaptive_cap':256,'adaptive_tolerance':config.tolerance,
            'uncertainty':f'{config.bootstrap} paired repeats against M5-S8 only at rho=.9 and smallest angle'}),
        'candidate':'two sweeps then z1+(z2-z1)/sin^2(theta) for two affine hyperplanes',
        'F0_variants':'project d+nu eta then interpolate with fresh epsilon',
        'conditional_target':'true Gaussian conditional on canonical x1,x2; Euclidean supplied-residual tube -> zero width',
        'streams':'source=seed; ref/R0/floor/eta/epsilon=SeedSequence([seed+1..5,round((rho+1)*1e8)]); bootstrap=seed+6 directly; no old held-out pools',
        'timing':'sequential, traces included, metrics/reference/post/setup excluded; learned adapter warmed once',
        'fidelity':'16-direction tangent sliced W1 and sliced energy; full covariance; all finite attempts, no feasibility filtering'})
    prov=provenance(root);prov.update(learned_model=learned is not None,checkpoint=metadata)
    write_json(path/'provenance.json',prov)
    status={'state':'running','completed_cases':[]};write_json(path/'status.json',status)
    summaries=[]
    try:
        start=perf_counter()
        source=np.random.default_rng(config.seed).standard_normal((config.samples,4)).astype(config.dtype)
        np.save(path/'sources.npy',source)
        write_json(path/'source-cost.json',{'normal_draws':source.size,'wall_seconds':perf_counter()-start,'hash':array_hash(source)})
        inputs={}
        for rho in config.rhos:
            start=perf_counter()
            data=gaussian4(rho,config.dtype)
            canonical,_,_=angle_constraints(90.,np.array(config.target,dtype=config.dtype))
            setup_seconds=perf_counter()-start
            def rng(role):return np.random.default_rng(np.random.SeedSequence([config.seed+role,int(round((rho+1)*1e8))]))
            start=perf_counter()
            tm,tc=data.conditional(canonical)
            ref=data.conditional_draw(canonical,rng(1),config.references)
            r0=data.conditional_draw(canonical,rng(2),config.samples)
            exact=data.from_source(source);r1=data.matheron(exact,canonical)
            floor=data.conditional_draw(canonical,rng(3),config.samples)
            arrays=dict(reference=ref,R0=r0,R1=r1,floor=floor,exact_unconditional=exact)
            reference_seconds=perf_counter()-start
            np.savez_compressed(path/f'inputs-{rho}.npz',**arrays)
            write_json(path/f'reference-{rho}.json',{'data_covariance':data.covariance,'target_mean':tm,'target_covariance':tc,
                'hashes':{k:array_hash(v) for k,v in arrays.items()},'reference_wall_seconds':reference_seconds,
                'conditional_solves':4,'matheron_solves':1,'conditional_root_eigh':3,
                'normal_draws':2*(config.references+2*config.samples),'exact_map_examples':config.samples,
                'setup_wall_seconds':setup_seconds,'gaussian_cholesky':1,'gaussian_eigh':1,'affine_svds':4,'affine_setup_solves':4})
            inputs[rho]=(data,canonical,tm,tc,arrays)
        settings=[('oracle',r,a,config.steps) for r in config.rhos for a in config.angles]
        if learned and .9 in config.rhos:settings += [('learned',.9,a,config.steps) for a in config.angles]
        for kind,rho,angle,steps in settings:
            data,canonical,tm,tc,arrays=inputs[rho];ref=arrays['reference']
            start=perf_counter()
            _,c,families=angle_constraints(angle,np.array(config.target,dtype=config.dtype))
            accelerated=TwoPlaneCorrection(families)
            adaptive=TwoPlaneCorrection(families,mode='adaptive',max_sweeps=256,tolerance=config.tolerance)
            setup_seconds=perf_counter()-start
            def split8(x,batch,cost):return split_project(x,families,8,batch,cost)
            def rng(role):return np.random.default_rng(np.random.SeedSequence([config.seed+role,int(round((rho+1)*1e8))]))
            velocity=learned if kind=='learned' else GaussianOracle(data)
            results={'M0':ode(velocity,source,steps,config.batch,c,config.trace_count)}
            results['M1']=terminal(results['M0'].samples,c,config.batch)
            settings_by_method = {}
            if renoise:
                from .renoise import factorial, refresh_intervals
                secondary = steps == 64 and rho == .9 and angle == 5.
                cells, settings_by_method, pairs = factorial(
                    velocity, source, config, c, split8, accelerated, rng, secondary)
                results.update(cells)
            else:
                pairs = [('M5-accelerated','M3-base'),('F0-accelerated','F0')]
                results['M3-base']=reinterpolate(velocity,source,steps,config.batch,c,config.trace_count)
                for key,correction in [('M5-S8',split8),('M5-adaptive',adaptive),('M5-accelerated',accelerated)]:
                    results[key]=reinterpolate(velocity,source,steps,config.batch,c,config.trace_count,correction=correction)
                for key,correction in [('F0',None),('F0-split8',split8),('F0-accelerated',accelerated)]:
                    results[key]=flower(velocity,source,steps,config.batch,c,rng(4),rng(5),config.trace_count,correction=correction)
            if kind=='oracle' and angle==max(config.angles):
                results['M3-unsteered']=reinterpolate(velocity,source,steps,config.batch,None,config.trace_count)
            case=path/f'case-{len(summaries):02d}-{kind}';case.mkdir()
            methods={};outputs={}
            for key,result in results.items():
                post=terminal(result.samples,c,config.batch)
                costs=asdict(result.cost)
                if key=='M1':costs={k:v+asdict(results['M0'].cost)[k] for k,v in costs.items()}
                methods[key]={'pre':summarize_angle(result.samples,ref,canonical,c,tm,tc,config.tolerance),
                              'post':summarize_angle(post.samples,ref,canonical,c,tm,tc,config.tolerance),
                              'cost_total':costs,'cost_incremental':asdict(result.cost),'terminal_diagnostic_cost':asdict(post.cost),
                              'shared_upstream':'M0' if key=='M1' else None}
                outputs[key]=result.samples
                np.savez_compressed(case/f'{key}.npz',pre=result.samples,post=post.samples,
                                    finite_pre=np.isfinite(result.samples).all(1),finite_post=np.isfinite(post.samples).all(1))
                if result.trace:np.savez_compressed(case/f'{key}-trace.npz',**result.trace)
            start=perf_counter()
            moments=population(data,canonical,c,families,steps,(8,))
            write_json(case/'oracle-population.json',moments)
            population_seconds=perf_counter()-start
            equivalences={}
            for left,right in pairs:
                delta=np.abs(outputs[left]-outputs[right])
                equivalences[left+'_vs_'+right]={'max_absolute_difference':float(delta.max()),'all_finite':bool(np.isfinite(delta).all())}
            row={'case':case.name,'velocity_source':kind,'rho':rho,'theta':angle,'steps':steps,
                 'A':c.A,'rhs':c.b,'condition_A':c.condition,'condition_gram':np.linalg.cond(c.gram),
                 'target_mean':tm,'target_covariance':tc,'source_hash':array_hash(source),'reference_hash':array_hash(ref),
                 'checkpoint_sha256':metadata['sha256'] if kind=='learned' else None,
                 'setup_cost':{'wall_seconds':setup_seconds,'affine_svds':4,'affine_setup_solves':4,'two_plane_normalizations':2,'two_plane_inner_products':4},
                 'oracle_population_seconds':population_seconds,'methods':methods,'equivalences':equivalences,
                 'controls':{k:summarize_angle(arrays[k],ref,canonical,c,tm,tc,config.tolerance) for k in ['R0','R1']},
                 'noise_floor':summarize_angle(arrays['floor'],ref,canonical,c,tm,tc,config.tolerance),
                 'settings_by_method': settings_by_method,
                 'paired_intervals': (
                     refresh_intervals(outputs, ref, config.bootstrap if rho==.9 and angle==5. else 0, config.seed+6)
                     if renoise else paired_angle_intervals(
                         {k:v for k,v in outputs.items() if k!='M3-unsteered'}, ref,
                         config.bootstrap if rho==.9 and angle==min(config.angles) else 0,
                         config.seed+6, baseline='M5-S8')),
                 'stored_pre_post_bytes':sum(2*r.samples.nbytes for r in results.values()),'memory_note':'logical arrays, excludes traces/temporaries; not peak memory'}
            write_json(case/'summary.json',row);summaries.append(row)
            status['completed_cases'].append(case.name);write_json(path/'status.json',status)
            print(f'{kind} rho={rho} angle={angle}: complete',flush=True)
        write_json(path/'summary.json',summaries)
        status['state']='complete';write_json(path/'status.json',status)
        return path
    except Exception as exc:
        status.update(state='failed',error=type(exc).__name__+': '+str(exc));write_json(path/'status.json',status)
        raise


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--renoise', action='store_true', help='run the paired noise ablation instead of the repair comparison')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,default=Path('local/runs'))
    args=parser.parse_args()
    raw=tomllib.loads(args.config.read_text())
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
        os.environ[key]=str(raw.get('threads',1))
    os.environ.setdefault('MPLCONFIGDIR',str(Path('local/cache/matplotlib').resolve()))
    from .angle_study import load_angle_config
    config=load_angle_config(args.config)
    if config.refinement_steps:raise ValueError('repair study has no implicit refinement sweep; use explicit step configs')
    path=run(config,args.output,Path(__file__).resolve().parents[2],args.checkpoint,renoise=args.renoise)
    print('renoise complete:' if args.renoise else 'repair complete:',path)


if __name__=='__main__':main()
