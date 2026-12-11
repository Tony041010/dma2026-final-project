"""Bounded first-check orchestration; no training or second-stage methods."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
import tomllib
import numpy as np
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .constraints import Affine
from .flower import flower
from .gaussian import Gaussian
from .metrics import paired_intervals, summarize
from .oracle import GaussianOracle
from .sampling import ode, reinterpolate, terminal


@dataclass(frozen=True)
class Config:
    samples: int = 512
    references: int = 2000
    steps: int = 32
    batch: int = 128
    threads: int = 1
    seed: int = 20261211
    dtype: str = 'float64'
    device: str = 'cpu'
    rhos: tuple[float, ...] = (0., .9)
    targets: tuple[float, ...] = (0., 2.)
    refinement_steps: tuple[int, ...] = (16, 64)
    bootstrap: int = 128
    tolerance: float = 1e-10
    trace_count: int = 8

    def validate(self) -> 'Config':
        for key in ['samples','references','steps','batch','threads','trace_count']:
            if type(getattr(self,key)) is not int or getattr(self,key) < 1:
                raise ValueError(key+' must be a positive integer')
        if type(self.bootstrap) is not int or self.bootstrap < 0:
            raise ValueError('bootstrap must be a nonnegative integer')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32-8:
            raise ValueError('seed must be in [0, 2**32-8)')
        if self.device != 'cpu' or self.dtype not in ('float32','float64'):
            raise ValueError('supported runtime: cpu, float32 or float64')
        if not self.rhos or any(not np.isfinite(r) or abs(r)>=1 for r in self.rhos):
            raise ValueError('rhos must be finite with abs(rho)<1')
        if not self.targets or not all(np.isfinite(self.targets)):
            raise ValueError('targets must be finite and nonempty')
        if len(set(self.rhos)) != len(self.rhos) or len(set(self.targets)) != len(self.targets):
            raise ValueError('duplicate settings are not allowed')
        if any(type(s) is not int or s<1 for s in self.refinement_steps):
            raise ValueError('refinement_steps must be positive integers')
        if len(set(self.refinement_steps)) != len(self.refinement_steps):
            raise ValueError('duplicate refinement step counts')
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError('tolerance must be finite and positive')
        return self


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text())
    for key in ['rhos','targets','refinement_steps']:
        if key in raw:
            raw[key] = tuple(raw[key])
    return Config(**raw).validate()


def smoke_config(config: Config) -> Config:
    return replace(config, samples=12, references=24, steps=4, batch=5,
                   rhos=(0.,.9), targets=(2.,), refinement_steps=(), bootstrap=8).validate()


def run(config: Config, output: Path, root: Path, *, smoke: bool = False, checkpoint: Path | None = None) -> Path:
    config.validate()
    learned = None
    checkpoint_metadata = None
    if checkpoint is not None:
        from .model import load_checkpoint
        learned,checkpoint_metadata = load_checkpoint(checkpoint)
        if checkpoint_metadata['architecture']['dimension'] != 2:
            raise ValueError('first-check runner requires a 2D checkpoint')
        trained_rho = checkpoint_metadata['training_config']['rho']
        if len(config.rhos)!=1 or config.rhos[0]!=trained_rho:
            raise ValueError('evaluation rhos must contain only the checkpoint training rho')
        # Warm inference before sampler timing; include this policy in metadata.
        learned.velocity(np.zeros((1,2),dtype=config.dtype),0.)
    path = fresh_directory(output, 'smoke' if smoke else ('learned' if learned else 'pilot'))
    seeds = {role:config.seed+i for i,role in enumerate(
        ['source','reference','control','floor','eta','epsilon','bootstrap'])}
    write_json(path/'config.json', {**asdict(config), 'run_kind':'smoke' if smoke else 'pilot',
        'seed_streams':seeds, 'stream_rule':'source: seed; other roles: SeedSequence([role_seed, main_setting_index]); row-major rhos x targets; refinements reuse matching main index',
        'source_pairing':'same saved initial array across all settings; F0 draws additionally refreshed each step',
        'target':'true data conditional via ||Ax-b||_2 <= eps, eps -> 0',
        'residual_units':'original coordinate units; Euclidean tube',
        'solver':'explicit Euler, uniform [0,1]; endpoint queries t<1',
        'F0':'2509.26287v2 §3/Algorithm 1, docs/archive/PILOT.md noiseless affine limit, gamma=1',
        'timing':'sequential samplers; trace bookkeeping included; metrics/plotting excluded; learned adapter warmed once',
        'velocity_source':'learned' if learned else 'analytic unconditional oracle',
        'checkpoint':checkpoint_metadata})
    prov = provenance(root)
    if learned:
        prov.update(learned_model=True,checkpoint=checkpoint_metadata,torch=checkpoint_metadata['torch'])
    write_json(path/'provenance.json',prov)
    status = {'state':'running', 'completed_cases':[]}
    write_json(path/'status.json',status)
    try:
        source = np.random.default_rng(seeds['source']).standard_normal((config.samples,2)).astype(config.dtype)
        np.save(path/'sources.npy',source)
        write_json(path/'source_cost.json', {'normal_draws':source.size, 'source_bytes':source.nbytes,
                                            'generation_shared_across_all_cases':True})
        summaries = []
        settings = [(r,b,config.steps,'main') for r in config.rhos for b in config.targets]
        if .9 in config.rhos and 2. in config.targets:
            settings += [(.9,2.,s,'refinement') for s in config.refinement_steps if s != config.steps]
        for index,(rho,b,steps,kind) in enumerate(settings):
            # Refinements reuse the matching main case's random seeds and reference pools.
            base_index = [(r,v) for r in config.rhos for v in config.targets].index((rho,b))
            def rng(role):
                return np.random.default_rng(np.random.SeedSequence([seeds[role],base_index]))
            case = path/f'case-{index:02d}-{kind}'
            case.mkdir()
            start = perf_counter()
            dtype = np.dtype(config.dtype)
            data = Gaussian(np.zeros(2,dtype=dtype),np.array([[1,rho],[rho,1]],dtype=dtype))
            c = Affine(np.array([[1.,0.]],dtype=dtype),np.array([b],dtype=dtype))
            oracle = learned if learned is not None else GaussianOracle(data)
            setup_seconds = perf_counter()-start
            start = perf_counter()
            target_mean, target_cov = data.conditional(c)
            reference = data.conditional_draw(c,rng('reference'),config.references)
            controls = {'R0':data.conditional_draw(c,rng('control'),config.samples)}
            unconditional = data.from_source(source)
            controls['R1'] = data.matheron(unconditional,c)
            floor = data.conditional_draw(c,rng('floor'),2*config.samples)
            reference_seconds = perf_counter()-start
            arrays = {'reference':reference,'true_unconditional':unconditional,**controls,
                      'floor_a':floor[:config.samples],'floor_b':floor[config.samples:]}
            np.savez_compressed(case/'inputs.npz',**arrays)
            main = {}
            results = {}
            results['M0'] = ode(oracle,source,steps,config.batch,c,config.trace_count)
            results['M1'] = terminal(results['M0'].samples,c,config.batch)
            results['M3-base'] = reinterpolate(oracle,source,steps,config.batch,c,config.trace_count)
            results['F0'] = flower(oracle,source,steps,config.batch,c,rng('eta'),rng('epsilon'),config.trace_count)
            # Two rho controls, one target only; not an extra full sweep.
            diagnostic = kind == 'main' and b == config.targets[-1] and rho in (0.,.9)
            if diagnostic:
                results['M3-unsteered'] = reinterpolate(oracle,source,steps,config.batch,None,config.trace_count)
            outputs = {}
            for method,result in results.items():
                raw = result.samples
                post = terminal(raw,c,config.batch)
                outputs[method] = raw
                total_cost = asdict(result.cost)
                if method == 'M1':
                    upstream = asdict(results['M0'].cost)
                    total_cost = {key:total_cost[key]+upstream[key] for key in total_cost}
                main[method] = {
                    'cost_total':total_cost,
                    'role':'diagnostic' if method == 'M3-unsteered' else 'main',
                    'pre':summarize(raw,reference,c,target_mean,target_cov,config.tolerance),
                    'post':summarize(post.samples,reference,c,target_mean,target_cov,config.tolerance),
                    'cost_incremental':asdict(result.cost),
                    'shared_upstream':'M0' if method == 'M1' else None,
                    'cost_total_wall_seconds':result.cost.wall_seconds+(results['M0'].cost.wall_seconds if method=='M1' else 0.),
                    'terminal_diagnostic_cost':asdict(post.cost)}
                np.savez_compressed(case/(method+'.npz'),pre=raw,post=post.samples,
                                    finite_pre=np.isfinite(raw).all(axis=1),finite_post=np.isfinite(post.samples).all(axis=1))
                if result.trace:
                    np.savez_compressed(case/(method+'-trace.npz'),**result.trace)
            control_metrics = {key:summarize(x,reference,c,target_mean,target_cov,config.tolerance) for key,x in controls.items()}
            floors = {'matched_reference_vs_reference':summarize(floor[:config.samples],floor[config.samples:],c,target_mean,target_cov,config.tolerance),
                      'matched_reference_vs_full_reference':summarize(floor[:config.samples],reference,c,target_mean,target_cov,config.tolerance)}
            exact_errors = np.linalg.norm(results['M0'].samples-unconditional,axis=1)
            finite_error = exact_errors[np.isfinite(exact_errors)]
            summary = {'case':case.name,'kind':kind,'rho':rho,'b':b,'steps':steps,'seed_sequence_case_index':base_index,
                'A':c.A,'rhs':c.b,'covariance':data.covariance,'null_basis':c.Q,
                'target_mean':target_mean,'target_covariance':target_cov,'constraint_condition':c.condition,
                'stored_array_bytes':sum(a.nbytes for a in arrays.values()) + sum(2*x.size*x.dtype.itemsize for x in outputs.values()),
                'memory_note':'logical input and pre/post output array bytes, excludes traces/temporaries; not peak RSS',
                'hashes':{'source':array_hash(source),**{k:array_hash(v) for k,v in arrays.items()}},
                'setup':{'seconds':setup_seconds,'constraint_svd':1,'constraint_setup_solves':1,'gaussian_cholesky':1,'gaussian_eigh':1},
                'reference_cost':{'wall_seconds':reference_seconds,'conditional_linear_solves':4,'matheron_solves':1,
                                  'conditional_root_eigh':3,'normal_draws':config.references+3*config.samples,
                                  'exact_unconditional_map_examples':config.samples},
                'methods':main,'controls':control_metrics,'noise_floors':floors,
                'velocity_source':'learned' if learned else 'oracle','checkpoint_sha256':checkpoint_metadata['sha256'] if checkpoint_metadata else None,
                'M0_exact_map_error':{'interpretation':'combined model and integration error' if learned else 'integration error', 'finite':len(finite_error),'mean':float(finite_error.mean()) if len(finite_error) else None,
                                      'max':float(finite_error.max()) if len(finite_error) else None},
                'paired_intervals':paired_intervals({k:v for k,v in outputs.items() if k!='M3-unsteered'},reference,c,rng('bootstrap'),config.bootstrap)}
            write_json(case/'summary.json',summary)
            from .plotting import plot_case
            plot_case(case,summary,outputs,reference,results)
            summaries.append(summary)
            status['completed_cases'].append(case.name)
            write_json(path/'status.json',status)
        write_json(path/'summary.json',summaries)
        from .plotting import plot_overview
        plot_overview(path,summaries)
        status['state'] = 'complete'
        write_json(path/'status.json',status)
        return path
    except Exception as exc:
        status.update(state='failed',error=type(exc).__name__+': '+str(exc))
        write_json(path/'status.json',status)
        raise
