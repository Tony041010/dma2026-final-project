"""Bounded fixed-intersection study, sequential CPU timing and paired artifacts."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import tomllib
import numpy as np
from .accounting import Cost
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .constraints import angle_constraints
from .gaussian import Gaussian
from .oracle import GaussianOracle
from .sampling import ode, terminal, reinterpolate, split_project
from .flower import flower
from .angle_metrics import summarize_angle, directions, paired_angle_intervals
from .angle_diagnostics import population


@dataclass(frozen=True)
class AngleConfig:
    samples: int = 256
    references: int = 2000
    steps: int = 32
    batch: int = 128
    threads: int = 1
    seed: int = 20261401
    dtype: str = 'float64'
    device: str = 'cpu'
    rhos: tuple[float, ...] = (0., .9)
    target: tuple[float, ...] = (2., 2.)
    angles: tuple[float, ...] = (90.,45.,15.,5.)
    sweeps: tuple[int, ...] = (1,2,4,8)
    refinement_steps: tuple[int, ...] = (16,64,128)
    bootstrap: int = 0
    tolerance: float = 1e-10
    trace_count: int = 8

    def validate(self) -> 'AngleConfig':
        for key in ['samples','references','steps','batch','threads','trace_count']:
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(key+' must be a positive integer')
        if type(self.seed) is not int or not 0<=self.seed<2**32-20:
            raise ValueError('invalid seed')
        if self.dtype not in ('float32','float64') or self.device!='cpu':
            raise ValueError('CPU float32/float64 only')
        if len(self.target)!=2 or not np.isfinite(self.target).all():
            raise ValueError('require two finite targets')
        for values, predicate in [(self.angles,lambda v:np.isfinite(v) and 0<v<=90),
                                  (self.rhos,lambda v:np.isfinite(v) and abs(v)<1),
                                  (self.sweeps,lambda v:type(v) is int and v>0)]:
            if not values or len(set(values))!=len(values) or not all(predicate(v) for v in values):
                raise ValueError('invalid angles/rhos/sweeps')
        if len(set(self.refinement_steps))!=len(self.refinement_steps) or any(type(v) is not int or v<1 for v in self.refinement_steps):
            raise ValueError('invalid refinement steps')
        if type(self.bootstrap) is not int or self.bootstrap<0 or not np.isfinite(self.tolerance) or self.tolerance<=0:
            raise ValueError('invalid bootstrap/tolerance')
        return self


def load_angle_config(path: Path) -> AngleConfig:
    raw = tomllib.loads(path.read_text())
    for key in ['rhos','target','angles','sweeps','refinement_steps']:
        if key in raw:
            raw[key] = tuple(raw[key])
    return AngleConfig(**raw).validate()


def gaussian4(rho: float, dtype: str = 'float64') -> Gaussian:
    cov = np.eye(4,dtype=dtype)
    cov[0,2] = cov[2,0] = cov[1,3] = cov[3,1] = rho
    return Gaussian(np.zeros(4,dtype=dtype),cov)


def run_angles(config: AngleConfig, output: Path, root: Path, checkpoint: Path | None = None) -> Path:
    config.validate()
    learned,metadata = None,None
    if checkpoint:
        import torch
        from .model import load_checkpoint
        torch.set_num_threads(config.threads)
        learned,metadata = load_checkpoint(checkpoint)
        tc = metadata['training_config']
        if metadata['architecture']['dimension']!=4 or tuple(config.rhos)!=(tc['rho'],) or tc.get('dimension')!=4:
            raise ValueError('4D checkpoint must match the single evaluation rho')
        learned.velocity(np.zeros((1,4),dtype=config.dtype),0.)
    path = fresh_directory(output,'angles-learned' if learned else 'angles-oracle')
    write_json(path/'config.json',{**asdict(config),'checkpoint':metadata,
        'target_measure':'true data conditional; supplied Euclidean residual tube ||Ax-b||_2<=eps as eps -> 0; constant invertible row changes preserve limit',
        'canonical_basis':'x3,x4; normal distance ||(x1,x2)-(b1,b2)||_2',
        'solver':'explicit Euler / uniform [0,1]; endpoint queries t<1',
        'split_order':'first family e1, then rotated second; reset each endpoint, no persistence',
        'sweep_counter':'complete population sweeps; projection_calls/examples count each batched family solve',
        'seed_rule':'source=seed; reference/control/floor/eta/epsilon=seed+1/2/3/4/5 with SeedSequence([role_seed,round((rho+1)*1e8)]); bootstrap=seed+6 directly, common index resamplings across cases; shared across angles and refinements',
        'F0':'FLOWER v2 Algorithm 1, declared noiseless affine limit, gamma=1; local isotropic uncertainty, refreshed source',
        'timing':'sequential; trace bookkeeping included; metrics, reference and post correction separately charged; learned inference warmed once',
        'free_directions':directions(2),'ambient_directions':directions(4),
        'metric_convention':'16-direction free sliced W1 and sliced energy (biased empirical); population covariance ddof=0; learned W2 is Gaussian moment approximation'})
    prov = provenance(root)
    prov.update(checkpoint=metadata,learned_model=learned is not None)
    write_json(path/'provenance.json',prov)
    status = {'state':'running','completed_cases':[]}
    write_json(path/'status.json',status)
    summaries = []
    try:
        start = perf_counter()
        source = np.random.default_rng(config.seed).standard_normal((config.samples,4)).astype(config.dtype)
        np.save(path/'sources.npy',source)
        write_json(path/'source_cost.json',{'normal_draws':source.size,'wall_seconds':perf_counter()-start,'sha256':array_hash(source)})
        for ri,rho in enumerate(config.rhos):
            start = perf_counter()
            data = gaussian4(rho,config.dtype)
            canonical,_,_ = angle_constraints(90.,np.array(config.target,dtype=config.dtype))
            data_setup_seconds = perf_counter()-start
            def rng(offset):
                return np.random.default_rng(np.random.SeedSequence([config.seed+offset,int(round((rho+1)*1e8))]))
            start = perf_counter()
            tm,tc = data.conditional(canonical)
            reference = data.conditional_draw(canonical,rng(1),config.references)
            r0 = data.conditional_draw(canonical,rng(2),config.samples)
            exact = data.from_source(source)
            r1 = data.matheron(exact,canonical)
            floor = data.conditional_draw(canonical,rng(3),config.samples)
            reference_seconds = perf_counter()-start
            np.savez_compressed(path/f'inputs-rho-{ri}.npz',reference=reference,R0=r0,R1=r1,floor=floor,exact_unconditional=exact)
            write_json(path/f'reference-rho-{ri}.json',{'mean':tm,'covariance':tc,'data_covariance':data.covariance,
                'hashes':{k:array_hash(v) for k,v in dict(reference=reference,R0=r0,R1=r1,floor=floor).items()},
                'wall_seconds':reference_seconds,'conditional_solves':4,'matheron_solves':1,'conditional_root_eigh':3,
                'normal_draws':2*(config.references+2*config.samples),'exact_map_examples':config.samples,
                'data_setup_seconds':data_setup_seconds,'gaussian_cholesky':1,'gaussian_eigh':1,'canonical_svd':1,'canonical_setup_solve':1})
            velocity = learned if learned else GaussianOracle(data)
            settings = [(theta,config.steps,'main') for theta in config.angles]
            # A single difficult angle, all methods; controls remain in main grid.
            if rho==.9:
                settings += [(min(config.angles),s,'refinement') for s in config.refinement_steps if s!=config.steps]
            for theta,steps,kind in settings:
                case = path/f'case-{len(summaries):02d}-{kind}'
                case.mkdir()
                start = perf_counter()
                canonical,c,families = angle_constraints(theta,np.array(config.target,dtype=config.dtype))
                setup_seconds = perf_counter()-start
                results = {'M0':ode(velocity,source,steps,config.batch,c,config.trace_count)}
                results['M1'] = terminal(results['M0'].samples,c,config.batch)
                results['M3-base'] = reinterpolate(velocity,source,steps,config.batch,c,config.trace_count)
                for s in config.sweeps:
                    results[f'M5-S{s}'] = reinterpolate(velocity,source,steps,config.batch,c,config.trace_count,families=families,sweeps=s)
                results['F0'] = flower(velocity,source,steps,config.batch,c,rng(4),rng(5),config.trace_count)
                if theta==max(config.angles) and kind=='main':
                    results['M3-unsteered'] = reinterpolate(velocity,source,steps,config.batch,None,config.trace_count)
                methods,outputs = {},{}
                for key,result in results.items():
                    raw = result.samples
                    post = terminal(raw,c,config.batch)
                    costs = asdict(result.cost)
                    if key=='M1':
                        costs = {k:v+asdict(results['M0'].cost)[k] for k,v in costs.items()}
                    methods[key] = {'pre':summarize_angle(raw,reference,canonical,c,tm,tc,config.tolerance),
                                    'post':summarize_angle(post.samples,reference,canonical,c,tm,tc,config.tolerance),
                                    'cost_total':costs,'cost_incremental':asdict(result.cost),
                                    'shared_upstream':'M0' if key=='M1' else None,
                                    'terminal_diagnostic_cost':asdict(post.cost)}
                    outputs[key] = raw
                    np.savez_compressed(case/f'{key}.npz',pre=raw,post=post.samples,
                                        finite_pre=np.isfinite(raw).all(1),finite_post=np.isfinite(post.samples).all(1))
                    if result.trace:
                        # Supplied and canonical residuals on first-index traces; aggregate supplied in Trace.
                        tr = dict(result.trace)
                        for field in ['state','raw_endpoint','corrected_endpoint']:
                            if field in tr:
                                tr[field+'_canonical_distance'] = np.linalg.norm(tr[field][...,:2]-canonical.b,axis=-1)
                        np.savez_compressed(case/f'{key}-trace.npz',**tr)
                # Fixed-endpoint identity, distinct from feedback through later queries.
                start = perf_counter()
                diagnostic_cost = Cost()
                split = split_project(exact,families,max(config.sweeps),config.batch,diagnostic_cost)
                fixed_error = float(np.max(np.abs(c.project(split)-c.project(exact))))
                terminal_identity_seconds = perf_counter()-start
                start = perf_counter()
                moments = population(data,canonical,c,families,steps,config.sweeps)
                moment_seconds = perf_counter()-start
                write_json(case/'oracle-population.json',moments)
                # Linear Gaussian identity: delta D_t = J_D(t) delta x, including normal -> tangent coupling.
                start = perf_counter()
                feedback = {}
                joint = results['M3-base'].trace
                for s in config.sweeps:
                    split_trace = results[f'M5-S{s}'].trace
                    mismatch,coupling = [],[]
                    for i in range(1,steps):
                        t = i/steps
                        delta = split_trace['state'][i-1]-joint['state'][i-1]
                        variance = (1-t)**2*np.eye(4)+t*t*data.covariance
                        jac = np.linalg.solve(variance,t*data.covariance).T
                        observed = split_trace['raw_endpoint'][i,:,2:]-joint['raw_endpoint'][i,:,2:]
                        predicted = delta@jac[2:,:].T
                        mismatch.append(float(np.max(np.abs(observed-predicted))))
                        coupling.append(float(np.mean(np.linalg.norm(delta[:,:2]@jac[2:,:2].T,axis=1))))
                    feedback[f'M5-S{s}'] = {'oracle_linear_identity_max_error':max(mismatch,default=0.) if not learned else None,
                        'oracle_normal_to_tangent_query_contribution_max_mean':max(coupling,default=0.),
                        'interpretation':'oracle Jacobian diagnostic; for learned runs not an identity of the learned model'}
                feedback_seconds = perf_counter()-start
                summary = {'case':case.name,'rho':rho,'theta':theta,'steps':steps,'kind':kind,
                    'velocity_source':'learned' if learned else 'oracle','checkpoint_sha256':metadata['sha256'] if metadata else None,
                    'A':c.A,'rhs':c.b,'condition_A':c.condition,'condition_gram':np.linalg.cond(c.gram),
                    'rank':int(np.linalg.matrix_rank(c.A)),'canonical_A':canonical.A,'canonical_rhs':canonical.b,
                    'target_mean':tm,'target_covariance':tc,'data_covariance':data.covariance,
                    'source_hash':array_hash(source),'reference_hash':array_hash(reference),
                    'setup_cost':{'wall_seconds':setup_seconds,'svds':4,'setup_linear_solves':4},
                    'methods':methods,
                    'controls':{k:summarize_angle(x,reference,canonical,c,tm,tc,config.tolerance) for k,x in dict(R0=r0,R1=r1).items()},
                    'noise_floor':summarize_angle(floor,reference,canonical,c,tm,tc,config.tolerance),
                    'M0_exact_map_error_mean':float(np.linalg.norm(results['M0'].samples-exact,axis=1).mean()),
                    'terminal_split_identity_max_error':fixed_error,'terminal_identity_cost':asdict(diagnostic_cost),
                    'terminal_identity_extra_joint_solves':2,'terminal_identity_wall_seconds':terminal_identity_seconds,
                    'oracle_moment_diagnostic_seconds':moment_seconds,'feedback':feedback,'feedback_diagnostic_seconds':feedback_seconds,
                    'diagnostic_cost_note':'privileged population recurrences: O(steps*(methods+1)) small matrix updates, excluded from sampler; feedback: steps-1 analytic Jacobian solves per sweep setting',
                    'stored_pre_post_bytes':sum(2*x.samples.nbytes for x in results.values()),
                    'memory_note':'logical output bytes only; not peak memory',
                    'paired_intervals':paired_angle_intervals({k:v for k,v in outputs.items() if k!='M3-unsteered'},reference,config.bootstrap,config.seed+6)}
                write_json(case/'summary.json',summary)
                summaries.append(summary)
                status['completed_cases'].append(case.name)
                write_json(path/'status.json',status)
                print(f'rho={rho} angle={theta} steps={steps}: complete',flush=True)
        write_json(path/'summary.json',summaries)
        plot_angles(path,summaries)
        status['state'] = 'complete'
        write_json(path/'status.json',status)
        return path
    except Exception as exc:
        status.update(state='failed',error=type(exc).__name__+': '+str(exc))
        write_json(path/'status.json',status)
        raise


def plot_angles(path: Path, summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in summaries if r['kind']=='main' and r['rho']==max(x['rho'] for x in summaries)]
    if not rows:
        return
    fig,axes = plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    keys = [k for k in rows[0]['methods'] if k not in ['M0','M3-unsteered']]
    for key in keys:
        angles = [r['theta'] for r in rows]
        metric = [r['methods'][key]['pre'] for r in rows]
        axes[0].plot(angles,[max(1e-15,m['canonical_distance_mean']) for m in metric],'.-',label=key)
        axes[1].plot(angles,[m['free_sliced_w1'] for m in metric],'.-',label=key)
        axes[2].plot([r['methods'][key]['cost_total']['wall_seconds']*1000 for r in rows],
                     [m['free_sliced_w1'] for m in metric],'.-',label=key)
    axes[0].set(xlabel='constraint angle (degrees)',ylabel='mean canonical distance',yscale='log')
    axes[1].set(xlabel='constraint angle (degrees)',ylabel='free 16-direction empirical sliced W1')
    axes[2].set(xlabel='sampler wall time (ms; descriptive single run)',ylabel='free sliced W1')
    axes[0].legend(fontsize=7)
    fig.savefig(path/'angle-overview.png',dpi=160)
    plt.close(fig)
    # Paired first-index endpoints on difficult angle, target contours in tangent plane.
    row = min(rows,key=lambda r:r['theta'])
    refpath = next(path.glob('inputs-rho-*.npz'))
    for candidate in path.glob('inputs-rho-*.npz'):
        ref = np.load(candidate)['reference']
        if array_hash(ref)==row['reference_hash']:
            refpath = candidate
            break
    reference = np.load(refpath)['reference']
    selected = ['M1','M3-base','M5-S1','M5-S8','F0']
    selected = [k for k in selected if k in row['methods']]
    fig,axes = plt.subplots(1,len(selected),figsize=(3*len(selected),3),constrained_layout=True)
    for ax,key in zip(np.atleast_1d(axes),selected):
        x = np.load(path/row['case']/f'{key}.npz')['pre']
        ax.scatter(reference[:512,2],reference[:512,3],s=3,c='gray',alpha=.25)
        ax.scatter(x[:512,2],x[:512,3],s=3,alpha=.35)
        for i in range(min(8,len(x))):
            ax.annotate(str(i),(x[i,2],x[i,3]),fontsize=7,color='red')
        ax.set(title=key,xlabel='x3',ylabel='x4',xlim=(-3,5),ylim=(-3,5),aspect='equal')
    fig.suptitle(f"Paired first indices; angle={row['theta']}°; gray=true conditional")
    fig.savefig(path/'paired-free.png',dpi=160)
    plt.close(fig)
