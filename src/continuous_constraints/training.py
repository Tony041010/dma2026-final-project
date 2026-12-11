"""Independent-path velocity regression, validation selection, one frozen checkpoint."""
from dataclasses import asdict, dataclass
import copy
from pathlib import Path
from time import perf_counter
import tomllib
import numpy as np
import torch
from .artifacts import array_hash, fresh_directory, provenance, write_json
from .gaussian import Gaussian
from .model import FrozenVelocity, VelocityMLP, load_checkpoint
from .oracle import GaussianOracle
from .sampling import ode
from .metrics import wasserstein1


@dataclass(frozen=True)
class TrainingConfig:
    rho: float = .9
    dimension: int = 2
    width: int = 64
    depth: int = 2
    batch: int = 128
    updates: int = 2000
    learning_rate: float = .001
    validation: int = 4096
    validate_every: int = 200
    seed: int = 20261220
    dtype: str = 'float32'
    device: str = 'cpu'
    threads: int = 1

    def validate(self) -> 'TrainingConfig':
        for key in ['width','depth','batch','updates','validation','validate_every','threads']:
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(key+' must be a positive integer')
        if self.dimension not in (2,4):
            raise ValueError('dimension must be 2 or 4')
        if self.dtype not in ('float32','float64') or self.device!='cpu':
            raise ValueError('training supports CPU float32/float64')
        if not np.isfinite(self.rho) or abs(self.rho)>=1:
            raise ValueError('require abs(rho)<1')
        if not np.isfinite(self.learning_rate) or self.learning_rate<=0:
            raise ValueError('learning_rate must be positive')
        if type(self.seed) is not int or not 0<=self.seed<2**32-4:
            raise ValueError('invalid seed')
        return self


def load_training_config(path: Path) -> TrainingConfig:
    return TrainingConfig(**tomllib.loads(path.read_text())).validate()


def train(config: TrainingConfig, output: Path, root: Path) -> Path:
    config.validate()
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    path = fresh_directory(output,'train')
    write_json(path/'config.json',asdict(config))
    prov = provenance(root)
    prov.update(torch=torch.__version__,torch_threads=torch.get_num_threads(),
                learned_model=True,training_seeds={'initialization':config.seed,'training':config.seed+1,
                'validation_pairs':config.seed+2,'validation_generation':config.seed+3})
    write_json(path/'provenance.json',prov)
    write_json(path/'status.json',{'state':'running'})
    try:
        dtype = getattr(torch,config.dtype)
        dim = config.dimension
        if dim==4:
            from .angle_study import gaussian4
            data = gaussian4(config.rho)
        else:
            data = Gaussian(np.zeros(2),np.array([[1.,config.rho],[config.rho,1.]]))
        root_tensor = torch.tensor(data.root,dtype=dtype)
        generator = torch.Generator(device='cpu').manual_seed(config.seed+1)
        validation_rng = np.random.default_rng(config.seed+2)
        v0 = validation_rng.standard_normal((config.validation,dim))
        v1 = data.from_source(validation_rng.standard_normal((config.validation,dim)))
        vt = validation_rng.uniform(size=(config.validation,1))
        vx = (1-vt)*v0+vt*v1
        vy = v1-v0
        oracle = GaussianOracle(data)
        # Privileged oracle diagnostic only, not the training label or checkpoint objective.
        oracle_v = np.empty_like(vx)
        eye = np.eye(dim)
        for i in range(config.validation):
            t = vt[i,0]
            var = (1-t)**2*eye+t*t*data.covariance
            oracle_v[i] = (t*data.covariance-(1-t)*eye)@np.linalg.solve(var,vx[i])
        np.savez_compressed(path/'validation.npz',source=v0,data=v1,time=vt,oracle_velocity=oracle_v)
        vx_t,vt_t,vy_t = [torch.tensor(x,dtype=dtype) for x in (vx,vt,vy)]
        architecture = {'dimension':dim,'width':config.width,'depth':config.depth}
        model = VelocityMLP(**architecture).to(dtype=dtype)
        optimizer = torch.optim.Adam(model.parameters(),lr=config.learning_rate)
        best_loss = float('inf')
        best_state = None
        best_update = 0
        history = []
        start = perf_counter()
        training_seconds = 0.
        validation_seconds = 0.
        for update in range(1,config.updates+1):
            step_start = perf_counter()
            model.train()
            x0 = torch.randn(config.batch,dim,generator=generator,dtype=dtype)
            x1 = torch.randn(config.batch,dim,generator=generator,dtype=dtype)@root_tensor.T
            t = torch.rand(config.batch,1,generator=generator,dtype=dtype)
            x = (1-t)*x0+t*x1
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x,t)-(x1-x0)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite training loss at update {update}')
            loss.backward()
            optimizer.step()
            training_seconds += perf_counter()-step_start
            if update==1 or update%config.validate_every==0 or update==config.updates:
                val_start = perf_counter()
                model.eval()
                with torch.inference_mode():
                    pred = model(vx_t,vt_t)
                    val_loss = float((pred-vy_t).square().mean())
                    excess = float(np.mean((pred.numpy()-oracle_v)**2))
                if val_loss<best_loss:
                    best_loss,best_update = val_loss,update
                    best_state = copy.deepcopy(model.state_dict())
                history.append({'update':update,'train_loss_last_batch':float(loss.detach()),
                                'validation_velocity_mse':val_loss,'oracle_excess_mse_diagnostic':excess,
                                'elapsed_seconds':perf_counter()-start})
                validation_seconds += perf_counter()-val_start
                print(f'update {update}: val={val_loss:.5f}, oracle excess={excess:.5f}',flush=True)
        training_wall = perf_counter()-start
        model.load_state_dict(best_state)
        checkpoint = {'architecture':architecture,'state_dict':best_state,'dtype':config.dtype,
                      'training_config':asdict(config),'selected_update':best_update}
        torch.save(checkpoint,path/'checkpoint.pt')
        frozen,metadata = load_checkpoint(path/'checkpoint.pt')
        # Generation validation is independent of training and held-out experiment sources.
        validation_source = np.random.default_rng(config.seed+3).standard_normal((2048,dim))
        before = perf_counter()
        learned = ode(frozen,validation_source,64,config.batch)
        exact = data.from_source(validation_source)
        np.savez_compressed(path/'generation-validation.npz',source=validation_source,learned=learned.samples,exact=exact)
        generation = {'mean':learned.samples.mean(axis=0),'covariance':np.cov(learned.samples.T,bias=True),
                      'coordinate_w1':[wasserstein1(learned.samples[:,i],exact[:,i]) for i in range(dim)],
                      'paired_exact_map_error_mean':np.linalg.norm(learned.samples-exact,axis=1).mean(),
                      'nonfinite':int((~np.isfinite(learned.samples).all(axis=1)).sum()),
                      'wall_seconds':perf_counter()-before}
        selected = next(row for row in history if row['update']==best_update)
        report = {'checkpoint':metadata,'selected_validation':selected,'history':history,
                  'selection':'minimum independent validation velocity-regression MSE; no steering or held-out metrics',
                  'training_cost':{'updates':config.updates,'examples':config.updates*config.batch,
                                   'backward_calls':config.updates,'forward_calls_training':config.updates,
                                   'validation_examples':len(history)*config.validation,
                                   'validation_oracle_solve_examples':config.validation,
                                   'training_seconds':training_seconds,'validation_seconds':validation_seconds,
                                   'loop_wall_seconds':training_wall},
                  'validation_hashes':{'source':array_hash(v0),'data':array_hash(v1),'time':array_hash(vt)},
                  'generation_validation':generation,
                  'parameter_count':sum(p.numel() for p in model.parameters())}
        write_json(path/'summary.json',report)
        write_json(path/'status.json',{'state':'complete'})
        plot_training(path,history,generation,exact,learned.samples)
        return path
    except Exception as exc:
        write_json(path/'status.json',{'state':'failed','error':type(exc).__name__+': '+str(exc)})
        raise


def plot_training(path: Path, history: list[dict], generation: dict, exact: np.ndarray, learned: np.ndarray) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    axes[0].plot([h['update'] for h in history],[h['oracle_excess_mse_diagnostic'] for h in history])
    axes[0].set(xlabel='training updates',ylabel='validation MSE to unconditional oracle',yscale='log')
    for ax,x,title in zip(axes[1:],[exact,learned],['exact unconditional','learned unconditional']):
        ax.scatter(x[:512,0],x[:512,1],s=4,alpha=.4)
        ax.set(title=title,xlabel='U',ylabel='V',xlim=(-4,4),ylim=(-4,4),aspect='equal')
    fig.savefig(path/'training.png',dpi=150)
    plt.close(fig)
