"""Small unconditional velocity MLP and frozen NumPy sampler adapter."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from .constraints import Array


class VelocityMLP(nn.Module):
    def __init__(self, dimension: int = 2, width: int = 64, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        inputs = dimension+1
        for _ in range(depth):
            layers.extend([nn.Linear(inputs,width),nn.SiLU()])
            inputs = width
        layers.append(nn.Linear(inputs,dimension))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x,t.reshape(-1,1)],dim=1))


class FrozenVelocity:
    evaluation_kind = 'learned'

    def __init__(self, model: VelocityMLP):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.dtype = next(model.parameters()).dtype

    def velocity(self, x: Array, t: float) -> Array:
        with torch.inference_mode():
            tensor = torch.as_tensor(np.array(x,copy=True),dtype=self.dtype,device='cpu')
            time = torch.full((len(x),1),t,dtype=self.dtype,device='cpu')
            return self.model(tensor,time).numpy().astype(x.dtype)


def load_checkpoint(path: Path) -> tuple[FrozenVelocity, dict]:
    saved = torch.load(path,map_location='cpu',weights_only=True)
    architecture = saved['architecture']
    model = VelocityMLP(**architecture).to(dtype=getattr(torch,saved['dtype']))
    model.load_state_dict(saved['state_dict'])
    return FrozenVelocity(model), {
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'path':str(path), 'training_config':saved['training_config'],
        'architecture':architecture,'dtype':saved['dtype'],'selected_update':saved['selected_update'],
        'torch':torch.__version__,'torch_threads':torch.get_num_threads(),
        'torch_interop_threads':torch.get_num_interop_threads()}
