"""Small unconditional independent-path FM model for the CPU reconstruction pilot."""
import argparse
import hashlib
from pathlib import Path
import tarfile
from time import perf_counter
import tomllib

import numpy as np
import torch
from torch import nn

from .artifacts import array_hash, fresh_directory, provenance, write_json

ARCHIVE_MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'


def digest(path: Path, algorithm: str = 'sha256') -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def images(path: Path, member: str) -> np.ndarray:
    # Read a named regular binary member only. No pickle or filesystem extraction.
    with tarfile.open(path, 'r|gz') as archive:
        for item in archive:
            if item.name == 'cifar-10-batches-bin/'+member+'.bin' and item.isfile():
                raw = archive.extractfile(item).read()
                return np.frombuffer(raw, np.uint8).reshape(10000, 3073)[:, 1:].reshape(-1, 3, 32, 32).copy()
    raise ValueError(member)


class VelocityCNN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem = nn.Conv2d(15, width, 3, padding=1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
                          nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
            for _ in range(3)])
        self.end = nn.Sequential(nn.SiLU(), nn.Conv2d(width, 12, 3, padding=1),
                                 nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        z = nn.functional.pixel_unshuffle(x, 2)
        time = torch.cat([t, (t*torch.pi).sin(), (t*torch.pi).cos()], 1)
        z = torch.cat([z, time.expand(-1, -1, 16, 16)], 1)
        h = self.stem(z.contiguous(memory_format=torch.channels_last))
        for layer in self.layers:
            h = h + layer(h)
        return self.end(h)


def network(width: int) -> VelocityCNN:
    return VelocityCNN(width).to(memory_format=torch.channels_last)


def train(config: Path, data: Path, output: Path) -> None:
    cfg = tomllib.loads(config.read_text())
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(cfg['train_seed'])
    raw = images(data, 'data_batch_1')
    path = fresh_directory(output, 'cifar-train')
    print(path, flush=True)
    write_json(path/'config.json', cfg)
    write_json(path/'provenance.json', dict(provenance(Path(__file__).resolve().parents[2]),
               torch=torch.__version__, train_batch_hash=array_hash(raw), dtype='float32',
               learned_model=True))
    model = network(cfg['width'])
    n, b = cfg['train_size'], cfg['batch']
    clean = torch.tensor(raw).float()/127.5-1
    val = clean[n:n+cfg['validation_size']]
    gen = torch.Generator().manual_seed(cfg['train_seed']+1)
    noise = torch.randn(val.shape, generator=gen)
    time = torch.rand((len(val), 1, 1, 1), generator=gen)
    val_x = time*val+(1-time)*noise
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['updates'], eta_min=1e-4)
    best, history = float('inf'), []
    start = perf_counter()
    for i in range(1, cfg['updates']+1):
        y = clean[torch.randint(n, (b,))]
        x = torch.randn_like(y)
        t = torch.rand(b, 1, 1, 1)
        loss = (model(t*y+(1-t)*x, t)-(y-x)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i % cfg['validate_every'] == 0:
            with torch.no_grad():
                mse = (model(val_x, time)-(val-noise)).square().mean().item()
            history.append(dict(update=i, validation=mse, train=loss.item(), seconds=perf_counter()-start))
            print(i, mse, history[-1]['seconds'], flush=True)
            if mse < best:
                best = mse
                torch.save(dict(weights=model.state_dict(), update=i, validation=best,
                                config=cfg, train_batch_hash=array_hash(raw)), path/'checkpoint.pt')
            write_json(path/'history.json', history)
    write_json(path/'status.json', dict(state='complete', seconds=perf_counter()-start,
               selected=min(history, key=lambda r: r['validation']), sha256=digest(path/'checkpoint.pt'),
               parameters=sum(p.numel() for p in model.parameters()), examples=b*cfg['updates'],
               validation_examples=len(val)*len(history)))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--config', type=Path, required=True)
    args.add_argument('--data', type=Path, required=True)
    args.add_argument('--output', type=Path, default=Path('local/runs'))
    train(**vars(args.parse_args()))
