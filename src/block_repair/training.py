"""Masked cross-entropy training for the linear mask-source DFM path.

This trains posterior marginals used by the DFM reveal rates in spec Section 1.2;
it does not regress a continuous velocity or train the repair kernel.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_dataset
from .model import MASK, MaskedTransformer, ModelConfig
from .utils import fingerprint, metadata, new_run, resolve_device, seed_everything, write_json


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    validation_interval: int = 100
    seed: int = 0
    threads: int = 1

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size, self.validation_interval, self.threads) < 1:
            raise ValueError("Training counts must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer settings")


def corrupt(clean: torch.Tensor, time: torch.Tensor, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent masking on CPU; reveal probability is generation time."""
    mask = torch.rand(clean.shape, generator=rng) >= time[:, None]
    return clean.masked_fill(mask, MASK), mask


def masked_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum masked token losses per example, then average examples (w(t)=1)."""
    losses = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return (losses * mask).sum(dim=1).mean()


@torch.inference_mode()
def validate(model: MaskedTransformer, grids: np.ndarray, batch_size: int, device: torch.device, seed: int) -> dict:
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    clean = torch.from_numpy(grids.reshape(len(grids), -1).astype(np.int64))
    reports = {}
    for time_value in (0.1, 0.5, 0.9):
        loss_sum, correct, masked = 0.0, 0, 0
        for start in range(0, len(clean), batch_size):
            target = clean[start:start + batch_size]
            time = torch.full((len(target),), time_value)
            tokens, mask = corrupt(target, time, rng)
            logits = model(tokens.to(device), time.to(device))
            loss_sum += float(masked_loss(logits, target.to(device), mask.to(device))) * len(target)
            predictions = logits.argmax(-1).cpu()
            correct += int(((predictions == target) & mask).sum())
            masked += int(mask.sum())
        reports[str(time_value)] = {
            "loss_per_example": loss_sum / len(clean),
            "masked_accuracy": correct / masked if masked else None,
            "masked_tokens": masked,
        }
    return {"loss": float(np.mean([v["loss_per_example"] for v in reports.values()])), "by_time": reports}


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[MaskedTransformer, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = MaskedTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(resolve_device(device)).eval()
    return model, checkpoint


def train(
    dataset: str | Path, output: str | Path, model_config: ModelConfig,
    config: TrainConfig, device_name: str = "cpu", resume: str | Path | None = None,
) -> Path:
    device = resolve_device(device_name)
    splits, _ = load_dataset(dataset)
    if splits["train"].shape[1:] != (model_config.height, model_config.width):
        raise ValueError("Model and dataset grid dimensions differ")
    dataset_id = fingerprint(Path(dataset) / "manifest.json")
    torch.set_num_threads(config.threads)
    seed_everything(config.seed)
    model = MaskedTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    rng = torch.Generator().manual_seed(config.seed)
    start_step, best_loss = 0, float("inf")
    previous_best = None
    if resume is not None:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint["model_config"] != asdict(model_config) or checkpoint["dataset_id"] != dataset_id:
            raise ValueError("Resume checkpoint model or dataset does not match")
        previous = checkpoint["train_config"].copy()
        requested = asdict(config)
        previous.pop("steps")
        requested.pop("steps")
        if previous != requested:
            raise ValueError("Resume may extend steps but must keep other training settings")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step, best_loss = checkpoint["step"], checkpoint["best_loss"]
        rng.set_state(checkpoint["generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_state"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if config.steps <= start_step:
            raise ValueError("Resume steps must exceed the saved step")
        # Preserve the actual historical best, not merely the last transition.
        source = Path(resume).parent / "best.pt"
        if checkpoint["validation"]["loss"] == best_loss:
            previous_best = checkpoint
        elif source.exists():
            previous_best = torch.load(source, map_location="cpu", weights_only=True)
        if (previous_best is None or previous_best["dataset_id"] != dataset_id
                or previous_best["model_config"] != asdict(model_config)
                or previous_best["validation"]["loss"] != best_loss):
            raise ValueError("Resume requires the previous run's matching best.pt alongside last.pt")
    output = new_run(output)
    if previous_best is not None:
        torch.save(previous_best, output / "best.pt")
    run_config = {"model": asdict(model_config), "training": asdict(config)}
    run_metadata = metadata(run_config, str(device))
    run_metadata.update(dataset=str(Path(dataset).resolve()), dataset_id=dataset_id,
                        resume=None if resume is None else str(Path(resume).resolve()))
    write_json(output / "metadata.json", run_metadata)
    clean = torch.from_numpy(splits["train"].reshape(len(splits["train"]), -1).astype(np.int64))
    with (output / "history.jsonl").open("w") as log:
        for step in range(start_step + 1, config.steps + 1):
            model.train()
            batch = clean[torch.randint(len(clean), (config.batch_size,), generator=rng)]
            time = torch.rand(len(batch), generator=rng)
            tokens, mask = corrupt(batch, time, rng)
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens.to(device), time.to(device))
            loss = masked_loss(logits, batch.to(device), mask.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            report = {"step": step, "train_loss": float(loss.detach())}
            if step % config.validation_interval == 0 or step == config.steps:
                validation = validate(model, splits["validation"], config.batch_size, device, config.seed + 10000)
                report["validation"] = validation
                improved = validation["loss"] < best_loss
                best_loss = min(best_loss, validation["loss"])
                checkpoint = {
                    "format_version": 1, "model_config": asdict(model_config),
                    "train_config": asdict(config), "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "step": step,
                    "best_loss": best_loss, "validation": validation, "dataset_id": dataset_id,
                    "generator_state": rng.get_state(), "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                }
                torch.save(checkpoint, output / "last.pt")
                if improved:
                    torch.save(checkpoint, output / "best.pt")
                print(json.dumps(report), flush=True)
            log.write(json.dumps(report, allow_nan=False) + "\n")
            log.flush()
    return output
