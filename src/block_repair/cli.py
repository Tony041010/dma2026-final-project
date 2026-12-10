"""Linux-friendly CLI; algorithms live in the component modules."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import DataConfig, save_dataset
from .connected import ConnectedDataConfig, save_connected_dataset
from .evaluation import EvaluationConfig, evaluate, save_drafts
from .model import ModelConfig
from .sampling import SamplingConfig
from .training import TrainConfig, train
from .utils import load_config, new_run, write_json


def smoke(output: str | Path, size: int = 8) -> Path:
    """Tiny integration check: two optimizer updates, not a research training run."""
    output = new_run(output)
    if size not in (8, 16):
        raise ValueError("Smoke grid size must be 8 or 16")
    data_config = ConnectedDataConfig(height=size, width=size, seed=123,
                                      occupied_counts=[size*size//4, 3*size*size//8, size*size//2],
                                      train_per_count=8, validation_per_count=4, test_per_count=4,
                                      burnin_sweeps=8, spacing_sweeps=2)
    model_config = ModelConfig(height=size, width=size, hidden=16, layers=1, heads=2, dropout=0)
    training_config = TrainConfig(steps=2, batch_size=4, validation_interval=1, seed=123)
    sampling_config = SamplingConfig(drafts=4, steps=4, batch_size=4, seed=123)
    evaluation_config = EvaluationConfig(target=3*size*size//8, rounds=2, seeds=[123], methods=[
        "raw", "count_only", "independent", "weighted_free", "count_preserving",
    ])
    save_connected_dataset(data_config, output / "data")
    train(output / "data", output / "train", model_config, training_config)
    save_drafts(output / "train/best.pt", output / "drafts", sampling_config, "cpu")
    evaluate(output / "train/best.pt", output / "drafts", output / "data", output / "evaluation", evaluation_config)
    write_json(output / "smoke.json", {"status": "passed", "optimizer_steps": 2, "grid_size": size,
                                       "warning": "Execution check only; two optimizer updates and short sampler warm-up do not establish model quality or mixing."})
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Masked discrete flow matching and constraint-preserving block repair")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("generate-data", help="Generate deduplicated binary-grid splits")
    data.add_argument("--config", default="configs/data.toml")
    data.add_argument("--output", required=True)
    data.add_argument("--samples", type=int)
    data.add_argument("--per-count", type=int, help="Connected-data override: training draws per count; each held-out split gets half")
    data.add_argument("--occupied-counts", type=int, nargs="+", help="Connected-data override: explicit occupied counts")
    data.add_argument("--resume-data", action="store_true", help="Resume matching connected-data checkpoints")
    data.add_argument("--max-groups", type=int, help="Checkpoint and return after this many new split/count groups")
    training = commands.add_parser("train", help="Train the mask-source DFM denoiser")
    training.add_argument("--config", default="configs/train.toml")
    training.add_argument("--data", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--device", default="cpu")
    training.add_argument("--steps", type=int)
    training.add_argument("--resume")
    drafts = commands.add_parser("sample-drafts", help="Generate a reusable paired draft pool")
    drafts.add_argument("--config", default="configs/eval.toml")
    drafts.add_argument("--checkpoint", required=True)
    drafts.add_argument("--output", required=True)
    drafts.add_argument("--device", default="cpu")
    evaluation = commands.add_parser("evaluate", help="Compare repair methods on a shared draft pool")
    evaluation.add_argument("--config", default="configs/eval.toml")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--drafts", required=True)
    evaluation.add_argument("--data", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--split", choices=("validation", "test"))
    evaluation.add_argument("--target", type=int, help="Requested occupied count for this evaluation")
    evaluation.add_argument("--rounds", type=int, help="Maximum repair rounds")
    smoke_parser = commands.add_parser("smoke", help="Tiny CPU check with two optimizer updates")
    smoke_parser.add_argument("--output", required=True)
    smoke_parser.add_argument("--size", type=int, choices=(8, 16), default=8)
    args = parser.parse_args(argv)
    try:
        if args.command == "smoke":
            destination = smoke(args.output, args.size)
        else:
            config = load_config(args.config)
            if args.command == "generate-data":
                if "connected_data" in config:
                    settings = config["connected_data"].copy()
                    if args.samples is not None:
                        raise ValueError("Connected data uses --per-count instead of --samples")
                    if args.per_count is not None:
                        settings.update(train_per_count=args.per_count, validation_per_count=max(2, args.per_count // 2),
                                        test_per_count=max(2, args.per_count // 2))
                    if args.occupied_counts is not None:
                        settings["occupied_counts"] = args.occupied_counts
                    destination = save_connected_dataset(ConnectedDataConfig(**settings), args.output, args.resume_data, args.max_groups)
                else:
                    if args.per_count is not None or args.occupied_counts is not None or args.resume_data or args.max_groups is not None:
                        raise ValueError("--per-count/--occupied-counts require a connected_data config")
                    settings = config["data"].copy()
                    if args.samples is not None:
                        settings["samples"] = args.samples
                    destination = save_dataset(DataConfig(**settings), args.output)
            elif args.command == "train":
                settings = config["training"].copy()
                if args.steps is not None:
                    settings["steps"] = args.steps
                destination = train(args.data, args.output, ModelConfig(**config["model"]),
                                    TrainConfig(**settings), args.device, args.resume)
            elif args.command == "sample-drafts":
                torch.set_num_threads(config.get("evaluation", {}).get("threads", 1))
                destination = save_drafts(args.checkpoint, args.output, SamplingConfig(**config["sampling"]), args.device)
            else:
                settings = config["evaluation"].copy()
                if args.split is not None:
                    settings["split"] = args.split
                if args.target is not None:
                    settings["target"] = args.target
                if args.rounds is not None:
                    settings["rounds"] = args.rounds
                destination = evaluate(args.checkpoint, args.drafts, args.data, args.output,
                                       EvaluationConfig(**settings), args.device)
        print(f"Artifacts: {destination}")
    except (ValueError, FileExistsError, FileNotFoundError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
