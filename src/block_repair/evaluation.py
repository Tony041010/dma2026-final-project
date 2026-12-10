"""Paired draft evaluation, exact validity, diversity, and fidelity diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import load_dataset
from .diversity import Calibration, compare_sets, hamming_diversity
from .grid import Checker, components, validate_grids
from .grid_features import features
from .sampling import METHODS, SamplingConfig, adjust_count, repair, sample_drafts
from .training import load_checkpoint
from .utils import fingerprint, metadata, new_run, write_json


@dataclass
class EvaluationConfig:
    target: int = 20
    rounds: int = 16
    block_size: int = 8
    beta: float = 1.0
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    methods: list[str] = field(default_factory=lambda: ["raw", "count_only", "independent", "weighted_free", "count_preserving"])
    split: str = "validation"
    threads: int = 1
    diversity_sample_size: int = 32

    def __post_init__(self) -> None:
        if self.target < 1 or self.rounds < 0 or not 2 <= self.block_size <= 12:
            raise ValueError("Invalid target, repair rounds, or block size")
        if not np.isfinite(self.beta) or self.beta < 0 or self.threads < 1 or self.diversity_sample_size < 2:
            raise ValueError("Use finite beta >= 0 and positive thread count")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(s < 0 for s in self.seeds):
            raise ValueError("Supply distinct nonnegative evaluation seeds")
        if not self.methods or len(set(self.methods)) != len(self.methods) or any(m not in METHODS for m in self.methods):
            raise ValueError(f"Methods must be distinct names from {METHODS}")
        if self.split not in ("validation", "test"):
            raise ValueError("Reference split must be validation or test")


def summarize(
    grids: np.ndarray, target: int, wall_seconds: float,
    reference: np.ndarray | None = None, training: np.ndarray | None = None,
    feature_scale: np.ndarray | None = None,
    calibration: Calibration | None = None, diversity_sample_size: int = 32, diversity_seed: int = 0,
) -> tuple[dict, np.ndarray]:
    validate_grids(grids)
    occupied = grids.sum(axis=(1, 2))
    connected = np.array([len(components(grid)) == 1 for grid in grids])
    valid = (occupied == target) & connected
    accepted = grids[valid]
    count = len(accepted)
    unique = len({grid.tobytes() for grid in accepted})
    diversity = hamming_diversity(accepted)
    report = {
        "attempts": len(grids), "area_validity": float(np.mean(occupied == target)),
        "connectivity": float(connected.mean()), "joint_validity": float(valid.mean()),
        "valid_outputs": count, "unique_valid_outputs": unique,
        "wall_seconds": wall_seconds,
        "unique_valid_per_second": unique / wall_seconds if wall_seconds > 0 else None,
        "valid_hamming_diversity": diversity, "feature_mean_delta": None,
        "nearest_training_distance_mean": None,
        "reference_size": 0 if reference is None else len(reference),
        "valid_unique_fraction": unique / count if count else None,
        "reference_hamming_diversity": hamming_diversity(reference) if reference is not None else None,
        "distribution_comparison": {"status": "no_calibrated_reference"},
    }
    if count and reference is not None and len(reference):
        scale = np.ones(grids[0].size + 2) if feature_scale is None else feature_scale
        report["feature_mean_delta"] = float(np.linalg.norm(
            (features(accepted).mean(axis=0) - features(reference).mean(axis=0)) / scale
        ))
        # Full feature vectors are also saved for later distribution plots.
    if count and training is not None and len(training):
        distances = [float(np.min(np.mean(training != grid, axis=(1, 2)))) for grid in accepted]
        report["nearest_training_distance_mean"] = float(np.mean(distances))
    if reference is not None and calibration is not None:
        report["distribution_comparison"] = compare_sets(accepted, reference, calibration, diversity_sample_size, diversity_seed)
    return report, valid


def save_drafts(checkpoint: str | Path, output: str | Path, config: SamplingConfig, device: str) -> Path:
    model, _ = load_checkpoint(checkpoint, device)
    grids, scores, cost = sample_drafts(model, config)
    output = new_run(output)
    np.savez_compressed(output / "drafts.npz", grids=grids, scores=scores)
    info = metadata({"sampling": asdict(config)}, device)
    info.update(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=fingerprint(checkpoint), cost=cost,
                arrays_sha256=fingerprint(output / "drafts.npz"))
    write_json(output / "metadata.json", info)
    return output


def evaluate(
    checkpoint: str | Path, drafts: str | Path, dataset: str | Path,
    output: str | Path, config: EvaluationConfig, device: str = "cpu",
) -> Path:
    torch.set_num_threads(config.threads)
    model, saved = load_checkpoint(checkpoint, device)
    drafts = Path(drafts)
    draft_info = json.loads((drafts / "metadata.json").read_text())
    if draft_info["checkpoint_sha256"] != fingerprint(checkpoint):
        raise ValueError("Draft pool was generated with a different checkpoint")
    if draft_info["arrays_sha256"] != fingerprint(drafts / "drafts.npz"):
        raise ValueError("Draft pool checksum does not match metadata")
    splits, _ = load_dataset(dataset)
    if saved["dataset_id"] != fingerprint(Path(dataset) / "manifest.json"):
        raise ValueError("Evaluation dataset does not match the checkpoint's dataset")
    with np.load(drafts / "drafts.npz", allow_pickle=False) as archive:
        raw, scores = archive["grids"], archive["scores"]
    validate_grids(raw)
    if raw.shape[1:] != (model.config.height, model.config.width):
        raise ValueError("Draft grid dimensions do not match model")
    if scores.shape != raw.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid draft score array")
    if config.target > raw[0].size or config.block_size > raw[0].size:
        raise ValueError("Target count or block size exceeds grid size")
    reference = np.array([
        x for x in splits[config.split]
        if int(x.sum()) == config.target and len(components(x)) == 1
    ], dtype=np.uint8).reshape(-1, *raw.shape[1:])
    calibration_reference = np.array([
        x for x in splits["validation"]
        if int(x.sum()) == config.target and len(components(x)) == 1
    ], dtype=np.uint8).reshape(-1, *raw.shape[1:])
    calibration = Calibration.fit(calibration_reference[:256]) if len(calibration_reference) >= 2 else None
    scales = features(splits["validation"]).std(axis=0)
    scales[scales < 1e-8] = 1.0
    output = new_run(output)
    info = metadata({"evaluation": asdict(config)}, device)
    info.update(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=fingerprint(checkpoint),
                dataset=str(Path(dataset).resolve()), dataset_id=saved["dataset_id"],
                drafts=str(drafts.resolve()), draft_metadata=draft_info,
                feature_scaling="validation feature standard deviations; constant features scale 1",
                timing="amortized base generation + shared initialization + repair; excludes offline metrics and serialization")
    write_json(output / "metadata.json", info)
    write_json(output / "diversity_calibration.json", None if calibration is None else calibration.as_dict())
    sample_arrays = {"reference_features": features(reference) if len(reference) else np.empty((0, raw[0].size + 2)),
                     "feature_scale": scales}
    reports = {}
    base_wall = draft_info["cost"]["wall_seconds"]
    epsilon = draft_info["config"]["sampling"]["epsilon"]
    with (output / "attempts.jsonl").open("w") as attempts_file:
        for seed in config.seeds:
            # Save initialization separately; never recompute it per method.
            initialize_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
            start = perf_counter()
            initial = np.stack([adjust_count(x, u, config.target, initialize_rng) for x, u in zip(raw, scores)])
            initialization_wall = perf_counter() - start
            sample_arrays[f"initial_seed_{seed}"] = initial
            for method in config.methods:
                outputs, records = [], []
                for index, (draft, adjusted, confidence) in enumerate(zip(raw, initial, scores)):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
                    if method == "raw":
                        grid = draft.copy()
                        record = {"repair_rounds": 0, "model_calls": 0, "checker_calls": 0,
                                  "candidate_checks": 0, "changed_cells": 0, "wall_seconds": 0.0, "trace": []}
                    else:
                        grid, record = repair(model, adjusted, confidence, config.target, method,
                                              config.rounds, config.block_size, config.beta, rng, epsilon)
                    record.update(seed=seed, method=method, draft_id=index,
                                  base_model_evaluations=draft_info["cost"]["steps_per_layout"],
                                  initialization_changed_cells=0 if method == "raw" else int(np.count_nonzero(draft != adjusted)))
                    outputs.append(grid)
                    records.append(record)
                values = np.stack(outputs)
                wall = base_wall + (0.0 if method == "raw" else initialization_wall) + sum(r["wall_seconds"] for r in records)
                report, valid = summarize(values, config.target, wall, reference, splits["train"], scales,
                                          calibration, config.diversity_sample_size, seed)
                report.update({
                    "base_forward_calls": draft_info["cost"]["forward_calls"],
                    "base_model_evaluations": draft_info["cost"]["evaluated_examples"],
                    "repair_model_calls": sum(r["model_calls"] for r in records),
                    "checker_calls": sum(r["checker_calls"] for r in records),
                    "metrics_checker_calls": len(raw),
                    "candidate_checks": sum(r["candidate_checks"] for r in records),
                    "changed_cells": sum(r["changed_cells"] + r["initialization_changed_cells"] for r in records),
                    "max_model_evaluations_per_layout": draft_info["cost"]["steps_per_layout"] +
                        (config.rounds if method not in ("raw", "count_only", "uniform_weights") else 0),
                })
                deltas = [step["count_correction_penalty_delta"] for r in records for step in r["trace"]
                          if step["count_correction_penalty_delta"] is not None]
                report["count_correction_penalty_delta_mean"] = float(np.mean(deltas)) if deltas else None
                report["count_correction_damage_fraction"] = float(np.mean(np.array(deltas) > 0)) if deltas else None
                for record, success in zip(records, valid):
                    record["success"] = bool(success)
                    attempts_file.write(json.dumps(record, allow_nan=False) + "\n")
                key = f"{method}_seed_{seed}"
                reports[key] = report
                sample_arrays[key] = values
                sample_arrays[f"{key}_valid_features"] = features(values[valid]) if valid.any() else np.empty((0, raw[0].size + 2))
                print(json.dumps({"method": method, "seed": seed, "joint_validity": report["joint_validity"],
                                  "repair_model_calls": report["repair_model_calls"]}), flush=True)
    aggregates = {}
    for method in config.methods:
        rows = [reports[f"{method}_seed_{seed}"] for seed in config.seeds]
        aggregates[method] = {}
        for metric in ("joint_validity", "unique_valid_per_second", "valid_hamming_diversity", "feature_mean_delta"):
            numbers = [row[metric] for row in rows if row[metric] is not None]
            aggregates[method][metric] = {"mean": float(np.mean(numbers)) if numbers else None,
                                          "std": float(np.std(numbers, ddof=1)) if len(numbers) >= 2 else None,
                                          "available_seeds": len(numbers)}
        for space in ("pixel", "shape"):
            for metric in ("vendi", "reference_vendi", "mmd_squared_unbiased", "coverage_knn_closed"):
                numbers = [row["distribution_comparison"][space][metric] for row in rows
                           if row["distribution_comparison"]["status"] == "available"]
                aggregates[method][f"{space}_{metric}"] = {
                    "mean": float(np.mean(numbers)) if numbers else None,
                    "std": float(np.std(numbers, ddof=1)) if len(numbers) >= 2 else None,
                    "available_seeds": len(numbers),
                }
    write_json(output / "metrics.json", {"by_seed": reports, "across_seeds": aggregates,
                                          "note": "Seeds share a draft pool; uncertainty covers repair randomness, not independent training or draft pools."})
    np.savez_compressed(output / "samples.npz", **sample_arrays)
    return output
