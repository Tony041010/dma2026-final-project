"""Base DFM reveal sampling and inference-time block-repair variants."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import torch

from .grid import Checker, neighbors, validate_grids
from .model import MASK, MaskedTransformer
from .utils import synchronize

METHODS = ("raw", "count_only", "independent", "weighted_free", "count_preserving", "uniform_weights", "random_blocks")


@dataclass
class SamplingConfig:
    drafts: int = 128
    steps: int = 32
    batch_size: int = 64
    seed: int = 0
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if min(self.drafts, self.steps, self.batch_size) < 1:
            raise ValueError("Sampling counts must be positive")
        if not 0 < self.epsilon < 0.5:
            raise ValueError("epsilon must be in (0,0.5)")


def normalized_probabilities(logits: torch.Tensor, epsilon: float) -> np.ndarray:
    probabilities = logits.float().softmax(-1).cpu().numpy().astype(np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probabilities")
    probabilities = np.maximum(probabilities, epsilon)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


@torch.inference_mode()
def sample_drafts(model: MaskedTransformer, config: SamplingConfig) -> tuple[np.ndarray, np.ndarray, dict]:
    """Finite-step linear mask-path sampling; one batched model call per step."""
    model.eval()
    device = next(model.parameters()).device
    rng = np.random.default_rng(config.seed)
    height, width = model.config.height, model.config.width
    length = height * width
    all_grids, all_scores, per_layout_seconds = [], [], []
    forward_calls = 0
    synchronize(device)
    start = perf_counter()
    for first in range(0, config.drafts, config.batch_size):
        batch = min(config.batch_size, config.drafts - first)
        synchronize(device)
        batch_start = perf_counter()
        tokens = np.full((batch, length), MASK, dtype=np.int64)
        scores = np.full((batch, length), np.nan)
        for step in range(config.steps):
            time = torch.full((batch,), step / config.steps, device=device)
            logits = model(torch.as_tensor(tokens, device=device), time)
            probabilities = normalized_probabilities(logits, config.epsilon)
            reveal = (tokens == MASK) & (rng.random(tokens.shape) < 1 / (config.steps - step))
            sampled = (rng.random(tokens.shape) < probabilities[..., 1]).astype(np.int64)
            tokens[reveal] = sampled[reveal]
            scores[reveal] = probabilities[..., 1][reveal]
            forward_calls += 1
        synchronize(device)
        per_layout_seconds.extend([(perf_counter() - batch_start) / batch] * batch)
        if (tokens == MASK).any() or not np.isfinite(scores).all():
            raise RuntimeError("Base generation left an unassigned position")
        all_grids.append(tokens.reshape(batch, height, width).astype(np.uint8))
        all_scores.append(scores.reshape(batch, height, width))
    synchronize(device)
    return np.concatenate(all_grids), np.concatenate(all_scores), {
        "wall_seconds": perf_counter() - start,
        "per_layout_seconds": per_layout_seconds,
        "forward_calls": forward_calls,
        "evaluated_examples": config.drafts * config.steps,
        "steps_per_layout": config.steps,
        "batch_size": config.batch_size,
    }


def adjust_count(grid: np.ndarray, scores: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    if not 1 <= target <= grid.size:
        raise ValueError("Target occupied count must be between 1 and grid size")
    if scores.shape != grid.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite draft scores with the grid shape")
    result = grid.copy()
    flat, confidence = result.reshape(-1), scores.reshape(-1)
    delta = int(flat.sum()) - target
    if delta:
        indices = rng.permutation(np.flatnonzero(flat == (1 if delta > 0 else 0)))
        ranking = confidence[indices] if delta > 0 else -confidence[indices]
        selected = indices[np.argsort(ranking, kind="stable")[:abs(delta)]]
        flat[selected] = 0 if delta > 0 else 1
    return result


def select_block(grid: np.ndarray, maximum: int, rng: np.random.Generator, checker: Checker) -> np.ndarray:
    """Shortest-path empty cells paired with donor cells; seeded tie breaks."""
    groups = checker.groups(grid)
    if len(groups) < 2:
        return np.array([], dtype=np.int64)
    smallest = min(map(len, groups))
    choices = [g for g in groups if len(g) == smallest]
    source = choices[int(rng.integers(len(choices)))]
    source_set = set(source)
    flat = grid.reshape(-1)
    parents = {int(i): None for i in source}
    queue = deque(rng.permutation(source).tolist())
    adjacency = neighbors(*grid.shape)
    endpoint = None
    while queue and endpoint is None:
        current = queue.popleft()
        for nxt in rng.permutation(adjacency[current]).tolist():
            if nxt in parents:
                continue
            parents[nxt] = current
            if flat[nxt] and nxt not in source_set:
                endpoint = nxt
                break
            queue.append(nxt)
    if endpoint is None:
        raise RuntimeError("Grid path search failed")
    path = []
    current = endpoint
    while current is not None:
        path.append(current)
        current = parents[current]
    additions = [i for i in reversed(path) if flat[i] == 0]
    count = min(maximum // 2, len(additions), int(flat.sum()))
    donors = rng.permutation(np.flatnonzero(flat)).tolist()
    penalties = []
    for index in donors:
        candidate = grid.copy()
        candidate.reshape(-1)[index] = 0
        penalties.append(checker.penalty(candidate))
    donor_order = np.argsort(penalties, kind="stable")[:count]
    selected_donors = [donors[i] for i in donor_order]
    return np.array(sorted(additions[:count] + selected_donors), dtype=np.int64)


def candidate_distribution(
    grid: np.ndarray, block: np.ndarray, probabilities: np.ndarray,
    beta: float, preserve_count: bool, checker: Checker,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact normalized local weights, not the model's exact joint conditional."""
    assignments = np.array(list(product((0, 1), repeat=len(block))), dtype=np.uint8)
    if preserve_count:
        assignments = assignments[assignments.sum(axis=1) == grid.reshape(-1)[block].sum()]
    log_weights = np.log(probabilities[np.arange(len(block))[None], assignments]).sum(axis=1)
    for index, values in enumerate(assignments):
        candidate = grid.copy()
        candidate.reshape(-1)[block] = values
        log_weights[index] -= beta * checker.penalty(candidate)
    weights = np.exp(log_weights - log_weights.max())
    return assignments, weights / weights.sum()


@torch.inference_mode()
def repair(
    model: MaskedTransformer, initial: np.ndarray, draft_scores: np.ndarray,
    target: int, method: str, rounds: int, block_size: int, beta: float,
    rng: np.random.Generator, epsilon: float = 1e-8,
) -> tuple[np.ndarray, dict]:
    if method not in METHODS or method == "raw":
        raise ValueError("repair expects a repair method or count_only")
    validate_grids(initial[None])
    if initial.shape != (model.config.height, model.config.width):
        raise ValueError("Repair grid dimensions do not match model")
    if int(initial.sum()) != target:
        raise ValueError("Repair must start from a count-adjusted grid")
    if rounds < 0 or not 2 <= block_size <= min(12, initial.size):
        raise ValueError("Use rounds >= 0 and block_size between 2 and min(12,L)")
    if not np.isfinite(beta) or beta < 0 or not 0 < epsilon < 0.5:
        raise ValueError("Use finite beta >= 0 and epsilon in (0,0.5)")
    model.eval()
    device = next(model.parameters()).device
    checker = Checker()
    grid = initial.copy()
    trace = []
    calls, candidates, changes = 0, 0, 0
    synchronize(device)
    start = perf_counter()
    success = checker.valid(grid, target)
    limit = 0 if method == "count_only" else rounds
    for round_index in range(limit):
        if success:
            break
        block = select_block(grid, block_size, rng, checker)
        if method == "random_blocks":
            block = np.sort(rng.choice(grid.size, len(block), replace=False))
        tokens = grid.reshape(-1).astype(np.int64).copy()
        tokens[block] = MASK
        if method == "uniform_weights":
            probabilities = np.full((len(block), 2), 0.5)
        else:
            time = torch.tensor([1 - len(block) / grid.size], device=device)
            logits = model(torch.as_tensor(tokens[None], device=device), time)
            probabilities = normalized_probabilities(logits, epsilon)[0, block]
            calls += 1
        if method == "independent":
            values = (rng.random(len(block)) < probabilities[:, 1]).astype(np.uint8)
        else:
            assignments, weights = candidate_distribution(
                grid, block, probabilities, beta, method != "weighted_free", checker,
            )
            candidates += len(assignments)
            values = assignments[int(rng.choice(len(assignments), p=weights))]
        replacement = grid.copy()
        replacement.reshape(-1)[block] = values
        delta_penalty = None
        count_changes = 0
        if method in ("independent", "weighted_free"):
            before = checker.penalty(replacement)
            updated = adjust_count(replacement, draft_scores, target, rng)
            delta_penalty = checker.penalty(updated) - before
            count_changes = int(np.count_nonzero(updated != replacement))
        else:
            updated = replacement
        changes += int(np.count_nonzero(replacement != grid)) + count_changes
        if int(updated.sum()) != target:
            raise RuntimeError("Occupied-count invariant was violated")
        grid = updated
        success = checker.valid(grid, target)
        trace.append({
            "round": round_index + 1, "block": block.tolist(),
            "occupied_count": int(grid.sum()), "success": success,
            "count_correction_changes": count_changes,
            "count_correction_penalty_delta": delta_penalty,
        })
    synchronize(device)
    return grid, {
        "success": success, "repair_rounds": len(trace),
        "model_calls": calls, "checker_calls": checker.calls,
        "candidate_checks": candidates, "changed_cells": changes,
        "wall_seconds": perf_counter() - start, "trace": trace,
    }
