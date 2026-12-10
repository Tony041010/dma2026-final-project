"""Synthetic layouts with controlled occupancy, morphology, and split identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path

import numpy as np

from .grid import components, neighbors, validate_grids
from .utils import fingerprint, metadata, new_run, write_json


@dataclass
class DataConfig:
    height: int = 8
    width: int = 8
    samples: int = 10000
    seed: int = 0
    rectangle_probability: float = 0.5
    max_rectangles: int = 4
    max_blob_seeds: int = 4
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    max_attempts_factor: int = 100
    generator: str = "legacy"
    occupancy_fractions: list[float] | None = None
    families: list[str] | None = None
    symmetry_unique: bool = False

    def __post_init__(self) -> None:
        if self.height < 2 or self.width < 2 or self.samples < 10:
            raise ValueError("Use H,W >= 2 and at least 10 examples")
        if self.samples > 2 ** (self.height * self.width) - 2:
            raise ValueError("Requested more unique nonempty/nonfull layouts than exist")
        if not 0 <= self.rectangle_probability <= 1:
            raise ValueError("rectangle_probability must be in [0,1]")
        if min(self.max_rectangles, self.max_blob_seeds, self.max_attempts_factor) < 1:
            raise ValueError("Generator limits must be positive")
        if not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1
                and self.train_fraction + self.validation_fraction < 1):
            raise ValueError("Split fractions must leave nonempty train/validation/test splits")
        if self.generator not in ("legacy", "diverse"):
            raise ValueError("generator must be legacy or diverse")
        if self.generator == "diverse":
            if self.occupancy_fractions is None:
                self.occupancy_fractions = [0.25, 0.375, 0.5]
            if self.families is None:
                self.families = ["growth", "walk", "field"]
            if (not self.occupancy_fractions or
                    any(not 0 < value < 1 for value in self.occupancy_fractions)):
                raise ValueError("Occupancy fractions must be in (0,1)")
            counts = self.target_counts
            if len(set(counts)) != len(counts) or min(counts) < 1 or max(counts) >= self.height * self.width:
                raise ValueError("Occupancy fractions must round to distinct nonempty/nonfull counts")
            if (not self.families or len(set(self.families)) != len(self.families)
                    or any(name not in ("growth", "walk", "field") for name in self.families)):
                raise ValueError("Choose distinct families from growth, walk, field")
            capacity = sum(comb(self.height * self.width, count) for count in counts)
            if self.samples > capacity:
                raise ValueError("Requested more unique layouts than the selected occupied counts allow")

    @property
    def target_counts(self) -> list[int]:
        return [round(fraction * self.height * self.width) for fraction in (self.occupancy_fractions or [])]


def symmetry_key(grid: np.ndarray) -> bytes:
    """Canonical D4 identity on squares; shape-preserving flips on rectangles."""
    variants = [grid, np.flipud(grid), np.fliplr(grid), np.flip(grid)]
    if grid.shape[0] == grid.shape[1]:
        rotated = np.rot90(grid)
        variants.extend([rotated, np.flipud(rotated), np.fliplr(rotated), np.flip(rotated)])
    return min(value.tobytes() for value in variants)


def correlated_field(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Varied smooth fields using reflected boundaries, never wrapped grid edges."""
    values = rng.normal(size=shape)
    # Vary smoothness and anisotropy per sample; correlation scales grow with H,W.
    passes = int(rng.integers(1, max(3, min(shape) // 2)))
    vertical, horizontal = rng.uniform(0.3, 1.0, 2)
    for _ in range(passes):
        padded = np.pad(values, 1, mode="reflect")
        values = (values + vertical * (padded[:-2, 1:-1] + padded[2:, 1:-1])
                  + horizontal * (padded[1:-1, :-2] + padded[1:-1, 2:])) / (1 + 2 * vertical + 2 * horizontal)
    return (values - values.mean()) / max(float(values.std()), 1e-8)


def diverse_layout(config: DataConfig, rng: np.random.Generator, family: str, target: int) -> np.ndarray:
    """Generate an exact-count shape; no connectivity-based acceptance filter."""
    shape = (config.height, config.width)
    length = config.height * config.width
    adjacency = neighbors(*shape)
    field = correlated_field(shape, rng).reshape(-1)
    grid = np.zeros(length, dtype=np.uint8)
    if family == "field":
        # Top-k selection fixes area without deleting isolated cells afterward.
        grid[np.argsort(field, kind="stable")[-target:]] = 1
    elif family == "growth":
        occupied = {int(rng.integers(length))}
        frontier = set(adjacency[next(iter(occupied))])
        attraction = float(rng.uniform(0.0, 2.5))
        compactness = float(rng.uniform(-1.0, 1.5))
        while len(occupied) < target:
            candidates = np.array(sorted(frontier), dtype=np.int64)
            adjacent_counts = np.array([sum(n in occupied for n in adjacency[i]) for i in candidates])
            scores = attraction * field[candidates] + compactness * adjacent_counts
            weights = np.exp(scores - scores.max())
            chosen = int(rng.choice(candidates, p=weights / weights.sum()))
            occupied.add(chosen)
            frontier.remove(chosen)
            frontier.update(n for n in adjacency[chosen] if n not in occupied)
        grid[list(occupied)] = 1
    elif family == "walk":
        # Persistent self-avoiding growth, restarting from an existing frontier
        # when trapped. Every restart attaches to the existing connected region.
        current = int(rng.integers(length))
        occupied = {current}
        frontier = set(adjacency[current])
        heading = None
        persistence = float(rng.uniform(0.0, 3.0))
        attraction = float(rng.uniform(0.0, 1.0))
        while len(occupied) < target:
            candidates = [i for i in adjacency[current] if i not in occupied]
            if not candidates:
                candidates = sorted(frontier)
                heading = None
            scores = np.array([attraction * field[i] +
                               (persistence if heading is not None and
                                (i // config.width - current // config.width,
                                 i % config.width - current % config.width) == heading else 0)
                               for i in candidates])
            weights = np.exp(scores - scores.max())
            chosen = int(rng.choice(candidates, p=weights / weights.sum()))
            heading = (chosen // config.width - current // config.width,
                       chosen % config.width - current % config.width)
            occupied.add(chosen)
            frontier.discard(chosen)
            frontier.update(n for n in adjacency[chosen] if n not in occupied)
            current = chosen
        grid[list(occupied)] = 1
    else:
        raise ValueError(f"Unknown family: {family}")
    grid = grid.reshape(shape)
    # Random orientation removes an arbitrary directional convention. Identity
    # checks still group all rotated/reflected copies when symmetry_unique=True.
    if shape[0] == shape[1]:
        grid = np.rot90(grid, int(rng.integers(4)))
    if rng.random() < 0.5:
        grid = np.fliplr(grid)
    return np.ascontiguousarray(grid)


def rectangle_layout(config: DataConfig, rng: np.random.Generator) -> np.ndarray:
    grid = np.zeros((config.height, config.width), dtype=np.uint8)
    for _ in range(int(rng.integers(1, config.max_rectangles + 1))):
        row, col = int(rng.integers(config.height)), int(rng.integers(config.width))
        height = int(rng.integers(1, config.height - row + 1))
        width = int(rng.integers(1, config.width - col + 1))
        grid[row:row + height, col:col + width] = 1
    return grid


def blob_layout(config: DataConfig, rng: np.random.Generator) -> np.ndarray:
    length = config.height * config.width
    target = int(rng.integers(1, length))
    seed_count = int(rng.integers(1, min(config.max_blob_seeds, target) + 1))
    occupied = set(rng.choice(length, seed_count, replace=False).tolist())
    adjacency = neighbors(config.height, config.width)
    while len(occupied) < target:
        frontier = sorted({n for i in occupied for n in adjacency[i]} - occupied)
        occupied.add(int(rng.choice(frontier)))
    grid = np.zeros(length, dtype=np.uint8)
    grid[list(occupied)] = 1
    return grid.reshape(config.height, config.width)


def generate(config: DataConfig) -> tuple[dict[str, np.ndarray], dict]:
    rng = np.random.default_rng(config.seed)
    seen: set[bytes] = set()
    layouts = []
    labels = []
    buckets = []
    if config.generator == "diverse":
        combinations = [(family, count) for family in config.families for count in config.target_counts]
        while len(buckets) < config.samples:
            buckets.extend(combinations[i] for i in rng.permutation(len(combinations)))
        buckets = buckets[:config.samples]
    attempts = 0
    while len(layouts) < config.samples:
        attempts += 1
        if attempts > config.samples * config.max_attempts_factor:
            raise ValueError("Unique generation exhausted its retry budget; reduce samples or broaden generators")
        if config.generator == "diverse":
            family, target = buckets[len(layouts)]
            grid = diverse_layout(config, rng, family, target)
        else:
            generator = rectangle_layout if rng.random() < config.rectangle_probability else blob_layout
            family = "rectangles" if generator is rectangle_layout else "blobs"
            grid = generator(config, rng)
        key = symmetry_key(grid) if config.symmetry_unique else grid.tobytes()
        if grid.sum() in (0, grid.size) or key in seen:
            continue
        seen.add(key)
        layouts.append(grid)
        labels.append(family)
    # Stratify diverse data by morphology and count. Splits remain independent
    # shape identities; tiny buckets can lack a held-out example and are reported.
    if config.generator == "diverse":
        partitions = [[], [], []]
        targets = np.array([int(config.samples * config.train_fraction),
                            int(config.samples * config.validation_fraction), 0])
        targets[2] = config.samples - targets[:2].sum()
        fractions = np.array([config.train_fraction, config.validation_fraction,
                              1 - config.train_fraction - config.validation_fraction])
        groups = []
        allocations = []
        remainders = []
        for group_index in rng.permutation(len(combinations)):
            family, target = combinations[group_index]
            indices = [i for i, (name, grid) in enumerate(zip(labels, layouts))
                       if name == family and int(grid.sum()) == target]
            indices = rng.permutation(indices)
            ideal = len(indices) * fractions
            groups.append(indices)
            allocations.append(np.floor(ideal).astype(int))
            remainders.append(ideal - allocations[-1])
        deficits = targets - np.sum(allocations, axis=0)
        for indices, allocation, remainder in zip(groups, allocations, remainders):
            while allocation.sum() < len(indices):
                eligible = np.where(deficits > 0, remainder, -np.inf)
                split = int(np.argmax(eligible))
                allocation[split] += 1
                deficits[split] -= 1
                remainder[split] -= 1
            first, second = allocation[0], allocation[:2].sum()
            for partition, values in zip(partitions, np.split(indices, [first, second])):
                partition.extend(values.tolist())
        order = np.concatenate([rng.permutation(values) for values in partitions]).astype(np.int64)
        n_train, n_validation = len(partitions[0]), len(partitions[1])
    else:
        order = rng.permutation(config.samples)
        n_train = int(config.samples * config.train_fraction)
        n_validation = int(config.samples * config.validation_fraction)
    grids = np.stack(layouts)[order]
    family_labels = np.array(labels)[order]
    if min(n_train, n_validation, config.samples - n_train - n_validation) < 1:
        raise ValueError("Fractions round to an empty split; increase samples")
    splits = dict(zip(
        ("train", "validation", "test"),
        np.split(grids, [n_train, n_train + n_validation]),
    ))
    summaries = {}
    split_labels = np.split(family_labels, [n_train, n_train + n_validation])
    for (name, values), names in zip(splits.items(), split_labels):
        counts, frequencies = np.unique(values.sum(axis=(1, 2)), return_counts=True)
        summaries[name] = {
            "size": len(values),
            "hashes": [hashlib.sha256(x.tobytes()).hexdigest() for x in values],
            "count_histogram": {str(int(k)): int(v) for k, v in zip(counts, frequencies)},
            "connected_fraction": float(np.mean([len(components(x)) == 1 for x in values])),
            "families": names.tolist(),
            "family_histogram": {str(key): int(count) for key, count in zip(*np.unique(names, return_counts=True))},
        }
    return splits, {
        "format_version": 2,
        "config": asdict(config), "attempts": attempts,
        "retries": attempts - config.samples, "split_overlap": 0,
        "excluded_empty_and_full": True, "splits": summaries,
        "identity_policy": "rotations_and_reflections" if config.symmetry_unique else "exact_grid",
    }


def save_dataset(config: DataConfig, output: str | Path) -> Path:
    splits, manifest = generate(config)
    output = new_run(output)
    np.savez_compressed(output / "grids.npz", **splits)
    manifest["arrays_sha256"] = fingerprint(output / "grids.npz")
    write_json(output / "manifest.json", manifest)
    write_json(output / "metadata.json", metadata({"data": asdict(config)}))
    return output


def load_dataset(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if fingerprint(path / "grids.npz") != manifest["arrays_sha256"]:
        raise ValueError("Dataset array checksum does not match manifest")
    with np.load(path / "grids.npz", allow_pickle=False) as values:
        splits = {name: values[name] for name in ("train", "validation", "test")}
    expected_shape = (manifest["config"]["height"], manifest["config"]["width"])
    all_keys = set()
    for name, values in splits.items():
        validate_grids(values)
        if values.shape[1:] != expected_shape:
            raise ValueError("Dataset dimensions do not match manifest")
        hashes = [hashlib.sha256(x.astype(np.uint8).tobytes()).hexdigest() for x in values]
        if hashes != manifest["splits"][name]["hashes"]:
            raise ValueError("Split hashes do not match manifest")
        if not manifest.get("allow_repeated_samples", False) and (any(key in all_keys for key in hashes) or len(set(hashes)) != len(hashes)):
            raise ValueError("Duplicate layouts across or within dataset splits")
        all_keys.update(hashes)
    if manifest.get("identity_policy") == "rotations_and_reflections":
        identities = [symmetry_key(grid) for values in splits.values() for grid in values]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate symmetry identities across or within dataset splits")
    return splits, manifest
