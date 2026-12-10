"""Fixed-box MCMC targeting uniform connected grids of a specified area.

Motivated by fixed-size polyomino sampling (Coupier, Gheysens & Wicker,
https://doi.org/10.1007/s11009-025-10236-9). This is a different proposal on
PLACED finite-box grids, not an implementation of their translation-quotient chain.

Remove a uniformly selected occupied cell, obtaining R. Choose uniformly from
empty cells adjacent to R; accept iff the resulting grid is connected. Forward
and reverse moves share R, so both probabilities are 1/(m * |boundary(R)|).
No degree correction is needed for this specific symmetric proposal. Removing
an articulation cell is allowed: only the completed proposal must be connected.
Lazy holds and symmetric rotations/reflections/translations preserve the target.
Stationarity is not a finite-time mixing guarantee.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import ceil, floor
from pathlib import Path

import numpy as np

from .utils import fingerprint, metadata, new_run, write_json

BYTE_POSITIONS = tuple(tuple(i for i in range(8) if byte & (1 << i)) for byte in range(256))


class GridSpace:
    """Bitboard operations for a bounded grid, with no wraparound adjacency."""

    def __init__(self, height: int, width: int):
        if min(height, width) < 1:
            raise ValueError("Grid dimensions must be positive")
        self.height, self.width = height, width
        self.length = height * width
        self.full = (1 << self.length) - 1
        self.first = sum(1 << (row * width) for row in range(height))
        self.last = self.first << (width - 1)

    def neighbors(self, bits: int) -> int:
        return (((bits & ~self.last) << 1) | ((bits & ~self.first) >> 1)
                | (bits << self.width) | (bits >> self.width)) & self.full

    def connected(self, bits: int) -> bool:
        if not bits:
            return False
        reached = frontier = bits & -bits
        while frontier:
            frontier = self.neighbors(frontier) & bits & ~reached
            reached |= frontier
        return reached == bits

    def array(self, bits: int) -> np.ndarray:
        values = np.unpackbits(np.frombuffer(bits.to_bytes((self.length + 7) // 8, "little"), dtype=np.uint8), bitorder="little")
        return values[:self.length].reshape(self.height, self.width).copy()

    def bits(self, grid: np.ndarray) -> int:
        if grid.shape != (self.height, self.width) or not np.isin(grid, (0, 1)).all():
            raise ValueError("Expected a binary grid with the configured dimensions")
        return int.from_bytes(np.packbits(grid.reshape(-1), bitorder="little").tobytes(), "little")

    def transform(self, bits: int, rotation: int, reflect: bool) -> int:
        grid = np.rot90(self.array(bits), rotation)
        if reflect:
            grid = np.fliplr(grid)
        return self.bits(grid)

    def translate(self, bits: int, direction: int) -> int:
        if direction == 0:
            return bits if bits & self.first else bits >> 1
        if direction == 1:
            return bits if bits & self.last else bits << 1
        if direction == 2:
            return bits if bits & ((1 << self.width) - 1) else bits >> self.width
        if direction == 3:
            return bits if bits >> (self.length - self.width) else bits << self.width
        raise ValueError("Translation direction must be in 0..3")


def choose_bit(bits: int, rng: np.random.Generator) -> int:
    """Uniform set-bit index, using population-count bisection rather than a list."""
    if not bits:
        raise ValueError("Cannot choose from an empty bit set")
    rank = int(rng.integers(bits.bit_count()))
    offset = 0
    shift = 1 << max(0, (bits.bit_length() - 1).bit_length() - 1)
    while shift >= 8:
        lower = bits & ((1 << shift) - 1)
        count = lower.bit_count()
        if rank < count:
            bits = lower
        else:
            bits >>= shift
            rank -= count
            offset += shift
        shift //= 2
    return offset + BYTE_POSITIONS[bits][rank]


@dataclass
class KernelConfig:
    hold_probability: float = 0.1
    symmetry_probability: float = 0.05
    translation_probability: float = 0.05

    def __post_init__(self) -> None:
        values = (self.hold_probability, self.symmetry_probability, self.translation_probability)
        if any(not np.isfinite(v) or v < 0 for v in values) or sum(values) >= 1:
            raise ValueError("Kernel probabilities must be nonnegative and leave positive swap probability")


class ConnectedChain:
    def __init__(self, space: GridSpace, initial: int, rng: np.random.Generator,
                 config: KernelConfig | None = None):
        if initial & ~space.full or not space.connected(initial):
            raise ValueError("Initial state must be a nonempty connected in-box grid")
        self.space, self.state, self.rng = space, initial, rng
        self.area = initial.bit_count()
        self.config = config or KernelConfig()
        self.counts = {"steps": 0, "swap_proposals": 0, "swap_accepted": 0,
                       "swap_changed": 0, "symmetry_proposals": 0, "translation_proposals": 0}

    def step(self) -> int:
        cfg, space, rng = self.config, self.space, self.rng
        self.counts["steps"] += 1
        kind = rng.random()
        if kind < cfg.hold_probability:
            return self.state
        if kind < cfg.hold_probability + cfg.symmetry_probability:
            self.counts["symmetry_proposals"] += 1
            rotation = int(rng.integers(4)) if space.height == space.width else 2 * int(rng.integers(2))
            self.state = space.transform(self.state, rotation, bool(rng.integers(2)))
            return self.state
        if kind < cfg.hold_probability + cfg.symmetry_probability + cfg.translation_probability:
            self.counts["translation_proposals"] += 1
            self.state = space.translate(self.state, int(rng.integers(4)))
            return self.state
        self.counts["swap_proposals"] += 1
        removed = choose_bit(self.state, rng)
        remainder = self.state ^ (1 << removed)
        boundary = space.neighbors(remainder) & ~remainder if remainder else space.full
        added = choose_bit(boundary, rng)
        proposed = remainder | (1 << added)
        if space.connected(proposed):
            self.counts["swap_accepted"] += 1
            self.counts["swap_changed"] += proposed != self.state
            self.state = proposed
        return self.state

    def advance(self, steps: int) -> None:
        for _ in range(steps):
            self.step()


def initial_state(space: GridSpace, area: int, kind: str, rng: np.random.Generator) -> int:
    if not 1 <= area <= space.length:
        raise ValueError("Occupied count is outside the grid")
    if kind == "scan":
        return (1 << area) - 1
    if kind == "growth":
        bits = 1 << int(rng.integers(space.length))
        while bits.bit_count() < area:
            boundary = space.neighbors(bits) & ~bits
            bits |= 1 << choose_bit(boundary, rng)
        return bits
    if kind == "compact":
        # Expand by Manhattan distance from a random seed, with randomized ties.
        row, col = int(rng.integers(space.height)), int(rng.integers(space.width))
        indices = rng.permutation(space.length)
        distances = np.abs(indices // space.width - row) + np.abs(indices % space.width - col)
        order = indices[np.argsort(distances, kind="stable")[:area]]
        return sum(1 << int(i) for i in order)
    if kind == "snake":
        # Alternate occupied rows and connector cells, followed by attached fill.
        order = []
        for row in range(0, space.height, 2):
            columns = range(space.width) if (row // 2) % 2 == 0 else range(space.width - 1, -1, -1)
            order.extend(row * space.width + col for col in columns)
            if row + 1 < space.height:
                col = space.width - 1 if (row // 2) % 2 == 0 else 0
                order.append((row + 1) * space.width + col)
        bits = sum(1 << i for i in order[:area])
        while bits.bit_count() < area:
            bits |= 1 << choose_bit(space.neighbors(bits) & ~bits, rng)
        return bits
    raise ValueError(f"Unknown initialization: {kind}")


def enumerate_states(space: GridSpace, area: int) -> list[int]:
    if space.length > 20:
        raise ValueError("Exact enumeration is restricted to tiny validation grids")
    return [bits for indices in combinations(range(space.length), area)
            if space.connected(bits := sum(1 << index for index in indices))]


def transition_matrix(space: GridSpace, states: list[int], config: KernelConfig | None = None) -> np.ndarray:
    """Enumerate the implemented kernel for exact tiny-grid detailed-balance checks."""
    cfg = config or KernelConfig()
    positions = {state: index for index, state in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    swap_probability = 1 - cfg.hold_probability - cfg.symmetry_probability - cfg.translation_probability
    rotations = range(4) if space.height == space.width else (0, 2)
    for index, state in enumerate(states):
        matrix[index, index] += cfg.hold_probability
        for rotation in rotations:
            for reflect in (False, True):
                nxt = space.transform(state, rotation, reflect)
                matrix[index, positions[nxt]] += cfg.symmetry_probability / (len(rotations) * 2)
        for direction in range(4):
            matrix[index, positions[space.translate(state, direction)]] += cfg.translation_probability / 4
        occupied = [i for i in range(space.length) if state & (1 << i)]
        for removed in occupied:
            remainder = state ^ (1 << removed)
            boundary = space.neighbors(remainder) & ~remainder if remainder else space.full
            added = [i for i in range(space.length) if boundary & (1 << i)]
            probability = swap_probability / (len(occupied) * len(added))
            for cell in added:
                proposed = remainder | (1 << cell)
                target = proposed if space.connected(proposed) else state
                matrix[index, positions[target]] += probability
    return matrix


@dataclass
class ConnectedDataConfig:
    height: int = 16
    width: int = 16
    seed: int = 100
    occupied_counts: list[int] | None = None
    min_fraction: float = 0.25
    max_fraction: float = 0.5
    train_per_count: int = 64
    validation_per_count: int = 32
    test_per_count: int = 32
    chains_per_split: int = 2
    burnin_sweeps: int = 256
    spacing_sweeps: int = 8

    def __post_init__(self) -> None:
        if min(self.height, self.width, self.train_per_count, self.validation_per_count,
               self.test_per_count, self.chains_per_split, self.spacing_sweeps) < 1 or self.burnin_sweeps < 0:
            raise ValueError("Dimensions/counts/spacing must be positive; burn-in must be nonnegative")
        if self.seed < 0 or not 0 < self.min_fraction <= self.max_fraction <= 1:
            raise ValueError("Invalid seed or occupied-fraction range")
        counts = self.targets
        if not counts or len(set(counts)) != len(counts) or min(counts) < 1 or max(counts) > self.height * self.width:
            raise ValueError("Occupied counts must be distinct and inside the grid")

    @property
    def targets(self) -> list[int]:
        length = self.height * self.width
        return list(self.occupied_counts) if self.occupied_counts is not None else list(range(ceil(length * self.min_fraction), floor(length * self.max_fraction) + 1))


def save_connected_dataset(config: ConnectedDataConfig, output: str | Path,
                           resume: bool = False, max_groups: int | None = None) -> Path:
    """Independent chain seeds by split/count; retain repeats to preserve sample weights.

    Seeds and finite schedules are recorded. Samples target uniform valid placed
    grids, but are approximate MCMC draws. No morphology or D4 deduplication is
    applied. Exact overlap is reported rather than silently conditioning it away.
    """
    import hashlib
    import json
    from .grid import components

    output = Path(output)
    settings = asdict(config)
    if max_groups is not None and max_groups < 1:
        raise ValueError("max_groups must be positive")
    if resume:
        recorded = json.loads((output / "generation.json").read_text())
        if recorded["config"] != settings:
            raise ValueError("Resume config does not match generation checkpoint")
        if (output / "manifest.json").exists():
            raise ValueError("Dataset is already complete; use its existing artifacts")
    else:
        output = new_run(output)
        write_json(output / "generation.json", {"config": settings, "status": "in_progress"})
    parts = output / "parts"
    parts.mkdir(exist_ok=True)
    space = GridSpace(config.height, config.width)
    arrays, manifests, chains = {}, {}, []
    names = ("train", "validation", "test")
    counts_per_split = (config.train_per_count, config.validation_per_count, config.test_per_count)
    completed_this_call = 0
    for split_index, (name, draws) in enumerate(zip(names, counts_per_split)):
        grids, chain_ids = [], []
        for area in config.targets:
            part = parts / f"{name}_m{area}"
            if part.with_suffix(".npz").exists() and part.with_suffix(".json").exists():
                with np.load(part.with_suffix(".npz"), allow_pickle=False) as saved:
                    grids.extend(saved["grids"])
                    chain_ids.extend(saved["chain_ids"].tolist())
                chains.extend(json.loads(part.with_suffix(".json").read_text()))
                continue
            if max_groups is not None and completed_this_call >= max_groups:
                print(f"Generation checkpoint saved; resume {output} with --resume-data", flush=True)
                return output
            group_grids, group_ids, group_chains = [], [], []
            for chain_index in range(config.chains_per_split):
                count = draws // config.chains_per_split + (chain_index < draws % config.chains_per_split)
                if not count:
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([config.seed, split_index, area, chain_index]))
                kind = ("growth", "compact", "snake", "scan")[chain_index % 4]
                chain = ConnectedChain(space, initial_state(space, area, kind, rng), rng)
                chain.advance(config.burnin_sweeps * area)
                identifier = f"{name}_m{area}_chain{chain_index}"
                for _ in range(count):
                    chain.advance(config.spacing_sweeps * area)
                    group_grids.append(space.array(chain.state))
                    group_ids.append(identifier)
                group_chains.append({"id": identifier, "initialization": kind, "draws": count, **chain.counts})
            temporary = part.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, grids=np.stack(group_grids), chain_ids=np.array(group_ids))
            temporary.replace(part.with_suffix(".npz"))
            temporary_json = part.with_suffix(".json.tmp")
            write_json(temporary_json, group_chains)
            temporary_json.replace(part.with_suffix(".json"))
            grids.extend(group_grids)
            chain_ids.extend(group_ids)
            chains.extend(group_chains)
            completed_this_call += 1
            print(f"Generated {name}: m={area}, {draws} draws", flush=True)
        permutation = np.random.default_rng(np.random.SeedSequence([config.seed, split_index, 9999])).permutation(len(grids))
        values = np.stack(grids)[permutation]
        hashes = [hashlib.sha256(grid.tobytes()).hexdigest() for grid in values]
        arrays[name] = values
        manifests[name] = {
            "size": len(values), "hashes": hashes, "families": ["connected_mcmc"] * len(values),
            "chain_ids": np.array(chain_ids)[permutation].tolist(),
            "count_histogram": {str(area): draws for area in config.targets},
            "connected_fraction": float(np.mean([len(components(grid)) == 1 for grid in values])),
            "unique_samples": len(set(hashes)),
        }
    sets = {name: set(manifests[name]["hashes"]) for name in names}
    overlaps = {f"{names[i]}_{names[j]}": len(sets[names[i]] & sets[names[j]]) for i in range(3) for j in range(i + 1, 3)}
    np.savez_compressed(output / "grids.npz", **arrays)
    manifest = {
        "format_version": 3, "config": asdict(config), "splits": manifests,
        "arrays_sha256": fingerprint(output / "grids.npz"), "identity_policy": "placed_grids_with_replacement",
        "allow_repeated_samples": True, "split_overlap": overlaps,
        "target": "For each m: uniform over finite-box placed binary grids with exactly m occupied cells and 4-connectivity",
        "sampling_status": "Approximate MCMC draws; finite schedules do not certify uniformity",
        "kernel": asdict(KernelConfig()), "chains": chains,
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "metadata.json", metadata({"connected_data": asdict(config)}))
    write_json(output / "generation.json", {"config": settings, "status": "complete"})
    return output
