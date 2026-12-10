"""Exact four-neighbor grid checks. No model or training dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=32)
def neighbors(height: int, width: int) -> tuple[tuple[int, ...], ...]:
    result = []
    for row in range(height):
        for col in range(width):
            result.append(tuple(
                r * width + c
                for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
                if 0 <= r < height and 0 <= c < width
            ))
    return tuple(result)


def validate_grids(grids: np.ndarray) -> None:
    if grids.ndim != 3 or min(grids.shape) < 1:
        raise ValueError("Expected nonempty binary grids with shape [N, H, W]")
    if not np.isin(grids, [0, 1]).all():
        raise ValueError("Grids must contain only 0 and 1")


def components(grid: np.ndarray) -> list[list[int]]:
    """Return connected occupied components as flattened row-major indices."""
    if grid.ndim != 2:
        raise ValueError("Expected a two-dimensional grid")
    adjacency = neighbors(*grid.shape)
    flat = grid.reshape(-1)
    unseen = set(np.flatnonzero(flat).tolist())
    result = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        group, stack = [], [start]
        while stack:
            index = stack.pop()
            group.append(index)
            for nxt in adjacency[index]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
        result.append(group)
    return result


@dataclass
class Checker:
    """Count every component traversal used during selection and repair."""

    calls: int = 0

    def groups(self, grid: np.ndarray) -> list[list[int]]:
        self.calls += 1
        return components(grid)

    def penalty(self, grid: np.ndarray) -> int:
        count = len(self.groups(grid))
        return count - 1 if count else 1

    def valid(self, grid: np.ndarray, target: int) -> bool:
        connected = len(self.groups(grid)) == 1
        return int(grid.sum()) == target and connected
