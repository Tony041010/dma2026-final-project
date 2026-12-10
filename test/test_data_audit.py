import numpy as np
import pytest

from block_repair.data_audit import (
    articulation_metrics, coverage_probes, describe, hole_count, hole_sizes, nearest_training_shapes, translation_symmetry_key,
)
from block_repair.grid import components


def test_holes_use_complementary_background_adjacency():
    ring = np.ones((3, 3), dtype=np.uint8)
    ring[1, 1] = 0
    assert hole_count(ring) == 1
    assert hole_sizes(ring) == [1]
    ring[0, 0] = 0  # Diagonal escape is open under background 8-connectivity.
    assert hole_count(ring) == 0
    assert hole_count(np.zeros((4, 4), dtype=np.uint8)) == 0
    assert hole_count(np.ones((4, 4), dtype=np.uint8)) == 0


def test_tarjan_metrics_match_brute_force_deletion():
    rng = np.random.default_rng(42)
    checked = 0
    for _ in range(300):
        grid = (rng.random((4, 4)) < .65).astype(np.uint8)
        if len(components(grid)) != 1 or grid.sum() < 3:
            continue
        cuts, worst = 0, 0.0
        for index in np.flatnonzero(grid):
            changed = grid.copy()
            changed.reshape(-1)[index] = 0
            groups = components(changed)
            if len(groups) > 1:
                cuts += 1
                remaining = int(changed.sum())
                worst = max(worst, (remaining - max(map(len, groups))) / remaining)
        actual_count, actual_worst = articulation_metrics(grid)
        assert actual_count == cuts
        assert actual_worst == pytest.approx(worst)
        checked += 1
    assert checked > 50


def test_shape_identity_removes_translation_and_d4():
    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[1:4, 1] = 1
    grid[3, 2] = 1
    shifted = np.zeros_like(grid)
    shifted[3:6, 4] = 1
    shifted[5, 5] = 1
    assert translation_symmetry_key(grid) == translation_symmetry_key(np.rot90(shifted))
    shifted[3, 5] = 1
    assert translation_symmetry_key(grid) != translation_symmetry_key(shifted)


def test_nearest_matches_same_count_and_rotations():
    grid = np.zeros((4, 4), dtype=np.uint8)
    grid[:3, 0] = 1
    grid[2, 1] = 1
    other = np.eye(4, dtype=np.uint8)
    wrong_count = np.ones_like(grid)
    results = nearest_training_shapes(np.stack([other, grid, wrong_count]), np.rot90(grid)[None])
    assert results[0]["training_index"] == 1
    assert results[0]["changed_cells"] == 0
    assert results[0]["occupied_relocation_fraction"] == 0


def test_coverage_probes_are_valid_and_distinct():
    probes = coverage_probes()
    assert len(probes) == 4
    for grid in probes.values():
        assert grid.sum() == 96 and len(components(grid)) == 1
    assert hole_sizes(probes["large_hole_ring"]) == [48]
    assert hole_sizes(probes["thin_serpentine"]) == []


def test_single_occupied_cell_descriptors():
    grid = np.zeros((4, 4), dtype=np.uint8)
    grid[1, 1] = 1
    result = describe(grid)
    assert result["connected"] and result["holes"] == 0
    assert result["articulation_cells"] == 0
    assert result["covariance_aspect_ratio"] == 1
