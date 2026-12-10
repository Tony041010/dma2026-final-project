import numpy as np
import pytest

from block_repair.data import DataConfig, diverse_layout, generate, symmetry_key
from block_repair.diagnostics import corrupt_connected, dataset_statistics, local_potential
from block_repair.grid import components


@pytest.mark.parametrize("size", [8, 16])
def test_diverse_generation_balances_area_family_and_symmetry(size):
    config = DataConfig(height=size, width=size, samples=180, seed=27,
                        generator="diverse", symmetry_unique=True)
    splits, manifest = generate(config)
    other, other_manifest = generate(config)
    assert manifest == other_manifest
    assert all(np.array_equal(splits[name], other[name]) for name in splits)
    all_grids = np.concatenate(list(splits.values()))
    counts, frequencies = np.unique(all_grids.sum((1, 2)), return_counts=True)
    assert counts.tolist() == [size * size // 4, 3 * size * size // 8, size * size // 2]
    assert frequencies.tolist() == [60, 60, 60]
    assert len({symmetry_key(grid) for grid in all_grids}) == 180
    for name, grids in splits.items():
        labels = np.array(manifest["splits"][name]["families"])
        assert set(labels) == {"growth", "walk", "field"}
        assert set(grids.sum((1, 2))) == set(counts)
        assert all(len(components(grid)) == 1 for grid in grids[labels != "field"])
    # Actual field connectivity is measured, not forced by rejecting valid grids.
    assert any(len(components(grid)) > 1 for grid in all_grids)
    small, _ = generate(DataConfig(height=size, width=size, samples=100, seed=27,
                                   generator="diverse", symmetry_unique=True))
    assert [len(values) for values in small.values()] == [80, 10, 10]


def test_symmetry_key_and_generator_validation():
    grid = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=np.uint8)
    assert symmetry_key(grid) == symmetry_key(np.fliplr(np.rot90(grid)))
    with pytest.raises(ValueError, match="distinct"):
        DataConfig(generator="diverse", occupancy_fractions=[0.25, 0.25])
    with pytest.raises(ValueError, match="families"):
        DataConfig(generator="diverse", families=["unknown"])
    rectangular = DataConfig(height=4, width=6, generator="diverse")
    for family in ("growth", "walk", "field"):
        result = diverse_layout(rectangular, np.random.default_rng(3), family, 8)
        assert result.shape == (4, 6) and result.sum() == 8


def test_controlled_corruption_preserves_count_and_local_capacity():
    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[2:6, 2:6] = 1
    for swaps in (1, 4):
        damaged = corrupt_connected(grid, swaps, np.random.default_rng(10))
        assert damaged is not None
        assert damaged.sum() == grid.sum()
        assert len(components(damaged)) == swaps + 1
        assert np.count_nonzero(damaged != grid) == 2 * swaps
        small = local_potential(damaged, 8, np.random.default_rng(4))
        large = local_potential(damaged, 12, np.random.default_rng(4))
        assert large["best_component_reduction"] >= small["best_component_reduction"]
    assert grid.sum() == 16 and len(components(grid)) == 1
    assert corrupt_connected(np.ones((4, 4), dtype=np.uint8), 1, np.random.default_rng(0)) is None


def test_statistics_keep_density_and_shape_diversity_separate():
    left = np.zeros((4, 4), dtype=np.uint8)
    left[:, 0] = 1
    right = np.fliplr(left)
    report = dataset_statistics(np.stack([left, right]))
    assert report["pairwise_hamming"] == 0.5
    assert report["unique_fraction"] == 1
    assert report["symmetry_unique_fraction"] == 0.5
    assert report["connected_fraction"] == 1
    assert report["density_min"] == report["density_max"] == 0.25
