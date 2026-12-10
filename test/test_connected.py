import numpy as np
import pytest

from block_repair.connected import (
    ConnectedChain, ConnectedDataConfig, GridSpace, KernelConfig, choose_bit,
    enumerate_states, initial_state, save_connected_dataset, transition_matrix,
)
from block_repair.data import load_dataset
from block_repair.grid import components


def test_bitboard_matches_grid_connectivity_and_roundtrip():
    rng = np.random.default_rng(9)
    for height, width in ((1, 1), (3, 4), (8, 8), (16, 16)):
        space = GridSpace(height, width)
        for _ in range(30):
            grid = (rng.random((height, width)) < .5).astype(np.uint8)
            bits = space.bits(grid)
            assert np.array_equal(space.array(bits), grid)
            assert space.connected(bits) == (len(components(grid)) == 1)
            if bits:
                for _ in range(5):
                    assert bits & (1 << choose_bit(bits, rng))


@pytest.mark.parametrize("height,width,area", [(2, 3, 3), (3, 3, 4), (3, 4, 5), (2, 2, 1), (2, 2, 4)])
def test_exact_kernel_uniform_stationarity_and_irreducibility(height, width, area):
    space = GridSpace(height, width)
    states = enumerate_states(space, area)
    matrix = transition_matrix(space, states)
    assert np.allclose(matrix.sum(1), 1)
    assert np.allclose(matrix, matrix.T, atol=1e-14)
    uniform = np.ones(len(states)) / len(states)
    assert np.allclose(uniform @ matrix, uniform)
    reached = {0}
    while True:
        expanded = reached | set(np.flatnonzero(matrix[list(reached)].sum(0) > 0))
        if expanded == reached:
            break
        reached = expanded
    assert len(reached) == len(states)
    assert np.all(np.diag(matrix) >= .1)


def test_sampler_empirical_tiny_uniformity_and_initialization():
    space = GridSpace(3, 3)
    states = enumerate_states(space, 4)
    rng = np.random.default_rng(42)
    for kind in ("growth", "compact", "scan", "snake"):
        initial = initial_state(space, 4, kind, rng)
        assert initial.bit_count() == 4 and space.connected(initial)
    chain = ConnectedChain(space, states[0], rng)
    frequencies = dict.fromkeys(states, 0)
    chain.advance(2000)
    for _ in range(20000):
        frequencies[chain.step()] += 1
    probabilities = np.array(list(frequencies.values())) / 20000
    assert .5 * np.abs(probabilities - 1 / len(states)).sum() < .10


def test_connected_dataset_roundtrip_and_split_provenance(tmp_path):
    config = ConnectedDataConfig(height=4, width=4, occupied_counts=[4, 6, 8],
                                 train_per_count=4, validation_per_count=2, test_per_count=2,
                                 burnin_sweeps=4, spacing_sweeps=2)
    destination = save_connected_dataset(config, tmp_path / "connected")
    splits, manifest = load_dataset(destination)
    assert [len(x) for x in splits.values()] == [12, 6, 6]
    assert manifest["allow_repeated_samples"]
    for name, values in splits.items():
        assert set(values.sum((1, 2))) == {4, 6, 8}
        assert all(len(components(grid)) == 1 for grid in values)
        assert all(chain.startswith(name + "_") for chain in manifest["splits"][name]["chain_ids"])
    assert ConnectedDataConfig(height=8, width=8).targets == list(range(16, 33))
    assert ConnectedDataConfig().targets == list(range(64, 129))
    with pytest.raises(ValueError):
        KernelConfig(hold_probability=.9, symmetry_probability=.1)


def test_data_generation_resumes_without_changing_arrays(tmp_path):
    config = ConnectedDataConfig(height=3, width=3, occupied_counts=[3,4], train_per_count=4,
                                 validation_per_count=2,test_per_count=2,burnin_sweeps=2,spacing_sweeps=1)
    output = tmp_path / "resumed"
    save_connected_dataset(config, output, max_groups=2)
    assert not (output / "manifest.json").exists()
    save_connected_dataset(config, output, resume=True)
    direct = save_connected_dataset(config, tmp_path / "direct")
    left, _ = load_dataset(output)
    right, _ = load_dataset(direct)
    assert all(np.array_equal(left[name], right[name]) for name in left)
