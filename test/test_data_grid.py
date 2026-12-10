import numpy as np
import pytest

from block_repair.data import DataConfig, generate, load_dataset, save_dataset
from block_repair.grid import Checker, components, neighbors


def test_connectivity_edges_empty_and_diagonal():
    assert components(np.zeros((2, 3), dtype=np.uint8)) == []
    assert len(components(np.eye(3, dtype=np.uint8))) == 3
    assert len(components(np.array([[1, 0, 1], [0, 0, 0]]))) == 2
    assert len(components(np.array([[1, 1, 0], [0, 1, 0]]))) == 1
    assert 2 not in neighbors(2, 3)[3]  # No row wraparound.
    checker = Checker()
    assert not checker.valid(np.zeros((2, 2), dtype=np.uint8), 1)
    assert checker.penalty(np.zeros((2, 2), dtype=np.uint8)) == 1
    assert checker.calls == 2


def test_generation_is_reproducible_disjoint_and_varied(tmp_path):
    config = DataConfig(samples=100, seed=9)
    left, manifest = generate(config)
    right, other = generate(config)
    assert manifest == other
    assert all(np.array_equal(left[key], right[key]) for key in left)
    joined = np.concatenate(list(left.values()))
    assert len({x.tobytes() for x in joined}) == 100
    assert len(np.unique(joined.sum(axis=(1, 2)))) > 10
    connectivity = [len(components(x)) == 1 for x in joined]
    assert any(connectivity) and not all(connectivity)
    destination = save_dataset(config, tmp_path / "data")
    restored, _ = load_dataset(destination)
    assert all(np.array_equal(left[key], restored[key]) for key in left)
    with pytest.raises(FileExistsError):
        save_dataset(config, destination)
    with (destination / "grids.npz").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(destination)


def test_impossible_dataset_request_fails():
    with pytest.raises(ValueError, match="more unique"):
        DataConfig(height=2, width=2, samples=15)
