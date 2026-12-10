import numpy as np
import pytest

from block_repair.diversity import Calibration, compare_sets, hamming_diversity, mmd_unbiased, shape_vectors, vendi


def fixtures():
    grids = []
    for row in range(3):
        for col in range(3):
            grid = np.zeros((4, 4), dtype=np.uint8)
            grid[row:row+2, col:col+2] = 1
            grids.append(grid)
    return np.stack(grids)


def test_vendi_extremes_and_mmd_constant_distributions():
    assert vendi(np.ones((8, 8))) == pytest.approx(1)
    assert vendi(np.eye(8)) == pytest.approx(8)
    assert mmd_unbiased(np.ones((4, 4)), np.ones((4, 4)), np.ones((4, 4))) == 0
    assert mmd_unbiased(np.ones((4, 4)), np.ones((4, 4)), np.zeros((4, 4))) == 2
    with pytest.raises(ValueError, match="positive semidefinite"):
        vendi(np.array([[1, 2], [2, 1]]))


def test_metrics_detect_repetition_and_separate_placement_from_shape():
    grids = fixtures()
    calibration = Calibration.fit(grids)
    repeated = np.repeat(grids[:1], 9, axis=0)
    scores = compare_sets(grids, grids, calibration, sample_size=9)
    collapsed = compare_sets(repeated, grids, calibration, sample_size=9)
    assert collapsed["pixel"]["vendi"] == pytest.approx(1)
    assert scores["pixel"]["vendi"] > collapsed["pixel"]["vendi"]
    assert scores["shape"]["vendi"] == pytest.approx(1)  # Translated copies of one square.
    assert collapsed["hamming_diversity"] == 0
    assert scores["hamming_diversity"] > 0
    assert scores["unique_fraction"] == 1 and collapsed["unique_fraction"] == pytest.approx(1/9)
    assert compare_sets(grids[:1], grids, calibration, 9)["status"] == "insufficient_valid_samples_or_reference"
    assert hamming_diversity(grids[:1]) is None
    assert np.allclose(shape_vectors(grids), shape_vectors(grids[:1]))
    assert scores["pixel"]["reference_vendi"] == collapsed["pixel"]["reference_vendi"]


def test_mmd_distance_and_count_guards():
    grids = fixtures()
    calibration = Calibration.fit(grids)
    altered = grids.copy()
    altered[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="occupied count"):
        compare_sets(altered, grids, calibration, sample_size=9)
