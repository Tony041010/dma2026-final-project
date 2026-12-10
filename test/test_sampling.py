import numpy as np
import pytest
import torch

from block_repair.grid import Checker
from block_repair.model import MaskedTransformer, ModelConfig
from block_repair.sampling import (
    SamplingConfig, adjust_count, candidate_distribution, repair, sample_drafts, select_block,
)


def test_count_adjustment_and_ties():
    grid = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    scores = np.array([[0.2, 0.9, 0.8, 0.1]])
    assert np.array_equal(adjust_count(grid, scores, 1, np.random.default_rng(0)), [[0, 1, 0, 0]])
    assert np.array_equal(adjust_count(grid, scores, 3, np.random.default_rng(0)), [[1, 1, 1, 0]])
    for count in range(1, 5):
        assert adjust_count(grid, scores, count, np.random.default_rng(0)).sum() == count
    with pytest.raises(ValueError):
        adjust_count(grid, scores, 0, np.random.default_rng(0))


def test_enumeration_matches_hand_calculation_and_conditioning():
    grid = np.array([[1, 0]], dtype=np.uint8)
    block = np.array([0, 1])
    probabilities = np.array([[0.2, 0.8], [0.3, 0.7]])
    candidates, weights = candidate_distribution(grid, block, probabilities, 0, True, Checker())
    distribution = {tuple(x): w for x, w in zip(candidates, weights)}
    assert distribution[(1, 0)] == pytest.approx(0.24 / 0.38)
    assert distribution[(0, 1)] == pytest.approx(0.14 / 0.38)
    assert all(x.sum() == 1 for x in candidates)
    for beta in (0.0, 1.5):
        restricted, restricted_weights = candidate_distribution(grid, block, probabilities, beta, True, Checker())
        free, free_weights = candidate_distribution(grid, block, probabilities, beta, False, Checker())
        permitted = free.sum(axis=1) == 1
        assert np.array_equal(restricted, free[permitted])
        assert np.allclose(restricted_weights, free_weights[permitted] / free_weights[permitted].sum())


def test_base_sampler_complete_reproducible_and_counts_calls():
    torch.manual_seed(4)
    model = MaskedTransformer(ModelConfig(height=4, width=4, hidden=16, layers=1, heads=2, dropout=0))
    config = SamplingConfig(drafts=5, steps=4, batch_size=2, seed=42)
    grids, scores, cost = sample_drafts(model, config)
    other, other_scores, _ = sample_drafts(model, config)
    assert grids.shape == scores.shape == (5, 4, 4)
    assert np.isin(grids, (0, 1)).all()
    assert np.isfinite(scores).all() and ((scores > 0) & (scores < 1)).all()
    assert np.array_equal(grids, other) and np.array_equal(scores, other_scores)
    assert cost["forward_calls"] == 12  # Three batches, four calls each.
    assert cost["evaluated_examples"] == 20
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("method", ["independent", "weighted_free", "count_preserving", "uniform_weights", "random_blocks"])
def test_repair_invariants_stopping_and_failure(method):
    model = MaskedTransformer(ModelConfig(height=4, width=4, hidden=16, layers=1, heads=2, dropout=0))
    grid = np.zeros((4, 4), dtype=np.uint8)
    grid[0, 0] = grid[3, 3] = grid[0, 3] = 1
    scores = np.full((4, 4), 0.5)
    block = select_block(grid, 8, np.random.default_rng(5), Checker())
    assert len(block) <= 8 and len(set(block)) == len(block)
    assert np.sum(grid.reshape(-1)[block]) * 2 == len(block)
    final, report = repair(model, grid, scores, 3, method, 3, 8, 1, np.random.default_rng(5))
    assert final.sum() == 3
    assert all(step["occupied_count"] == 3 for step in report["trace"])
    assert report["success"] == Checker().valid(final, 3)
    assert report["repair_rounds"] <= 3
    expected_calls = 0 if method == "uniform_weights" else report["repair_rounds"]
    assert report["model_calls"] == expected_calls
    assert report["checker_calls"] >= report["candidate_checks"]
    unchanged, failure = repair(model, grid, scores, 3, method, 0, 8, 1, np.random.default_rng(5))
    assert np.array_equal(unchanged, grid) and not failure["success"]
    connected = np.zeros((4, 4), dtype=np.uint8)
    connected[0, :3] = 1
    _, early = repair(model, connected, scores, 3, method, 3, 8, 1, np.random.default_rng(5))
    assert early["success"] and early["model_calls"] == early["repair_rounds"] == 0
