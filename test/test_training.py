from dataclasses import replace

import numpy as np
import pytest
import torch

from block_repair.data import DataConfig, save_dataset
from block_repair.model import MASK, MaskedTransformer, ModelConfig
from block_repair.training import TrainConfig, corrupt, load_checkpoint, masked_loss, train
from block_repair.utils import seed_everything


def test_corruption_time_endpoints_and_loss_reduction():
    clean = torch.tensor([[0, 1, 0], [1, 0, 1]])
    tokens, mask = corrupt(clean, torch.tensor([0.0, 1.0]), torch.Generator().manual_seed(0))
    assert (tokens[0] == MASK).all() and torch.equal(tokens[1], clean[1])
    logits = torch.zeros(2, 3, 2, requires_grad=True)
    loss = masked_loss(logits, clean, mask)
    assert loss.item() == pytest.approx(3 * np.log(2) / 2)
    loss.backward()
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0
    no_mask_loss = masked_loss(logits, clean, torch.zeros_like(mask))
    assert no_mask_loss.item() == 0 and torch.isfinite(no_mask_loss)


def test_training_updates_reload_and_resume(tmp_path):
    dataset = save_dataset(DataConfig(height=4, width=4, samples=30, seed=8), tmp_path / "data")
    model_config = ModelConfig(height=4, width=4, hidden=16, layers=1, heads=2, dropout=0.1)
    train_config = TrainConfig(steps=2, batch_size=4, validation_interval=1, seed=8)
    seed_everything(8)
    before = MaskedTransformer(model_config)
    train(dataset, tmp_path / "first", model_config, train_config)
    model, checkpoint = load_checkpoint(tmp_path / "first/last.pt")
    assert checkpoint["step"] == 2
    assert any(not torch.equal(value, before.state_dict()[key]) for key, value in model.state_dict().items())
    restored, _ = load_checkpoint(tmp_path / "first/last.pt")
    tokens, time = torch.full((2, 16), MASK), torch.tensor([0.2, 0.8])
    with torch.no_grad():
        assert torch.equal(model(tokens, time), restored(tokens, time))
    # Extending two updates to four must match an uninterrupted four-update run.
    extended = replace(train_config, steps=4)
    train(dataset, tmp_path / "resumed", model_config, extended, resume=tmp_path / "first/last.pt")
    train(dataset, tmp_path / "continuous", model_config, extended)
    resumed, _ = load_checkpoint(tmp_path / "resumed/last.pt")
    continuous, _ = load_checkpoint(tmp_path / "continuous/last.pt")
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, continuous.state_dict()[key]), key
