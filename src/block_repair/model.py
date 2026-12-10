"""A masked denoiser for the mask-source discrete flow-matching path."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

MASK = 2


@dataclass
class ModelConfig:
    height: int = 8
    width: int = 8
    hidden: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if min(self.height, self.width, self.hidden, self.layers, self.heads) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.hidden % self.heads:
            raise ValueError("Hidden width must be divisible by attention heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")


class MaskedTransformer(nn.Module):
    """Input [N,H*W] tokens and [N] generation times; output [N,H*W,2]."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(3, config.hidden)
        self.rows = nn.Embedding(config.height, config.hidden)
        self.cols = nn.Embedding(config.width, config.hidden)
        self.time = nn.Sequential(nn.Linear(1, config.hidden), nn.SiLU(), nn.Linear(config.hidden, config.hidden))
        layer = nn.TransformerEncoderLayer(
            config.hidden, config.heads, dim_feedforward=4 * config.hidden,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(config.hidden), nn.Linear(config.hidden, 2))
        indices = torch.arange(config.height * config.width)
        self.register_buffer("row_indices", indices // config.width)
        self.register_buffer("col_indices", indices % config.width)

    def forward(self, tokens: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] != self.config.height * self.config.width:
            raise ValueError("Token shape does not match the configured grid")
        if time.shape != (len(tokens),):
            raise ValueError("Expected one generation time per example")
        hidden = (self.tokens(tokens) + self.rows(self.row_indices)[None]
                  + self.cols(self.col_indices)[None] + self.time(time[:, None])[:, None])
        return self.head(self.encoder(hidden))
