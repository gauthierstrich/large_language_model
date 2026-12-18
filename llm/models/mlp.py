"""Position-wise feed-forward network (MLP) for Transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.models.config import GPTConfig


class MLP(nn.Module):
    """Two-layer position-wise feed-forward network with GELU activation.

    Projects `(..., d_model) -> (..., d_ff) -> (..., d_model)` with a GELU
    nonlinearity and residual dropout.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the MLP projections, activation, and dropout.

        Args:
            config: Model configuration specifying `d_model`, `d_ff`, `bias`,
                and `dropout`.
        """
        super().__init__()
        assert config.d_ff is not None

        self.up_proj = nn.Linear(
            config.d_model, config.d_ff, bias=config.bias
        )
        self.act = nn.GELU()
        self.down_proj = nn.Linear(
            config.d_ff, config.d_model, bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the position-wise MLP to the input hidden states.

        Args:
            x: Input tensor of shape `(B, T, d_model)`.

        Returns:
            Output tensor of shape `(B, T, d_model)`.
        """
        hidden = self.act(self.up_proj(x))
        return self.dropout(self.down_proj(hidden))
