"""Position-wise SwiGLU feed-forward network (MLP) for Transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig


class MLP(nn.Module):
    """Gated position-wise feed-forward network with SwiGLU activation.

    Computes `dropout(down_proj(SiLU(gate_proj(x)) * up_proj(x)))`.
    Used both as the dense FFN and as each expert inside `MoELayer`.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the SwiGLU projections and residual dropout.

        Args:
            config: Model configuration specifying `d_model`, `d_ff`, `bias`,
                and `dropout`.
        """
        super().__init__()
        assert config.d_ff is not None

        self.gate_up_proj = nn.Linear(
            config.d_model, 2 * config.d_ff, bias=config.bias
        )
        self.down_proj = nn.Linear(
            config.d_ff, config.d_model, bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the SwiGLU feed-forward network to the input hidden states.

        Args:
            x: Input tensor of shape `(..., d_model)`.

        Returns:
            Output tensor of shape `(..., d_model)`.
        """
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        return self.dropout(self.down_proj(hidden))
