"""Pre-Norm Transformer decoder block."""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.models.attention import CausalSelfAttention
from llm.models.config import GPTConfig
from llm.models.mlp import MLP
from llm.models.norm import RMSNorm


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block with causal attention and MLP.

    Applies two residual sub-layers:
    `x = x + attn(norm1(x))` followed by `x = x + mlp(norm2(x))`.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes normalization, causal attention, and MLP sub-layers.

        Args:
            config: Model configuration shared across sub-layers.
        """
        super().__init__()
        self.norm1 = RMSNorm(config)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs one Pre-Norm Transformer decoder block.

        Args:
            x: Input hidden states of shape `(B, T, d_model)`.

        Returns:
            Output hidden states of shape `(B, T, d_model)`.
        """
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
