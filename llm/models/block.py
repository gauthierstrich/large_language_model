"""Pre-Norm Transformer decoder block with dense SwiGLU or sparse MoE FFN."""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.models.attention import CausalSelfAttention
from llm.models.config import GPTConfig
from llm.models.mlp import MLP
from llm.models.moe import MoELayer
from llm.models.norm import RMSNorm


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block with RoPE/GQA attention and MLP/MoE.

    Applies two residual sub-layers:
    `x = x + attn(norm1(x), cos, sin)` followed by `x = x + ffn(norm2(x))`.
    When `config.n_experts` is set, uses `MoELayer` and returns its auxiliary
    load-balancing loss; otherwise uses a dense SwiGLU `MLP`.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes normalization, causal attention, and FFN/MoE sub-layers.

        Args:
            config: Model configuration shared across sub-layers.
        """
        super().__init__()
        self.is_moe = config.n_experts is not None
        self.norm1 = RMSNorm(config)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config)
        self.ffn: nn.Module = MoELayer(config) if self.is_moe else MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Runs one Pre-Norm Transformer decoder block.

        Args:
            x: Input hidden states of shape `(B, T, d_model)`.
            cos: Precomputed RoPE cosine table of shape `(T, head_dim // 2)`.
            sin: Precomputed RoPE sine table of shape `(T, head_dim // 2)`.

        Returns:
            A tuple `(output, aux_loss)` where `output` has shape
            `(B, T, d_model)` and `aux_loss` is a scalar `float32` tensor for
            MoE blocks or `None` for dense blocks.
        """
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.is_moe:
            ffn_out, aux_loss = self.ffn(self.norm2(x))
            return x + ffn_out, aux_loss
        return x + self.ffn(self.norm2(x)), None
