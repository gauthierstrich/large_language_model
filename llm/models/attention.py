"""Multi-head causal self-attention layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled dot-product.

    Uses `F.scaled_dot_product_attention` with `is_causal=True` so PyTorch can
    dispatch to FlashAttention or Memory-Efficient Attention when available.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes query, key, value, and output projections.

        Args:
            config: Model configuration specifying dimensions, head count,
                dropout rate, and bias setting.
        """
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.query_proj = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.key_proj = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.value_proj = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.output_proj = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies causal multi-head self-attention to the input sequence.

        Args:
            x: Input hidden states of shape `(B, T, D)`.

        Returns:
            Output hidden states of shape `(B, T, D)`.
        """
        batch_size, seq_len, d_model = x.shape

        # Project and split into heads: (B, T, D) -> (B, H, T, D_h).
        query = (
            self.query_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            self.key_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.value_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Scaled dot-product attention with causal mask: (B, H, T, D_h).
        attn_out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads back to (B, T, D) and apply output projection.
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, d_model)
        )
        return self.resid_dropout(self.output_proj(merged))
