"""Grouped-Query causal self-attention layer with RoPE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig
from llm.models.rope import apply_rotary_emb


class CausalSelfAttention(nn.Module):
    """Grouped-Query causal self-attention with RoPE and FlashAttention (SDPA).

    Supports both standard Multi-Head Attention (`n_kv_heads == n_heads`) and
    Grouped-Query Attention (`n_kv_heads < n_heads`) via PyTorch's native
    `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=...)`.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes query, key, value, and output projections.

        Args:
            config: Model configuration specifying dimensions, head counts,
                dropout rate, and bias setting.
        """
        super().__init__()
        assert config.n_kv_heads is not None
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.query_proj = nn.Linear(
            config.d_model, self.n_heads * self.head_dim, bias=config.bias
        )
        self.key_proj = nn.Linear(
            config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
        )
        self.value_proj = nn.Linear(
            config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
        )
        self.output_proj = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Applies causal grouped-query self-attention with RoPE.

        Args:
            x: Input hidden states of shape `(B, T, D)`.
            cos: Precomputed RoPE cosine table of shape `(T, head_dim // 2)`.
            sin: Precomputed RoPE sine table of shape `(T, head_dim // 2)`.

        Returns:
            Output hidden states of shape `(B, T, D)`.
        """
        batch_size, seq_len, d_model = x.shape

        # Project and split into heads:
        # query: (B, n_heads, T, D_h), key/value: (B, n_kv_heads, T, D_h).
        query = (
            self.query_proj(x)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            self.key_proj(x)
            .view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.value_proj(x)
            .view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Apply Rotary Position Embeddings to Q and K.
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)

        # Scaled dot-product attention with causal mask and native GQA.
        attn_out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )

        # Merge heads back to (B, T, D) and apply output projection.
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, d_model)
        )
        return self.resid_dropout(self.output_proj(merged))
