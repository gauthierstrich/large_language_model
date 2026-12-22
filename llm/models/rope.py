"""Rotary Position Embeddings (RoPE) utilities."""

from __future__ import annotations

import torch


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputes cosine and sine frequency tables for RoPE.

    Args:
        head_dim: Dimension of each attention head (must be even).
        max_seq_len: Maximum sequence length to precompute.
        theta: Base frequency (typically 10000.0 or 500000.0).
        device: Optional target device for the tables.

    Returns:
        A tuple `(cos, sin)` of `float32` tensors each with shape
        `(max_seq_len, head_dim // 2)`.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}.")

    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
            / head_dim
        )
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embeddings to a query or key tensor.

    Args:
        x: Input tensor of shape `(B, H, T, D_h)`.
        cos: Cosine table of shape `(T, D_h // 2)`.
        sin: Sine table of shape `(T, D_h // 2)`.

    Returns:
        Rotated tensor of shape `(B, H, T, D_h)` with the same dtype as `x`.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    cos_view = (cos if cos.dtype == x.dtype else cos.to(x.dtype)).unsqueeze(0).unsqueeze(0)
    sin_view = (sin if sin.dtype == x.dtype else sin.to(x.dtype)).unsqueeze(0).unsqueeze(0)

    return torch.cat(
        (x1 * cos_view - x2 * sin_view, x2 * cos_view + x1 * sin_view),
        dim=-1,
    )
