"""Root Mean Square Layer Normalization (RMSNorm)."""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.models.config import GPTConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Normalizes activations by their root mean square in `float32` for numerical
    stability, applies a learnable per-feature scale, and casts back to the
    original input dtype.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the learnable scale parameter.

        Args:
            config: Model configuration specifying `d_model` and `norm_eps`.
        """
        super().__init__()
        self.eps = config.norm_eps
        self.weight = nn.Parameter(torch.ones(config.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalizes the last dimension of `x`.

        Args:
            x: Input tensor of shape `(..., d_model)`.

        Returns:
            Normalized tensor with the same shape and dtype as `x`.
        """
        input_dtype = x.dtype
        # Upcast to float32 to prevent overflow/underflow in mixed precision.
        x_fp32 = x.to(torch.float32)
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(mean_square + self.eps)
        return (x_normed * self.weight).to(input_dtype)
