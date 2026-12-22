"""Root Mean Square Layer Normalization (RMSNorm)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization using PyTorch's fused `F.rms_norm`."""

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the learnable scale parameter.

        Args:
            config: Model configuration specifying `d_model` and `norm_eps`.
        """
        super().__init__()
        self.d_model = config.d_model
        self.eps = config.norm_eps
        self.weight = nn.Parameter(torch.ones(config.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalizes the last dimension of `x`.

        Args:
            x: Input tensor of shape `(..., d_model)`.

        Returns:
            Normalized tensor with the same shape and dtype as `x`.
        """
        return F.rms_norm(
            x, (self.d_model,), self.weight.to(x.dtype), self.eps
        )
