"""GPT-style decoder-only Transformer language model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.block import TransformerBlock
from llm.models.config import GPTConfig
from llm.models.norm import RMSNorm


class GPT(nn.Module):
    """Decoder-only Transformer language model with tied embeddings."""

    def __init__(self, config: GPTConfig) -> None:
        """Initializes embeddings, Transformer blocks, and language model head.

        Args:
            config: Model hyperparameters.
        """
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.context_length, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Initialize weights before tying lm_head and token_emb.
        self.apply(self._init_weights)
        # Scale residual projections by 1 / sqrt(2 * n_layers) (GPT-2 init).
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("output_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=resid_std)

        # Tie input token embeddings and output projection weights.
        self.lm_head.weight = self.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Applies standard GPT normal initialization to linear and embeddings."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Runs a forward pass and optionally computes next-token loss.

        Args:
            idx: Token IDs of shape `(B, T)` with `T <= config.context_length`.
            targets: Optional target token IDs of shape `(B, T)` for
                cross-entropy loss computation.

        Returns:
            A tuple `(logits, loss)` where `logits` has shape
            `(B, T, vocab_size)` and `loss` is a scalar tensor if `targets` is
            provided, else `None`.

        Raises:
            ValueError: If `idx.shape[1]` exceeds `config.context_length`.
        """
        _, seq_len = idx.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds "
                f"context_length ({self.config.context_length})."
            )

        positions = torch.arange(0, seq_len, device=idx.device)
        # Shapes: token_emb (B, T, D), pos_emb (T, D) -> x (B, T, D).
        x = self.emb_dropout(self.token_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
        )
        return logits, loss
