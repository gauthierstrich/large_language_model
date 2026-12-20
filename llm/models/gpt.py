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

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generates new token IDs from a conditioning prompt.

        Args:
            idx: Conditioning token IDs of shape `(B, T)`.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (`> 0.0`). Lower values make
                output more deterministic; `0.0` uses greedy decoding.
            top_k: Optional top-k filtering before sampling.
            top_p: Optional nucleus (top-p) cumulative probability threshold in
                `(0.0, 1.0]`.
            repetition_penalty: Penalty factor (`>= 1.0`) applied to logits of
                tokens already present in the sequence (`1.0` disables it).
            eos_token_id: Optional token ID that stops generation early when
                all sequences in the batch emit it.

        Returns:
            Tensor of shape `(B, T + generated)` containing prompt and
            generated token IDs.
        """
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {max_new_tokens}."
            )
        if temperature < 0.0:
            raise ValueError(
                f"temperature must be non-negative, got {temperature}."
            )
        if top_p is not None and not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")
        if repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {repetition_penalty}."
            )

        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.context_length :]
                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]

                if repetition_penalty > 1.0:
                    score = torch.gather(next_logits, 1, idx_cond)
                    score = torch.where(
                        score < 0,
                        score * repetition_penalty,
                        score / repetition_penalty,
                    )
                    next_logits = next_logits.scatter(1, idx_cond, score)

                if temperature == 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled_logits = next_logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, scaled_logits.size(-1))
                        top_vals, _ = torch.topk(scaled_logits, k)
                        threshold = top_vals[:, [-1]]
                        scaled_logits = scaled_logits.masked_fill(
                            scaled_logits < threshold, float("-inf")
                        )
                    if top_p is not None and top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            scaled_logits, descending=True
                        )
                        cumulative_probs = torch.cumsum(
                            F.softmax(sorted_logits, dim=-1), dim=-1
                        )
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[:, 1:] = (
                            sorted_indices_to_remove[:, :-1].clone()
                        )
                        sorted_indices_to_remove[:, 0] = False
                        indices_to_remove = sorted_indices_to_remove.scatter(
                            1, sorted_indices, sorted_indices_to_remove
                        )
                        scaled_logits = scaled_logits.masked_fill(
                            indices_to_remove, float("-inf")
                        )
                    probs = F.softmax(scaled_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)
                if eos_token_id is not None and torch.all(
                    next_token == eos_token_id
                ):
                    break
        finally:
            if was_training:
                self.train()
        return idx
