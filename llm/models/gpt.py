"""Modern GPT / MoE decoder-only Transformer language model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from llm.models.block import TransformerBlock
from llm.models.config import GPTConfig
from llm.models.norm import RMSNorm
from llm.models.rope import precompute_rope_freqs


class GPT(nn.Module):
    """Decoder-only Transformer language model with RoPE, GQA, SwiGLU, and MoE."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, config: GPTConfig) -> None:
        """Initializes embeddings, RoPE buffers, Transformer blocks, and LM head.

        Args:
            config: Model hyperparameters.
        """
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.context_length,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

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
            if name.endswith(("output_proj.weight", "down_proj.weight", "w_down")):
                nn.init.normal_(param, mean=0.0, std=resid_std)

        # Tie input token embeddings and output projection weights.
        self.lm_head.weight = self.token_emb.weight
        self.gradient_checkpointing = False

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Applies standard GPT normal initialization to linear and embeddings."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> tuple[int, int]:
        """Returns `(total_params, active_params_per_token)`.

        For dense models, both counts are equal. For MoE models, `active`
        counts shared parameters plus only `top_k` out of `n_experts` per layer.
        """
        total = sum(p.numel() for p in self.parameters())
        if self.config.n_experts is None or self.config.top_k is None:
            return total, total

        inactive_experts = self.config.n_experts - self.config.top_k
        moe_layer = self.blocks[0].ffn
        expert_params_per_layer = (
            moe_layer.w_gate_up.numel() + moe_layer.w_down.numel()  # type: ignore[union-attr]
        ) // self.config.n_experts
        inactive_total = (
            self.config.n_layers * inactive_experts * expert_params_per_layer
        )
        return total, total - inactive_total

    def _chunked_cross_entropy(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """Computes LM head projection + cross-entropy in token chunks to save VRAM."""
        x_flat = x.reshape(-1, x.size(-1))
        targets_flat = targets.reshape(-1)
        n_tokens = x_flat.size(0)

        total_loss = x_flat.new_zeros((), dtype=torch.float32)
        valid_tokens = targets_flat.new_zeros(())
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            chunk_targets = targets_flat[start:end]
            chunk_logits = self.lm_head(x_flat[start:end])
            total_loss = total_loss + F.cross_entropy(
                chunk_logits, chunk_targets, ignore_index=-100, reduction="sum"
            )
            valid_tokens = valid_tokens + (chunk_targets != -100).sum()

        return total_loss / valid_tokens.clamp(min=1)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_logits: bool = True,
        cross_entropy_chunk_size: int = 1024,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Runs a forward pass and optionally computes next-token + MoE aux loss.

        Args:
            idx: Token IDs of shape `(B, T)` with `T <= config.context_length`.
            targets: Optional target token IDs of shape `(B, T)` for
                cross-entropy loss computation.
            return_logits: When `False` and `targets` is provided, computes
                chunked cross-entropy without materializing full `(B, T, V)`
                logits, returning `(None, loss)`.
            cross_entropy_chunk_size: Number of tokens per chunk when
                `return_logits=False`.

        Returns:
            A tuple `(logits, loss)` where `logits` has shape
            `(B, T, vocab_size)` (or `None` when `return_logits=False`) and
            `loss` is a scalar tensor if `targets` is provided, else `None`.

        Raises:
            ValueError: If `idx.shape[1]` exceeds `config.context_length`.
        """
        _, seq_len = idx.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds "
                f"context_length ({self.config.context_length})."
            )

        x = self.emb_dropout(self.token_emb(idx))
        cos = self.rope_cos[:seq_len].to(x.dtype)
        sin = self.rope_sin[:seq_len].to(x.dtype)

        aux_losses: list[torch.Tensor] = []
        use_ckpt = self.gradient_checkpointing and self.training
        for block in self.blocks:
            if use_ckpt:
                x, aux_loss = checkpoint(
                    block, x, cos, sin, use_reentrant=False
                )
            else:
                x, aux_loss = block(x, cos, sin)
            if aux_loss is not None:
                aux_losses.append(aux_loss)

        x = self.final_norm(x)

        if targets is None:
            return self.lm_head(x), None

        if return_logits:
            logits: torch.Tensor | None = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        else:
            logits = None
            loss = self._chunked_cross_entropy(
                x, targets, cross_entropy_chunk_size
            )

        if aux_losses and self.config.aux_loss_coef > 0.0:
            mean_aux_loss = torch.stack(aux_losses).mean()
            loss = loss + self.config.aux_loss_coef * mean_aux_loss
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
