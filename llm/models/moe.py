"""Sparse Mixture-of-Experts (MoE) feed-forward layer and Top-K router."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig


class RouterOutput(NamedTuple):
    """Structured output returned by `Router.forward`.

    Attributes:
        weights: Normalized Top-K routing probabilities of shape
            `(B, T, top_k)` cast to the input dtype.
        indices: Selected expert indices of shape `(B, T, top_k)` with dtype
            `torch.long`.
        aux_loss: Scalar load-balancing auxiliary loss (Switch Transformer
            formulation) in `float32`.
    """

    weights: torch.Tensor
    indices: torch.Tensor
    aux_loss: torch.Tensor


class Router(nn.Module):
    """Top-K gating router with Switch Transformer load-balancing loss.

    Projects token hidden states to per-expert logits, selects the Top-K
    experts per token, renormalizes their probabilities, and computes the
    auxiliary load-balancing loss:

        L_aux = E * sum_i (f_i * P_i)

    where `f_i` is the fraction of tokens dispatched to expert `i` and `P_i`
    is the mean routing probability assigned to expert `i`.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the linear gating projection.

        Args:
            config: Model configuration with `n_experts` and `top_k` set.

        Raises:
            ValueError: If `config.n_experts` or `config.top_k` is `None`.
        """
        super().__init__()
        if config.n_experts is None or config.top_k is None:
            raise ValueError(
                "Router requires both config.n_experts and config.top_k "
                "to be set."
            )

        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.router_z_loss_coef = config.router_z_loss_coef
        self.gate = nn.Linear(config.d_model, config.n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> RouterOutput:
        """Routes each token to its Top-K experts and computes `aux_loss`.

        Softmax and auxiliary loss are computed in `float32` for numerical
        stability under mixed-precision training.

        Args:
            x: Input hidden states of shape `(B, T, d_model)`.

        Returns:
            A `RouterOutput` containing `(weights, indices, aux_loss)`.
        """
        routing, _ = self.forward_with_counts(x)
        return routing

    def forward_with_counts(
        self, x: torch.Tensor
    ) -> tuple[RouterOutput, torch.Tensor]:
        """Routes tokens and also returns per-expert token counts to avoid double bincount."""
        logits = self.gate(x).float()
        full_probs = F.softmax(logits, dim=-1)

        top_k_probs, top_k_indices = torch.topk(
            full_probs, k=self.top_k, dim=-1
        )
        routing_weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        flat_indices = top_k_indices.reshape(-1)
        counts = torch.bincount(flat_indices, minlength=self.n_experts)
        aux_loss = self._compute_load_balancing_loss(
            full_probs, top_k_indices, counts=counts
        )
        if self.router_z_loss_coef > 0.0:
            z_loss = torch.logsumexp(logits, dim=-1).square().mean()
            aux_loss = aux_loss + self.router_z_loss_coef * z_loss
        return (
            RouterOutput(
                weights=routing_weights.to(x.dtype),
                indices=top_k_indices,
                aux_loss=aux_loss,
            ),
            counts,
        )

    def _compute_load_balancing_loss(
        self,
        full_probs: torch.Tensor,
        top_k_indices: torch.Tensor,
        counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes the Switch Transformer load-balancing auxiliary loss.

        Args:
            full_probs: Full softmax probabilities of shape
                `(B, T, n_experts)` in `float32`.
            top_k_indices: Selected expert indices of shape `(B, T, top_k)`.
            counts: Optional precomputed `torch.bincount` of `top_k_indices`.

        Returns:
            Scalar `float32` auxiliary loss tensor.
        """
        # P_i: mean router probability assigned to each expert across tokens.
        mean_probs = full_probs.reshape(-1, self.n_experts).mean(dim=0)

        # f_i: fraction of token-to-expert assignments routed to each expert.
        flat_indices = top_k_indices.reshape(-1)
        if counts is None:
            counts = torch.bincount(flat_indices, minlength=self.n_experts)
        token_fraction = counts.float() / flat_indices.numel()

        return self.n_experts * torch.sum(token_fraction * mean_probs)


class MoELayer(nn.Module):
    """Sparse Mixture-of-Experts layer replacing a dense feed-forward MLP.

    Stores all expert weights in contiguous 3D tensors (`w_gate_up` and
    `w_down`) with fused SwiGLU gate/up projections. On CUDA with bf16/fp16
    and PyTorch >= 2.6, dispatches all experts in two `torch._grouped_mm`
    calls with zero CPU-GPU synchronization and full `torch.compile` support.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the router and 3D batched expert weight tensors.

        Args:
            config: Model configuration with `n_experts` and `top_k` set.

        Raises:
            ValueError: If `config.n_experts` or `config.top_k` is `None`.
        """
        super().__init__()
        if config.n_experts is None or config.top_k is None:
            raise ValueError(
                "MoELayer requires both config.n_experts and config.top_k "
                "to be set."
            )
        assert config.d_ff is not None

        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.router = Router(config)
        self.dropout = nn.Dropout(config.dropout)

        # Contiguous 3D expert weights with fused gate+up projection:
        # w_gate_up: (E, d_model, 2 * d_ff), w_down: (E, d_ff, d_model).
        self.w_gate_up = nn.Parameter(
            torch.empty(self.n_experts, self.d_model, 2 * self.d_ff)
        )
        self.w_down = nn.Parameter(
            torch.empty(self.n_experts, self.d_ff, self.d_model)
        )
        nn.init.normal_(self.w_gate_up, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down, mean=0.0, std=0.02)

    @staticmethod
    def _grouped_mm_dtype(x: torch.Tensor) -> torch.dtype | None:
        """Returns the target dtype for `torch._grouped_mm`, or None if unsupported."""
        if not x.is_cuda or not hasattr(torch, "_grouped_mm"):
            return None
        if x.dtype in (torch.bfloat16, torch.float16):
            return x.dtype
        if torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            if ac_dtype in (torch.bfloat16, torch.float16):
                return ac_dtype
        return None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Applies sparse Top-K Mixture-of-Experts routing and computation.

        Args:
            x: Input hidden states of shape `(B, T, d_model)`.

        Returns:
            A tuple `(output, aux_loss)` where:
                - `output` has shape `(B, T, d_model)` and matches `x.dtype`.
                - `aux_loss` is the scalar `float32` load-balancing loss.
        """
        batch_size, seq_len, d_model = x.shape
        num_tokens = batch_size * seq_len

        routing, counts = self.router.forward_with_counts(x)
        x_flat = x.reshape(num_tokens, d_model)
        weights_flat = routing.weights.reshape(-1)
        indices_flat = routing.indices.reshape(-1)

        # Group all (token, k) assignments by expert in a single sort pass.
        # Within-expert order does not affect the per-token MLP or index_add_.
        order = torch.argsort(indices_flat, stable=False)
        sorted_token_ids = order // self.top_k
        sorted_weights = weights_flat[order].unsqueeze(-1)
        sorted_x = x_flat[sorted_token_ids]

        mm_dtype = self._grouped_mm_dtype(sorted_x)
        if mm_dtype is not None:
            # Zero host-sync GPU grouped GEMM path (full torch.compile support).
            offs = counts.cumsum(0, dtype=torch.int32)
            sorted_x_mm = sorted_x.to(mm_dtype)
            gate_up = torch._grouped_mm(
                sorted_x_mm, self.w_gate_up.to(mm_dtype), offs=offs
            )
            gate, up = gate_up.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
            expert_out = self.dropout(
                torch._grouped_mm(
                    hidden, self.w_down.to(mm_dtype), offs=offs
                )
            )
            output = torch.zeros(
                x_flat.shape, device=x_flat.device, dtype=expert_out.dtype
            )
            output.index_add_(
                0, sorted_token_ids, expert_out * sorted_weights.to(mm_dtype)
            )
            return output.to(x.dtype).reshape(batch_size, seq_len, d_model), routing.aux_loss

        # Portable fallback for CPU, MPS, or float32 using fused 3D weights.
        expert_counts = counts.tolist()
        output = torch.zeros_like(x_flat)
        offset = 0
        w_gate_up = self.w_gate_up.to(sorted_x.dtype)
        w_down = self.w_down.to(sorted_x.dtype)
        for expert_idx, count in enumerate(expert_counts):
            if count == 0:
                continue
            end = offset + count
            token_ids = sorted_token_ids[offset:end]
            gate, up = (sorted_x[offset:end] @ w_gate_up[expert_idx]).chunk(
                2, dim=-1
            )
            hidden = F.silu(gate) * up
            expert_out = self.dropout(hidden @ w_down[expert_idx])
            output.index_add_(
                0, token_ids, expert_out * sorted_weights[offset:end]
            )
            offset = end

        return output.reshape(batch_size, seq_len, d_model), routing.aux_loss
