"""Sparse Mixture-of-Experts (MoE) feed-forward layer and Top-K router."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.models.config import GPTConfig
from llm.models.mlp import MLP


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
        logits = self.gate(x).float()
        full_probs = F.softmax(logits, dim=-1)

        top_k_probs, top_k_indices = torch.topk(
            full_probs, k=self.top_k, dim=-1
        )
        routing_weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        aux_loss = self._compute_load_balancing_loss(
            full_probs, top_k_indices
        )
        if self.router_z_loss_coef > 0.0:
            z_loss = torch.logsumexp(logits, dim=-1).square().mean()
            aux_loss = aux_loss + self.router_z_loss_coef * z_loss
        return RouterOutput(
            weights=routing_weights.to(x.dtype),
            indices=top_k_indices,
            aux_loss=aux_loss,
        )

    def _compute_load_balancing_loss(
        self,
        full_probs: torch.Tensor,
        top_k_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the Switch Transformer load-balancing auxiliary loss.

        Args:
            full_probs: Full softmax probabilities of shape
                `(B, T, n_experts)` in `float32`.
            top_k_indices: Selected expert indices of shape `(B, T, top_k)`.

        Returns:
            Scalar `float32` auxiliary loss tensor.
        """
        # P_i: mean router probability assigned to each expert across tokens.
        mean_probs = full_probs.reshape(-1, self.n_experts).mean(dim=0)

        # f_i: fraction of token-to-expert assignments routed to each expert.
        expert_mask = F.one_hot(
            top_k_indices.reshape(-1), num_classes=self.n_experts
        ).float()
        token_fraction = expert_mask.mean(dim=0)

        return self.n_experts * torch.sum(token_fraction * mean_probs)


class MoELayer(nn.Module):
    """Sparse Mixture-of-Experts layer replacing a dense feed-forward MLP.

    Dispatches each token to its Top-K experts using a single sorted token
    permutation (avoiding `E` full-tensor scans and per-expert host syncs),
    then combines expert outputs weighted by their routing probabilities.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Initializes the router and `n_experts` independent MLP experts.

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

        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.router = Router(config)
        self.experts = nn.ModuleList(
            [MLP(config) for _ in range(self.n_experts)]
        )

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

        routing = self.router(x)
        x_flat = x.reshape(num_tokens, d_model)
        weights_flat = routing.weights.reshape(-1)
        indices_flat = routing.indices.reshape(-1)

        # Group all (token, k) assignments by expert in a single sort pass.
        order = torch.argsort(indices_flat, stable=True)
        sorted_token_ids = order // self.top_k
        sorted_weights = weights_flat[order]

        # Single host sync for all expert token counts instead of E syncs.
        expert_counts = torch.bincount(
            indices_flat, minlength=self.n_experts
        ).tolist()

        output = torch.zeros_like(x_flat)
        offset = 0
        for expert, count in zip(self.experts, expert_counts, strict=True):
            if count == 0:
                continue
            end = offset + count
            token_ids = sorted_token_ids[offset:end]
            expert_weights = sorted_weights[offset:end].unsqueeze(-1)

            expert_out = expert(x_flat[token_ids])
            output.index_add_(0, token_ids, expert_out * expert_weights)
            offset = end

        return output.reshape(batch_size, seq_len, d_model), routing.aux_loss
