"""Unit tests for the sparse Mixture-of-Experts (MoE) layer and router."""

from __future__ import annotations

import unittest

import torch

from llm.models import GPTConfig
from llm.models import MoELayer
from llm.models import Router


class MoETest(unittest.TestCase):
    """Tests for MoE routing, shapes, gradients, aux loss, and edge cases."""

    def setUp(self) -> None:
        """Initializes a deterministic MoE layer for each test."""
        torch.manual_seed(0)
        self.config = GPTConfig(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_experts=4,
            top_k=2,
            dropout=0.0,
        )
        self.moe = MoELayer(self.config)

    def test_config_validation(self) -> None:
        """Verifies invalid MoE configurations raise ValueError."""
        with self.assertRaises(ValueError):
            GPTConfig(n_experts=0, top_k=1)
        with self.assertRaises(ValueError):
            GPTConfig(n_experts=4, top_k=None)
        with self.assertRaises(ValueError):
            GPTConfig(n_experts=4, top_k=5)
        with self.assertRaises(ValueError):
            GPTConfig(n_experts=None, top_k=2)

        dense_config = GPTConfig(d_model=32, n_heads=4)
        with self.assertRaises(ValueError):
            Router(dense_config)
        with self.assertRaises(ValueError):
            MoELayer(dense_config)

    def test_router_weights_sum_to_one(self) -> None:
        """Verifies Top-K routing weights are normalized and aux_loss > 0."""
        x = torch.randn(2, 10, self.config.d_model)
        routing = self.moe.router(x)
        self.assertEqual(routing.weights.shape, (2, 10, self.config.top_k))
        self.assertEqual(routing.indices.shape, (2, 10, self.config.top_k))
        torch.testing.assert_close(
            routing.weights.sum(dim=-1),
            torch.ones(2, 10),
        )
        self.assertEqual(routing.aux_loss.ndim, 0)
        self.assertGreater(routing.aux_loss.item(), 0.0)

    def test_output_shape_and_non_contiguous_input(self) -> None:
        """Verifies MoELayer handles non-contiguous inputs and keeps shape."""
        x = torch.randn(10, 2, self.config.d_model).transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        y, aux_loss = self.moe(x)
        self.assertEqual(y.shape, (2, 10, self.config.d_model))
        self.assertEqual(aux_loss.ndim, 0)

    def test_gradients_flow_to_router_and_experts(self) -> None:
        """Verifies backward pass propagates gradients to router and experts."""
        x = torch.randn(4, 16, self.config.d_model, requires_grad=True)
        y, aux_loss = self.moe(x)
        loss = y.pow(2).mean() + 0.01 * aux_loss
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(self.moe.router.gate.weight.grad)
        self.assertGreater(
            self.moe.router.gate.weight.grad.abs().sum().item(), 0.0
        )
        self.assertIsNotNone(self.moe.w_gate_up.grad)
        self.assertIsNotNone(self.moe.w_down.grad)
        self.assertGreater(self.moe.w_gate_up.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.moe.w_down.grad.abs().sum().item(), 0.0)

    def test_eval_mode_is_deterministic(self) -> None:
        """Verifies repeated eval-mode forward passes are identical."""
        self.moe.eval()
        x = torch.randn(2, 6, self.config.d_model)
        with torch.no_grad():
            y1, aux1 = self.moe(x)
            y2, aux2 = self.moe(x)
        torch.testing.assert_close(y1, y2)
        torch.testing.assert_close(aux1, aux2)

    def test_bfloat16_preserves_dtype(self) -> None:
        """Verifies bfloat16 output dtype while keeping float32 aux_loss."""
        moe_bf16 = MoELayer(self.config).to(torch.bfloat16)
        x = torch.randn(2, 8, self.config.d_model, dtype=torch.bfloat16)
        y, aux_loss = moe_bf16(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(aux_loss.dtype, torch.float32)

    def test_load_balancing_loss_matches_one_hot_reference(self) -> None:
        """Verifies bincount-based aux loss matches the one-hot formulation."""
        router = self.moe.router
        full_probs = torch.softmax(torch.randn(2, 8, self.config.n_experts), dim=-1)
        _, top_k_indices = torch.topk(full_probs, k=self.config.top_k, dim=-1)

        actual = router._compute_load_balancing_loss(full_probs, top_k_indices)
        one_hot = torch.nn.functional.one_hot(
            top_k_indices.reshape(-1), num_classes=self.config.n_experts
        ).float()
        expected = self.config.n_experts * torch.sum(
            one_hot.mean(dim=0) * full_probs.reshape(-1, self.config.n_experts).mean(dim=0)
        )
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
