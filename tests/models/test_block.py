"""Unit tests for TransformerBlock (dense SwiGLU and sparse MoE)."""

from __future__ import annotations

import unittest

import torch

from llm.models import GPTConfig
from llm.models import TransformerBlock
from llm.models import precompute_rope_freqs


class TransformerBlockTest(unittest.TestCase):
    """Tests for TransformerBlock shapes, causality, and gradient flow."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = GPTConfig(
            vocab_size=128,
            context_length=32,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            dropout=0.1,
        )
        self.block = TransformerBlock(self.config)
        self.cos, self.sin = precompute_rope_freqs(
            self.config.head_dim, self.config.context_length
        )

    def test_output_shape_matches_input(self) -> None:
        x = torch.randn(2, 10, self.config.d_model)
        y, aux_loss = self.block(x, self.cos[:10], self.sin[:10])
        self.assertEqual(y.shape, (2, 10, self.config.d_model))
        self.assertIsNone(aux_loss)

    def test_causality_preserved_through_block(self) -> None:
        self.block.eval()
        x1 = torch.randn(2, 8, self.config.d_model)
        x2 = x1.clone()
        x2[:, 4:, :] += 10.0

        with torch.no_grad():
            y1, _ = self.block(x1, self.cos[:8], self.sin[:8])
            y2, _ = self.block(x2, self.cos[:8], self.sin[:8])

        torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])
        self.assertFalse(torch.allclose(y1[:, 4:, :], y2[:, 4:, :]))

    def test_backward_populates_all_gradients(self) -> None:
        x = torch.randn(2, 6, self.config.d_model, requires_grad=True)
        y, _ = self.block(x, self.cos[:6], self.sin[:6])
        y.sum().backward()

        self.assertIsNotNone(x.grad)
        for name, param in self.block.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(
                torch.isfinite(param.grad).all(),
                f"Non-finite gradient for {name}",
            )

    def test_moe_block_returns_aux_loss(self) -> None:
        moe_cfg = GPTConfig(
            vocab_size=128,
            context_length=32,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            n_experts=4,
            top_k=2,
            dropout=0.0,
        )
        moe_block = TransformerBlock(moe_cfg)
        x = torch.randn(2, 8, moe_cfg.d_model)
        y, aux_loss = moe_block(x, self.cos[:8], self.sin[:8])
        self.assertEqual(y.shape, x.shape)
        self.assertIsNotNone(aux_loss)
        self.assertEqual(aux_loss.ndim, 0)
        self.assertGreater(aux_loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
