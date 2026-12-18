"""Unit tests for GPTConfig and CausalSelfAttention."""

from __future__ import annotations

import unittest

import torch

from llm.models import CausalSelfAttention
from llm.models import GPTConfig


class GPTConfigTest(unittest.TestCase):
    """Tests for GPTConfig defaults and validation."""

    def test_default_d_ff_and_head_dim(self) -> None:
        config = GPTConfig(d_model=64, n_heads=4)
        self.assertEqual(config.d_ff, 256)
        self.assertEqual(config.head_dim, 16)

    def test_invalid_head_division_raises(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(d_model=64, n_heads=5)

    def test_invalid_dropout_raises(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(dropout=1.0)
        with self.assertRaises(ValueError):
            GPTConfig(dropout=-0.1)


class CausalSelfAttentionTest(unittest.TestCase):
    """Tests for CausalSelfAttention shapes, causality, and eval mode."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = GPTConfig(
            vocab_size=128,
            context_length=32,
            d_model=32,
            n_layers=2,
            n_heads=4,
            dropout=0.1,
        )
        self.attn = CausalSelfAttention(self.config)

    def test_output_shape_matches_input(self) -> None:
        x = torch.randn(2, 10, self.config.d_model)
        out = self.attn(x)
        self.assertEqual(out.shape, (2, 10, self.config.d_model))

    def test_causality_future_tokens_do_not_affect_past(self) -> None:
        self.attn.eval()
        x1 = torch.randn(2, 8, self.config.d_model)
        x2 = x1.clone()
        # Perturb all tokens from position 4 onward.
        x2[:, 4:, :] += 10.0

        with torch.no_grad():
            y1 = self.attn(x1)
            y2 = self.attn(x2)

        # Positions 0..3 must be strictly unaffected by changes at >= 4.
        torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])
        # Positions >= 4 should differ.
        self.assertFalse(torch.allclose(y1[:, 4:, :], y2[:, 4:, :]))

    def test_eval_mode_is_deterministic(self) -> None:
        self.attn.eval()
        x = torch.randn(2, 6, self.config.d_model)
        with torch.no_grad():
            y1 = self.attn(x)
            y2 = self.attn(x)
        torch.testing.assert_close(y1, y2)


if __name__ == "__main__":
    unittest.main()
