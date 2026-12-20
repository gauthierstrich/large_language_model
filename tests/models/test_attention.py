"""Unit tests for GPTConfig, RoPE, and GQA CausalSelfAttention."""

from __future__ import annotations

import unittest

import torch

from llm.models import CausalSelfAttention
from llm.models import GPTConfig
from llm.models import precompute_rope_freqs


class GPTConfigTest(unittest.TestCase):
    """Tests for GPTConfig defaults, validation, and presets."""

    def test_default_d_ff_and_head_dim(self) -> None:
        config = GPTConfig(d_model=64, n_heads=4)
        # SwiGLU default: ceil_64(8/3 * 64) = 192.
        self.assertEqual(config.d_ff, 192)
        self.assertEqual(config.head_dim, 16)
        self.assertEqual(config.n_kv_heads, 4)

    def test_invalid_head_division_raises(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(d_model=64, n_heads=5)

    def test_invalid_gqa_kv_heads_raises(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(d_model=64, n_heads=4, n_kv_heads=3)

    def test_invalid_dropout_raises(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(dropout=1.0)
        with self.assertRaises(ValueError):
            GPTConfig(dropout=-0.1)

    def test_moe_presets(self) -> None:
        small = GPTConfig.from_preset("moe-small")
        self.assertEqual(small.n_experts, 4)
        self.assertEqual(small.top_k, 2)
        full = GPTConfig.from_preset("moe")
        self.assertEqual(full.n_experts, 8)
        self.assertEqual(full.top_k, 2)
        self.assertEqual(full.n_kv_heads, 4)


class CausalSelfAttentionTest(unittest.TestCase):
    """Tests for GQA CausalSelfAttention with RoPE."""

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
        self.attn = CausalSelfAttention(self.config)
        self.cos, self.sin = precompute_rope_freqs(
            self.config.head_dim, self.config.context_length
        )

    def test_output_shape_matches_input(self) -> None:
        x = torch.randn(2, 10, self.config.d_model)
        out = self.attn(x, self.cos[:10], self.sin[:10])
        self.assertEqual(out.shape, (2, 10, self.config.d_model))

    def test_causality_future_tokens_do_not_affect_past(self) -> None:
        self.attn.eval()
        x1 = torch.randn(2, 8, self.config.d_model)
        x2 = x1.clone()
        # Perturb all tokens from position 4 onward.
        x2[:, 4:, :] += 10.0

        with torch.no_grad():
            y1 = self.attn(x1, self.cos[:8], self.sin[:8])
            y2 = self.attn(x2, self.cos[:8], self.sin[:8])

        # Positions 0..3 must be strictly unaffected by changes at >= 4.
        torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])
        # Positions >= 4 should differ.
        self.assertFalse(torch.allclose(y1[:, 4:, :], y2[:, 4:, :]))

    def test_eval_mode_is_deterministic(self) -> None:
        self.attn.eval()
        x = torch.randn(2, 6, self.config.d_model)
        with torch.no_grad():
            y1 = self.attn(x, self.cos[:6], self.sin[:6])
            y2 = self.attn(x, self.cos[:6], self.sin[:6])
        torch.testing.assert_close(y1, y2)


if __name__ == "__main__":
    unittest.main()
