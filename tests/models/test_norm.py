"""Unit tests for RMSNorm."""

from __future__ import annotations

import unittest

import torch

from llm.models import GPTConfig
from llm.models import RMSNorm


class RMSNormTest(unittest.TestCase):
    """Tests for RMSNorm shapes, numerics, and dtype preservation."""

    def setUp(self) -> None:
        self.config = GPTConfig(d_model=16, n_heads=4, norm_eps=1e-6)
        self.norm = RMSNorm(self.config)

    def test_output_shape_and_unit_rms(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 5, self.config.d_model) * 5.0
        y = self.norm(x)

        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, x.dtype)
        # With weight=1, the RMS along the last dim should be ~1.0.
        rms = y.pow(2).mean(dim=-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)

    def test_preserves_bfloat16_dtype(self) -> None:
        x = torch.randn(2, 4, self.config.d_model, dtype=torch.bfloat16)
        y = self.norm(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertFalse(torch.isnan(y).any())

    def test_zero_input_is_finite(self) -> None:
        x = torch.zeros(2, 4, self.config.d_model)
        y = self.norm(x)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y, torch.zeros_like(y))


if __name__ == "__main__":
    unittest.main()
