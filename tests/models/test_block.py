"""Unit tests for TransformerBlock."""

from __future__ import annotations

import unittest

import torch

from llm.models import GPTConfig
from llm.models import TransformerBlock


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
            dropout=0.1,
        )
        self.block = TransformerBlock(self.config)

    def test_output_shape_matches_input(self) -> None:
        x = torch.randn(2, 10, self.config.d_model)
        y = self.block(x)
        self.assertEqual(y.shape, (2, 10, self.config.d_model))

    def test_causality_preserved_through_block(self) -> None:
        self.block.eval()
        x1 = torch.randn(2, 8, self.config.d_model)
        x2 = x1.clone()
        x2[:, 4:, :] += 10.0

        with torch.no_grad():
            y1 = self.block(x1)
            y2 = self.block(x2)

        torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])
        self.assertFalse(torch.allclose(y1[:, 4:, :], y2[:, 4:, :]))

    def test_backward_populates_all_gradients(self) -> None:
        x = torch.randn(2, 6, self.config.d_model, requires_grad=True)
        y = self.block(x)
        y.sum().backward()

        self.assertIsNotNone(x.grad)
        for name, param in self.block.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(
                torch.isfinite(param.grad).all(),
                f"Non-finite gradient for {name}",
            )


if __name__ == "__main__":
    unittest.main()
