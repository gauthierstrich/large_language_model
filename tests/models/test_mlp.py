"""Unit tests for the position-wise MLP layer."""

from __future__ import annotations

import unittest

import torch

from llm.models import GPTConfig
from llm.models import MLP


class MLPTest(unittest.TestCase):
    """Tests for MLP shapes, position-wise independence, and eval mode."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = GPTConfig(
            d_model=32,
            n_heads=4,
            d_ff=128,
            dropout=0.1,
        )
        self.mlp = MLP(self.config)

    def test_output_shape_matches_input(self) -> None:
        x = torch.randn(2, 10, self.config.d_model)
        y = self.mlp(x)
        self.assertEqual(y.shape, (2, 10, self.config.d_model))

    def test_position_wise_independence(self) -> None:
        self.mlp.eval()
        x1 = torch.randn(2, 6, self.config.d_model)
        x2 = x1.clone()
        x2[:, 3, :] += 10.0

        with torch.no_grad():
            y1 = self.mlp(x1)
            y2 = self.mlp(x2)

        # Only position 3 should change; all other positions stay identical.
        torch.testing.assert_close(y1[:, :3, :], y2[:, :3, :])
        torch.testing.assert_close(y1[:, 4:, :], y2[:, 4:, :])
        self.assertFalse(torch.allclose(y1[:, 3, :], y2[:, 3, :]))

    def test_eval_mode_is_deterministic(self) -> None:
        self.mlp.eval()
        x = torch.randn(2, 6, self.config.d_model)
        with torch.no_grad():
            y1 = self.mlp(x)
            y2 = self.mlp(x)
        torch.testing.assert_close(y1, y2)


if __name__ == "__main__":
    unittest.main()
