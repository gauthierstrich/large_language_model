"""Lightweight unit tests for optimizer configuration (no training)."""

from __future__ import annotations

import unittest

from llm.models import GPT
from llm.models import GPTConfig
from llm.training import TrainConfig
from llm.training import configure_optimizer


class OptimizerTest(unittest.TestCase):
    """Tests for decoupled weight decay parameter grouping."""

    def test_weight_decay_only_on_2d_params(self) -> None:
        model = GPT(
            GPTConfig(vocab_size=64, context_length=16, d_model=32, n_layers=1, n_heads=4)
        )
        config = TrainConfig(weight_decay=0.1)
        optimizer = configure_optimizer(model, config)

        self.assertEqual(len(optimizer.param_groups), 2)
        decay_group, nodecay_group = optimizer.param_groups
        self.assertEqual(decay_group["weight_decay"], 0.1)
        self.assertEqual(nodecay_group["weight_decay"], 0.0)
        self.assertTrue(all(p.dim() >= 2 for p in decay_group["params"]))
        self.assertTrue(all(p.dim() < 2 for p in nodecay_group["params"]))


if __name__ == "__main__":
    unittest.main()
