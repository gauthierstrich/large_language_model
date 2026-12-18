"""Unit tests for the learning rate scheduler."""

from __future__ import annotations

import unittest

from llm.training import TrainConfig
from llm.training import get_lr


class SchedulerTest(unittest.TestCase):
    """Tests for linear warmup + cosine decay schedule."""

    def setUp(self) -> None:
        self.config = TrainConfig(
            learning_rate=3e-4,
            min_lr=3e-5,
            warmup_steps=10,
            max_steps=110,
        )

    def test_linear_warmup(self) -> None:
        self.assertAlmostEqual(get_lr(0, self.config), 3e-5)
        self.assertAlmostEqual(get_lr(9, self.config), 3e-4)

    def test_cosine_midpoint_and_floor(self) -> None:
        # Halfway through cosine decay: midpoint between learning_rate & min_lr.
        mid = get_lr(60, self.config)
        self.assertAlmostEqual(mid, 0.5 * (3e-4 + 3e-5))
        # At and beyond max_steps, LR stays at min_lr.
        self.assertAlmostEqual(get_lr(110, self.config), 3e-5)
        self.assertAlmostEqual(get_lr(500, self.config), 3e-5)

    def test_negative_step_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_lr(-1, self.config)


if __name__ == "__main__":
    unittest.main()
