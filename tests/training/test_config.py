"""Unit tests for TrainConfig."""

from __future__ import annotations

import unittest

from llm.training import TrainConfig


class TrainConfigTest(unittest.TestCase):
    """Tests for TrainConfig defaults, properties, and validation."""

    def test_defaults_and_effective_batch_size(self) -> None:
        config = TrainConfig()
        self.assertEqual(config.device, "auto")
        self.assertEqual(config.dtype, "auto")
        self.assertEqual(config.effective_batch_size, 32)

    def test_invalid_dtype_raises(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(dtype="int8")

    def test_invalid_lr_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(learning_rate=1e-4, min_lr=2e-4)

    def test_warmup_exceeding_max_steps_raises(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(warmup_steps=200, max_steps=100)

    def test_invalid_log_interval_and_keep_checkpoints_raise(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(log_interval=0)
        with self.assertRaises(ValueError):
            TrainConfig(keep_last_checkpoints=0)


if __name__ == "__main__":
    unittest.main()
