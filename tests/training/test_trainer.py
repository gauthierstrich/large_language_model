"""Lightweight unit tests for optimizer configuration (no training)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from llm.models import GPT
from llm.models import GPTConfig
from llm.training import TrainConfig
from llm.training import Trainer
from llm.training import configure_optimizer
from llm.training.trainer import find_latest_checkpoint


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


class TrainerCheckpointTest(unittest.TestCase):
    """Tests for atomic checkpointing, pruning, and final checkpointing."""

    def test_final_checkpoint_and_pruning(self) -> None:
        gpt_cfg = GPTConfig(
            vocab_size=32, context_length=8, d_model=16, n_layers=1, n_heads=2
        )
        x = torch.randint(0, 32, (8, 8))
        y = torch.randint(0, 32, (8, 8))
        loader = DataLoader(TensorDataset(x, y), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            train_cfg = TrainConfig(
                batch_size=2,
                gradient_accumulation_steps=1,
                max_steps=4,
                warmup_steps=1,
                log_interval=2,
                eval_interval=2,
                save_interval=1,
                keep_last_checkpoints=2,
                checkpoint_dir=ckpt_dir,
                device="cpu",
                dtype="float32",
            )
            trainer = Trainer(GPT(gpt_cfg), loader, loader, train_cfg)
            trainer.train()

            saved = sorted(p.name for p in ckpt_dir.glob("ckpt_step_*.pt"))
            # Steps 1, 2, 3 saved; keep_last_checkpoints=2 retains steps 2 and 3.
            self.assertEqual(saved, ["ckpt_step_2.pt", "ckpt_step_3.pt"])
            self.assertEqual(find_latest_checkpoint(ckpt_dir), ckpt_dir / "ckpt_step_3.pt")
            self.assertEqual(list(ckpt_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
