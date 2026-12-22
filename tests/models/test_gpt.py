"""Lightweight unit tests for the full GPT / MoE model (no training)."""

from __future__ import annotations

import math
import unittest

import torch

from llm.models import GPT
from llm.models import GPTConfig


class GPTTest(unittest.TestCase):
    """Tests for GPT forward pass, weight tying, init sanity, and causality."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = GPTConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            dropout=0.1,
        )
        self.model = GPT(self.config)

    def test_weight_tying(self) -> None:
        self.assertIs(self.model.lm_head.weight, self.model.token_emb.weight)

    def test_forward_shapes_and_init_loss(self) -> None:
        self.model.eval()
        idx = torch.randint(0, self.config.vocab_size, (2, 10))
        targets = torch.randint(0, self.config.vocab_size, (2, 10))

        with torch.no_grad():
            logits, loss = self.model(idx, targets)

        self.assertEqual(logits.shape, (2, 10, self.config.vocab_size))
        self.assertIsNotNone(loss)
        self.assertEqual(loss.ndim, 0)
        # At init, cross-entropy loss should be close to ln(vocab_size).
        expected_loss = math.log(self.config.vocab_size)
        self.assertAlmostEqual(loss.item(), expected_loss, delta=0.5)

    def test_forward_without_targets_returns_none_loss(self) -> None:
        idx = torch.randint(0, self.config.vocab_size, (2, 8))
        logits, loss = self.model(idx)
        self.assertEqual(logits.shape, (2, 8, self.config.vocab_size))
        self.assertIsNone(loss)

    def test_sequence_exceeding_context_length_raises(self) -> None:
        idx = torch.randint(
            0, self.config.vocab_size, (1, self.config.context_length + 1)
        )
        with self.assertRaises(ValueError):
            self.model(idx)

    def test_end_to_end_causality(self) -> None:
        self.model.eval()
        idx1 = torch.randint(0, self.config.vocab_size, (2, 8))
        idx2 = idx1.clone()
        idx2[:, 4:] = (idx2[:, 4:] + 1) % self.config.vocab_size

        with torch.no_grad():
            logits1, _ = self.model(idx1)
            logits2, _ = self.model(idx2)

        torch.testing.assert_close(logits1[:, :4, :], logits2[:, :4, :])

    def test_moe_end_to_end_forward_backward_and_generate(self) -> None:
        moe_cfg = GPTConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_experts=4,
            top_k=2,
            aux_loss_coef=0.01,
            dropout=0.0,
        )
        moe_model = GPT(moe_cfg)
        total, active = moe_model.count_parameters()
        self.assertGreater(total, active)

        idx = torch.randint(0, moe_cfg.vocab_size, (2, 10))
        targets = torch.randint(0, moe_cfg.vocab_size, (2, 10))
        logits, loss = moe_model(idx, targets)
        self.assertEqual(logits.shape, (2, 10, moe_cfg.vocab_size))
        self.assertIsNotNone(loss)
        loss.backward()

        # Router gate must receive finite gradients.
        for block in moe_model.blocks:
            gate_grad = block.ffn.router.gate.weight.grad  # type: ignore[union-attr]
            self.assertIsNotNone(gate_grad)
            self.assertTrue(torch.isfinite(gate_grad).all())

        # Generation must work end-to-end with RoPE + GQA + MoE.
        prompt = torch.randint(0, moe_cfg.vocab_size, (1, 4))
        generated = moe_model.generate(prompt, max_new_tokens=5, temperature=0.0)
        self.assertEqual(generated.shape, (1, 9))

    def test_chunked_cross_entropy_matches_standard(self) -> None:
        self.model.eval()
        idx = torch.randint(0, self.config.vocab_size, (2, 10))
        targets = torch.randint(0, self.config.vocab_size, (2, 10))

        with torch.no_grad():
            logits, full_loss = self.model(idx, targets, return_logits=True)
            none_logits, chunked_loss = self.model(
                idx, targets, return_logits=False, cross_entropy_chunk_size=7
            )

        self.assertIsNotNone(logits)
        self.assertIsNone(none_logits)
        torch.testing.assert_close(chunked_loss, full_loss)

    def test_gradient_checkpointing_backward(self) -> None:
        cfg = GPTConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_experts=4,
            top_k=2,
            dropout=0.0,
        )
        model = GPT(cfg)
        model.gradient_checkpointing = True
        idx = torch.randint(0, cfg.vocab_size, (2, 8))
        targets = torch.randint(0, cfg.vocab_size, (2, 8))

        _, loss = model(idx, targets, return_logits=False, cross_entropy_chunk_size=8)
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertIsNotNone(model.token_emb.weight.grad)
        self.assertTrue(torch.isfinite(model.token_emb.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
