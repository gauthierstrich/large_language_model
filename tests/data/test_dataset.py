"""Unit tests for llm.data.dataset."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from llm.data.dataset import load_token_memmap
from llm.data.dataset import sample_batch


class DatasetTest(unittest.TestCase):
    """Tests for memory-mapped loading and batch sampling."""

    def test_load_token_memmap_reads_saved_tokens(self) -> None:
        expected = np.array([1, 2, 3, 4, 5], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "tokens.bin"
            expected.tofile(bin_path)

            loaded = load_token_memmap(bin_path, dtype=np.uint16)
            np.testing.assert_array_equal(loaded, expected)

    def test_load_token_memmap_raises_on_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_token_memmap(Path("/nonexistent/path/tokens.bin"))

    def test_sample_batch_shapes_dtypes_and_shift(self) -> None:
        data = np.arange(100, dtype=np.uint16)
        gen = torch.Generator().manual_seed(42)

        inputs, targets = sample_batch(
            data, batch_size=4, seq_len=8, device="cpu", generator=gen
        )

        self.assertEqual(inputs.shape, (4, 8))
        self.assertEqual(targets.shape, (4, 8))
        self.assertEqual(inputs.dtype, torch.int64)
        self.assertEqual(targets.dtype, torch.int64)
        # Because data is [0, 1, 2, ...], targets must equal inputs + 1.
        self.assertTrue(torch.equal(targets, inputs + 1))

    def test_sample_batch_validates_arguments(self) -> None:
        data = np.arange(10, dtype=np.uint16)
        with self.assertRaises(ValueError):
            sample_batch(data, batch_size=0, seq_len=4)
        with self.assertRaises(ValueError):
            sample_batch(data, batch_size=2, seq_len=10)


if __name__ == "__main__":
    unittest.main()
