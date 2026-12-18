"""Unit tests for binary token splitting."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from llm.data.tokenizer import split_token_bin


class SplitTokenBinTest(unittest.TestCase):
    """Tests for split_token_bin."""

    def test_in_place_split_preserves_all_tokens(self) -> None:
        tokens = np.arange(100, dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "train.bin"
            val_path = Path(tmpdir) / "val.bin"
            tokens.tofile(train_path)

            n_train, n_val = split_token_bin(
                source_bin_path=train_path,
                train_out_path=train_path,
                val_out_path=val_path,
                val_ratio=0.1,
                dtype=np.dtype(np.uint16),
            )

            self.assertEqual((n_train, n_val), (90, 10))
            train_arr = np.fromfile(train_path, dtype=np.uint16)
            val_arr = np.fromfile(val_path, dtype=np.uint16)
            np.testing.assert_array_equal(train_arr, np.arange(90))
            np.testing.assert_array_equal(val_arr, np.arange(90, 100))

    def test_invalid_val_ratio_raises(self) -> None:
        with self.assertRaises(ValueError):
            split_token_bin(
                source_bin_path=Path("unused.bin"),
                train_out_path=Path("train.bin"),
                val_out_path=Path("val.bin"),
                val_ratio=1.0,
                dtype=np.dtype(np.uint16),
            )


if __name__ == "__main__":
    unittest.main()
