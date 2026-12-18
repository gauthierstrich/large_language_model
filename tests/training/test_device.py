"""Unit tests for hardware device and dtype resolution."""

from __future__ import annotations

import unittest

import torch

from llm.training.device import detect_best_dtype
from llm.training.device import resolve_device_and_dtype


class DeviceResolutionTest(unittest.TestCase):
    """Tests for CPU, MPS, and CUDA dtype/device resolution."""

    def test_cpu_auto_dtype_is_float32(self) -> None:
        device, dtype = resolve_device_and_dtype("cpu", "auto")
        self.assertEqual(device, torch.device("cpu"))
        self.assertEqual(dtype, torch.float32)

    def test_mps_default_dtype_is_float32(self) -> None:
        dtype = detect_best_dtype(torch.device("mps"))
        self.assertEqual(dtype, torch.float32)

    def test_explicit_dtype_override(self) -> None:
        device, dtype = resolve_device_and_dtype("cpu", "bfloat16")
        self.assertEqual(device, torch.device("cpu"))
        self.assertEqual(dtype, torch.bfloat16)

    def test_invalid_dtype_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_device_and_dtype("cpu", "int8")


if __name__ == "__main__":
    unittest.main()
