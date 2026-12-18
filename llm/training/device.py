"""Hardware detection and optimal device/dtype selection.

Supports NVIDIA GPUs (A100, L4, T4), Apple Silicon (MPS), and CPU.
"""

from __future__ import annotations

import logging
from typing import Final

import torch

logger = logging.getLogger(__name__)

DTYPE_MAP: Final[dict[str, torch.dtype]] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def detect_best_device() -> torch.device:
    """Selects the fastest available accelerator (`cuda` > `mps` > `cpu`)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_best_dtype(device: torch.device) -> torch.dtype:
    """Selects the optimal training precision for the given device.

    - CUDA Ampere/Ada (A100, L4): `bfloat16` (native Tensor Cores, no scaler).
    - CUDA Turing (T4): `float16` (paired with `GradScaler`).
    - Apple Silicon (MPS) / CPU: `float32` (most reliable for micro-tests).

    Args:
        device: Resolved target PyTorch device.

    Returns:
        Recommended `torch.dtype` for mixed-precision training.
    """
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def configure_hardware_optimizations(device: torch.device) -> None:
    """Enables hardware-specific matmul optimizations (e.g., TF32 on A100/L4)."""
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            # Ampere (A100) and Ada (L4) support fast TF32 matmuls.
            torch.set_float32_matmul_precision("high")
            logger.info("Enabled TF32 matmul precision on %s.", torch.cuda.get_device_name(device))


def resolve_device_and_dtype(
    device_str: str = "auto",
    dtype_str: str = "auto",
) -> tuple[torch.device, torch.dtype]:
    """Resolves `'auto'` device and dtype strings into concrete PyTorch objects.

    Args:
        device_str: Target device (`'auto'`, `'cuda'`, `'mps'`, `'cpu'`, etc.).
        dtype_str: Target dtype (`'auto'`, `'float32'`, `'float16'`, `'bfloat16'`).

    Returns:
        A tuple `(device, dtype)` ready for training.

    Raises:
        ValueError: If `dtype_str` is not recognized.
    """
    device = (
        detect_best_device()
        if device_str == "auto"
        else torch.device(device_str)
    )

    if dtype_str == "auto":
        dtype = detect_best_dtype(device)
    elif dtype_str in DTYPE_MAP:
        dtype = DTYPE_MAP[dtype_str]
    else:
        raise ValueError(
            f"Unknown dtype {dtype_str!r}. Expected 'auto' or one of "
            f"{sorted(DTYPE_MAP)}."
        )

    configure_hardware_optimizations(device)

    hw_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else device.type.upper()
    )
    logger.info("Using device=%s (%s) with dtype=%s.", device, hw_name, dtype)
    return device, dtype
