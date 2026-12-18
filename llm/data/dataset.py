"""Memory-mapped token dataset and random batch sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_token_memmap(
    bin_path: Path | str,
    dtype: np.dtype | type[np.unsignedinteger] = np.uint16,
) -> np.memmap:
    """Opens a pre-tokenized binary file as a read-only memory-mapped array.

    Args:
        bin_path: Path to the flat binary file of token IDs.
        dtype: Unsigned integer dtype used when encoding the file (typically
            `np.uint16` for vocab sizes <= 65535, or `np.uint32`).

    Returns:
        A 1D read-only `np.memmap` view over the token IDs.

    Raises:
        FileNotFoundError: If `bin_path` does not exist.
    """
    path = Path(bin_path)
    if not path.is_file():
        raise FileNotFoundError(f"Token binary file not found: {path}")
    return np.memmap(path, dtype=dtype, mode="r")


def sample_batch(
    data: np.memmap | np.ndarray,
    batch_size: int,
    seq_len: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples a random batch of next-token prediction pairs `(inputs, targets)`.

    Args:
        data: 1D array or memmap of contiguous token IDs.
        batch_size: Number of sequences per batch (`B`).
        seq_len: Context window length per sequence (`T`).
        device: Target PyTorch device for the returned tensors.
        generator: Optional `torch.Generator` for deterministic sampling.

    Returns:
        A tuple `(inputs, targets)` of `torch.int64` tensors on `device`, each
        with shape `(B, T)`, where `targets` is `inputs` shifted right by one
        token.

    Raises:
        ValueError: If `batch_size <= 0`, `seq_len <= 0`, or `len(data) <= seq_len`.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")
    if len(data) <= seq_len:
        raise ValueError(
            f"Dataset length ({len(data)}) must exceed seq_len ({seq_len})."
        )

    # Sample starting indices in [0, len(data) - seq_len - 1] so that
    # targets at i + 1 + seq_len stay within bounds.
    max_start = len(data) - seq_len
    start_indices = torch.randint(
        0, max_start, (batch_size,), generator=generator
    )

    # Cast to int64 because PyTorch embedding & cross-entropy ops require Long.
    # Shapes: inputs (B, T), targets (B, T).
    inputs = torch.stack([
        torch.from_numpy(data[i : i + seq_len].astype(np.int64))
        for i in start_indices.tolist()
    ])
    targets = torch.stack([
        torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64))
        for i in start_indices.tolist()
    ])

    return inputs.to(device), targets.to(device)


class TokenMemmapDataset(Dataset):
    """Map-style PyTorch dataset wrapping a memory-mapped 1D token array."""

    def __init__(
        self,
        bin_path: Path | str,
        context_length: int,
        dtype: np.dtype | type[np.unsignedinteger] = np.uint16,
    ) -> None:
        """Initializes the memory-mapped dataset.

        Args:
            bin_path: Path to the flat binary token file.
            context_length: Number of input tokens per sequence (`T`).
            dtype: Unsigned integer dtype used when encoding `bin_path`.

        Raises:
            ValueError: If `context_length <= 0`.
        """
        if context_length <= 0:
            raise ValueError(
                f"context_length must be positive, got {context_length}."
            )
        self.data = load_token_memmap(bin_path, dtype=dtype)
        self.context_length = context_length

    def __len__(self) -> int:
        return max(0, (len(self.data) - 1) // self.context_length)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.context_length
        chunk = torch.from_numpy(
            self.data[start : start + self.context_length + 1].astype(np.int64)
        )
        return chunk[:-1], chunk[1:]
