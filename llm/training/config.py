"""Configuration dataclasses for LLM pre-training."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Final

_VALID_DTYPES: Final[frozenset[str]] = frozenset(
    {"auto", "float32", "float16", "bfloat16"}
)


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and runtime settings for pre-training.

    Attributes:
        batch_size: Micro-batch size per forward/backward pass.
        gradient_accumulation_steps: Number of micro-batches accumulated before
            each optimizer step.
        learning_rate: Peak learning rate after linear warmup.
        weight_decay: Decoupled weight decay coefficient for AdamW.
        betas: Exponential decay rates `(beta1, beta2)` for AdamW moments.
        grad_clip: Maximum global L2 gradient norm (0.0 disables clipping).
        warmup_steps: Number of linear LR warmup steps.
        max_steps: Total number of optimizer steps.
        min_lr: Minimum learning rate at the end of cosine decay.
        eval_interval: Evaluate validation loss every N optimizer steps.
        save_interval: Save a model checkpoint every N optimizer steps.
        log_interval: Log step loss and throughput every N optimizer steps.
        keep_last_checkpoints: Optional maximum number of checkpoints to retain
            on disk (`None` keeps all checkpoints).
        checkpoint_dir: Directory where checkpoints are written.
        device: Target PyTorch device string (`'auto'`, `'cuda'`, `'mps'`,
            `'cpu'`). `'auto'` selects `cuda > mps > cpu`.
        dtype: Mixed-precision dtype (`'auto'`, `'bfloat16'`, `'float16'`,
            `'float32'`). `'auto'` picks `bfloat16` on A100/L4, `float16` on
            T4, and `float32` on MPS/CPU.
    """

    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 5000
    min_lr: float = 3e-5
    eval_interval: int = 250
    save_interval: int = 500
    log_interval: int = 20
    keep_last_checkpoints: int | None = None
    checkpoint_dir: Path = Path("checkpoints")
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    cross_entropy_chunk_size: int = 1024

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be positive, got {self.batch_size}."
            )
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive, "
                f"got {self.gradient_accumulation_steps}."
            )
        if self.learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}."
            )
        if self.min_lr < 0.0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0.0, learning_rate]."
            )
        if self.weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be non-negative, got {self.weight_decay}."
            )
        if self.grad_clip < 0.0:
            raise ValueError(
                f"grad_clip must be non-negative, got {self.grad_clip}."
            )
        if self.max_steps <= 0:
            raise ValueError(
                f"max_steps must be positive, got {self.max_steps}."
            )
        if not 0 <= self.warmup_steps <= self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be in "
                f"[0, max_steps ({self.max_steps})]."
            )
        if self.eval_interval <= 0:
            raise ValueError(
                f"eval_interval must be positive, got {self.eval_interval}."
            )
        if self.save_interval <= 0:
            raise ValueError(
                f"save_interval must be positive, got {self.save_interval}."
            )
        if self.log_interval <= 0:
            raise ValueError(
                f"log_interval must be positive, got {self.log_interval}."
            )
        if (
            self.keep_last_checkpoints is not None
            and self.keep_last_checkpoints <= 0
        ):
            raise ValueError(
                "keep_last_checkpoints must be positive when set, "
                f"got {self.keep_last_checkpoints}."
            )
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(
                f"dtype must be one of {sorted(_VALID_DTYPES)}, "
                f"got {self.dtype!r}."
            )
        if self.cross_entropy_chunk_size <= 0:
            raise ValueError(
                "cross_entropy_chunk_size must be positive, "
                f"got {self.cross_entropy_chunk_size}."
            )

    @property
    def effective_batch_size(self) -> int:
        """Total sequences per optimizer step."""
        return self.batch_size * self.gradient_accumulation_steps
