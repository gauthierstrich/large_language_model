"""Learning rate schedules for LLM pre-training."""

from __future__ import annotations

import math

from llm.training.config import TrainConfig


def get_lr(step: int, config: TrainConfig) -> float:
    """Computes learning rate with linear warmup and cosine decay.

    Args:
        step: Zero-based optimizer step index.
        config: Training configuration specifying `learning_rate`, `min_lr`,
            `warmup_steps`, and `max_steps`.

    Returns:
        The scheduled learning rate for `step`.

    Raises:
        ValueError: If `step` is negative.
    """
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}.")

    # Linear warmup from ~0 to peak learning_rate.
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    # Constant min_lr after max_steps.
    if step >= config.max_steps:
        return config.min_lr

    # Cosine decay from learning_rate down to min_lr.
    decay_ratio = (step - config.warmup_steps) / (
        config.max_steps - config.warmup_steps
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)
