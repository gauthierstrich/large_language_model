"""Configuration dataclasses for GPT-style decoder-only models."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters for a GPT-style decoder-only Transformer.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        context_length: Maximum supported sequence length (`T_max`).
        d_model: Hidden dimension of token embeddings and residual stream.
        n_layers: Number of stacked Transformer decoder blocks.
        n_heads: Number of attention heads per layer.
        d_ff: Inner dimension of the feed-forward network. Defaults to
            `4 * d_model` when omitted.
        dropout: Dropout probability applied to attention weights and residual
            projections during training.
        bias: Whether to include bias terms in linear projections.
        norm_eps: Epsilon added to the denominator in RMSNorm for numerical
            stability.
    """

    vocab_size: int = 32000
    context_length: int = 512
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int | None = None
    dropout: float = 0.1
    bias: bool = False
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(
                f"vocab_size must be positive, got {self.vocab_size}."
            )
        if self.context_length <= 0:
            raise ValueError(
                f"context_length must be positive, got {self.context_length}."
            )
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}.")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}.")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_heads ({self.n_heads})."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0.0, 1.0), got {self.dropout}."
            )
        if self.norm_eps <= 0.0:
            raise ValueError(
                f"norm_eps must be positive, got {self.norm_eps}."
            )
        if self.d_ff is None:
            object.__setattr__(self, "d_ff", 4 * self.d_model)
        elif self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}.")

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head (`d_model // n_heads`)."""
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(cls, name: str) -> GPTConfig:
        """Returns a named architecture preset (`'small'` or `'gpt2'`).

        Args:
            name: Preset identifier (`'small'` ~35.5M params, `'gpt2'` ~110.3M
                params matching the GPT-2 Small backbone with a 32k vocab).

        Returns:
            Configured `GPTConfig` instance.

        Raises:
            ValueError: If `name` is not a known preset.
        """
        presets: dict[str, GPTConfig] = {
            "small": cls(),
            "gpt2": cls(
                vocab_size=32000,
                context_length=1024,
                d_model=768,
                n_layers=12,
                n_heads=12,
                dropout=0.0,
            ),
        }
        if name not in presets:
            raise ValueError(
                f"Unknown model preset {name!r}. Expected one of "
                f"{sorted(presets)}."
            )
        return presets[name]
