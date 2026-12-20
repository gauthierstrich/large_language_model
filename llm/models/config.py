"""Configuration dataclasses for modern GPT / MoE decoder-only models."""

from __future__ import annotations

import dataclasses


def _default_swiglu_d_ff(d_model: int) -> int:
    """Computes SwiGLU hidden dim (~8/3 * d_model) rounded up to a multiple of 64."""
    raw = int(8 * d_model / 3)
    return ((raw + 63) // 64) * 64


@dataclasses.dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters for a modern decoder-only Transformer (RoPE, GQA, SwiGLU, MoE).

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        context_length: Maximum supported sequence length (`T_max`).
        d_model: Hidden dimension of token embeddings and residual stream.
        n_layers: Number of stacked Transformer decoder blocks.
        n_heads: Number of query attention heads per layer.
        n_kv_heads: Number of key/value attention heads for Grouped-Query
            Attention (GQA). Defaults to `n_heads` (standard MHA).
        d_ff: Inner dimension of each SwiGLU feed-forward network (or expert).
            Defaults to `8/3 * d_model` rounded up to a multiple of 64.
        n_experts: Number of experts in each Mixture-of-Experts layer. Set to
            `None` for dense (non-MoE) models.
        top_k: Number of active experts routed per token when `n_experts` is
            set. Must satisfy `1 <= top_k <= n_experts`.
        aux_loss_coef: Weight of the Switch Transformer load-balancing loss.
        router_z_loss_coef: Weight of the ST-MoE router z-loss for logit
            stability under mixed precision.
        rope_theta: Base frequency for Rotary Position Embeddings (RoPE).
        dropout: Dropout probability applied to attention weights and residual
            projections during training.
        bias: Whether to include bias terms in linear projections.
        norm_eps: Epsilon added to the denominator in RMSNorm for numerical
            stability.
    """

    vocab_size: int = 32000
    context_length: int = 1024
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int | None = None
    d_ff: int | None = None
    n_experts: int | None = None
    top_k: int | None = None
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 1e-3
    rope_theta: float = 10000.0
    dropout: float = 0.1
    bias: bool = False
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        """Validates configuration invariants and resolves derived defaults."""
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
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.d_model // self.n_heads}) must be even for RoPE."
            )
        if self.n_kv_heads is None:
            object.__setattr__(self, "n_kv_heads", self.n_heads)
        else:
            if self.n_kv_heads <= 0:
                raise ValueError(
                    f"n_kv_heads must be positive, got {self.n_kv_heads}."
                )
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by "
                    f"n_kv_heads ({self.n_kv_heads})."
                )
        if self.rope_theta <= 0.0:
            raise ValueError(
                f"rope_theta must be positive, got {self.rope_theta}."
            )
        if self.aux_loss_coef < 0.0:
            raise ValueError(
                f"aux_loss_coef must be non-negative, got {self.aux_loss_coef}."
            )
        if self.router_z_loss_coef < 0.0:
            raise ValueError(
                "router_z_loss_coef must be non-negative, "
                f"got {self.router_z_loss_coef}."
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
            object.__setattr__(self, "d_ff", _default_swiglu_d_ff(self.d_model))
        elif self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}.")
        if self.n_experts is not None:
            if self.n_experts <= 0:
                raise ValueError(
                    f"n_experts must be positive, got {self.n_experts}."
                )
            if self.top_k is None:
                raise ValueError(
                    "top_k must be specified when n_experts is set."
                )
            if not 1 <= self.top_k <= self.n_experts:
                raise ValueError(
                    f"top_k ({self.top_k}) must be in "
                    f"[1, n_experts={self.n_experts}]."
                )
        elif self.top_k is not None:
            raise ValueError(
                "n_experts must be specified when top_k is set."
            )

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head (`d_model // n_heads`)."""
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(cls, name: str) -> GPTConfig:
        """Returns a named modern MoE architecture preset.

        Args:
            name: Preset identifier (`'moe-small'` for fast local/dev runs,
                `'moe'` for full pre-training with 8 experts, top-2 routing,
                GQA 3:1, RoPE, and SwiGLU).

        Returns:
            Configured `GPTConfig` instance.

        Raises:
            ValueError: If `name` is not a known preset.
        """
        presets: dict[str, GPTConfig] = {
            "moe-small": cls(
                vocab_size=32000,
                context_length=1024,
                d_model=512,
                n_layers=6,
                n_heads=8,
                n_kv_heads=4,
                d_ff=1024,
                n_experts=4,
                top_k=2,
                dropout=0.0,
            ),
            "moe": cls(
                vocab_size=32000,
                context_length=2048,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_kv_heads=4,
                d_ff=1536,
                n_experts=8,
                top_k=2,
                dropout=0.0,
            ),
        }
        if name not in presets:
            raise ValueError(
                f"Unknown model preset {name!r}. Expected one of "
                f"{sorted(presets)}."
            )
        return presets[name]
