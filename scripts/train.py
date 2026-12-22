"""CLI entrypoint for GPT pre-training."""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

from torch.utils.data import DataLoader

from llm.data.dataset import TokenMemmapDataset
from llm.models.config import GPTConfig
from llm.models.gpt import GPT
from llm.training.config import TrainConfig
from llm.training.device import detect_best_device
from llm.training.trainer import Trainer
from llm.training.trainer import find_latest_checkpoint


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train a GPT model.")
    parser.add_argument(
        "--train-bin",
        type=Path,
        default=Path("data/processed/train.bin"),
        help="Path to training .bin file.",
    )
    parser.add_argument(
        "--val-bin",
        type=Path,
        default=Path("data/processed/val.bin"),
        help="Path to validation .bin file.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory where checkpoints are saved.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Micro-batch size per forward/backward pass.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Number of gradient accumulation steps per optimizer step.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5000,
        help="Total number of optimizer steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Peak learning rate after warmup.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=3e-5,
        help="Minimum learning rate at the end of cosine decay.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="Number of linear learning rate warmup steps.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="Decoupled weight decay coefficient for AdamW.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Maximum global L2 gradient norm (0.0 disables clipping).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=20,
        help="Log training loss and throughput every N optimizer steps.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=250,
        help="Evaluate validation loss every N optimizer steps.",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=500,
        help="Save a checkpoint every N optimizer steps.",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=None,
        help="Optional max number of checkpoints to keep (default: keep all).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device: auto (cuda > mps > cpu), cuda, mps, or cpu.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Precision: auto (bf16 A100/L4, fp16 T4, fp32 MPS/CPU) or explicit.",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="moe-small",
        choices=("moe-small", "moe"),
        help="Model architecture preset: 'moe-small' or 'moe' (8x experts, top-2).",
    )
    parser.add_argument(
        "--n-experts",
        type=int,
        default=None,
        help="Override number of MoE experts per layer.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override number of active MoE experts per token.",
    )
    parser.add_argument(
        "--aux-loss-coef",
        type=float,
        default=None,
        help="Override MoE load-balancing auxiliary loss coefficient.",
    )
    parser.add_argument(
        "--n-kv-heads",
        type=int,
        default=None,
        help="Override number of key/value heads for GQA.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Override maximum context length.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile() on CUDA for faster training.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing per Transformer block to save VRAM.",
    )
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=4096,
        help="Token chunk size for chunked LM-head cross-entropy loss.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path to resume from, or 'auto' for latest in checkpoint-dir.",
    )
    return parser.parse_args()


def main() -> None:
    """Initializes datasets, model, and trainer, then starts pre-training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    gpt_config = GPTConfig.from_preset(args.model_size)
    overrides = {
        k: v
        for k, v in {
            "n_experts": args.n_experts,
            "top_k": args.top_k,
            "aux_loss_coef": args.aux_loss_coef,
            "n_kv_heads": args.n_kv_heads,
            "context_length": args.context_length,
        }.items()
        if v is not None
    }
    if overrides:
        gpt_config = dataclasses.replace(gpt_config, **overrides)
    train_config = TrainConfig(
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        keep_last_checkpoints=args.keep_checkpoints,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        cross_entropy_chunk_size=args.ce_chunk_size,
    )

    resolved_device = (
        detect_best_device() if args.device == "auto" else args.device
    )
    pin_memory = str(resolved_device).startswith("cuda")

    train_dataset = TokenMemmapDataset(args.train_bin, gpt_config.context_length)
    val_dataset = TokenMemmapDataset(args.val_bin, gpt_config.context_length)

    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        drop_last=len(train_dataset) >= train_config.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = GPT(gpt_config)
    total_params, active_params = model.count_parameters()
    logging.getLogger(__name__).info(
        "Initialized model '%s': %.2fM total params (%.2fM active/token).",
        args.model_size,
        total_params / 1e6,
        active_params / 1e6,
    )
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        train_config,
        compile_model=args.compile,
    )

    start_step = 0
    if args.resume == "auto":
        latest_ckpt = find_latest_checkpoint(train_config.checkpoint_dir)
        if latest_ckpt is not None:
            start_step = trainer.load_checkpoint(latest_ckpt)
    elif args.resume is not None:
        start_step = trainer.load_checkpoint(Path(args.resume))

    trainer.train(start_step=start_step)


if __name__ == "__main__":
    main()
