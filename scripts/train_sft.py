"""CLI entrypoint for Supervised Fine-Tuning (SFT) of a pre-trained GPT model."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from llm.data.sft_dataset import SFTDataset
from llm.data.sft_dataset import make_sft_collate_fn
from llm.models.config import GPTConfig
from llm.models.gpt import GPT
from llm.training.config import TrainConfig
from llm.training.device import detect_best_device
from llm.training.trainer import Trainer
from llm.training.trainer import find_latest_checkpoint

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Supervised Fine-Tuning (SFT) starting from a pre-trained checkpoint."
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=Path("checkpoints/ckpt_step_39999.pt"),
        help="Pre-trained checkpoint to load model weights from (fresh optimizer).",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("data/sft/train.jsonl"),
        help="Path to prepared SFT training JSONL file.",
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("data/sft/val.jsonl"),
        help="Path to prepared SFT validation JSONL file.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/processed/tokenizer.json"),
        help="Path to the exact pre-training tokenizer.json file.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints_sft"),
        help="Directory where SFT checkpoints are saved.",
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
        "--epochs",
        type=int,
        default=2,
        help="Number of epochs over the SFT dataset (ignored if --max-steps is set).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional explicit cap on total optimizer steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-5,
        help="Peak learning rate after warmup.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=3e-6,
        help="Minimum learning rate at the end of cosine decay.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Linear warmup steps (default: 5%% of total steps).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Decoupled weight decay coefficient for AdamW.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Maximum global L2 gradient norm (0.0 disables clipping).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Optional dropout override applied to GPTConfig (e.g. 0.05).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log training loss and throughput every N optimizer steps.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100,
        help="Evaluate validation loss every N optimizer steps.",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=200,
        help="Save an SFT checkpoint every N optimizer steps.",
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
        "--compile",
        action="store_true",
        help="Enable torch.compile() on CUDA for faster training.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="auto",
        help=(
            "Resume an interrupted SFT run: 'auto' (latest checkpoint in "
            "--checkpoint-dir if present), a .pt path, or 'none' to force "
            "starting fresh from --init-checkpoint."
        ),
    )
    return parser.parse_args()


def _load_pretrained_model(
    checkpoint_path: Path,
    dropout_override: float | None = None,
) -> tuple[GPT, GPTConfig]:
    """Loads only model weights and config from a pre-training checkpoint."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading model weights from %s (fresh optimizer)...", checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    raw_config = payload["model_config"]
    if isinstance(raw_config, dict):
        gpt_config = GPTConfig(**raw_config)
    else:
        gpt_config = raw_config

    if dropout_override is not None:
        gpt_config = dataclasses.replace(gpt_config, dropout=dropout_override)
        logger.info("Overriding dropout to %.3f for SFT.", dropout_override)

    model = GPT(gpt_config)
    model.load_state_dict(payload["model_state_dict"])
    return model, gpt_config


def main() -> None:
    """Initializes SFT datasets, loads pre-trained weights, and trains."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()

    model, gpt_config = _load_pretrained_model(
        args.init_checkpoint,
        dropout_override=args.dropout,
    )

    train_dataset = SFTDataset(
        jsonl_path=args.train_jsonl,
        tokenizer_path=args.tokenizer,
        max_seq_len=gpt_config.context_length,
    )
    val_dataset = SFTDataset(
        jsonl_path=args.val_jsonl,
        tokenizer_path=args.tokenizer,
        max_seq_len=gpt_config.context_length,
    )
    logger.info(
        "Loaded %d train examples and %d val examples.",
        len(train_dataset),
        len(val_dataset),
    )

    effective_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else steps_per_epoch * args.epochs
    )
    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps is not None
        else max(1, int(0.05 * max_steps))
    )
    logger.info(
        "Effective batch=%d | steps/epoch=%d | max_steps=%d | warmup_steps=%d",
        effective_batch,
        steps_per_epoch,
        max_steps,
        warmup_steps,
    )

    train_config = TrainConfig(
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_steps=max_steps,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        keep_last_checkpoints=args.keep_checkpoints,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        dtype=args.dtype,
    )

    resolved_device = (
        detect_best_device() if args.device == "auto" else args.device
    )
    pin_memory = str(resolved_device).startswith("cuda")
    collate_fn = make_sft_collate_fn(
        train_dataset.pad_id,
        pad_to_multiple_of=64,
        max_seq_len=gpt_config.context_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        train_config,
        compile_model=args.compile,
    )

    start_step = 0
    resume_arg = args.resume.strip()
    if resume_arg.lower() == "auto":
        latest_ckpt = find_latest_checkpoint(train_config.checkpoint_dir)
        if latest_ckpt is not None:
            start_step = trainer.load_checkpoint(latest_ckpt)
    elif resume_arg and resume_arg.lower() != "none":
        start_step = trainer.load_checkpoint(Path(resume_arg))

    trainer.train(start_step=start_step)


if __name__ == "__main__":
    main()
