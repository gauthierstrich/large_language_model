"""Throughput (tok/s) and peak VRAM benchmark for GPT / MoE pre-training."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from llm.data.dataset import load_token_memmap
from llm.data.dataset import sample_batch
from llm.models.config import GPTConfig
from llm.models.gpt import GPT
from llm.progress import make_progress
from llm.training.config import TrainConfig
from llm.training.device import resolve_device_and_dtype
from llm.training.trainer import configure_optimizer


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark pre-training throughput (tok/s) and VRAM."
    )
    parser.add_argument(
        "--data-bin",
        type=Path,
        default=None,
        help="Optional .bin token file. Uses synthetic random tokens if omitted.",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="moe-small",
        choices=("moe-small", "moe"),
        help="Model preset to benchmark.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Override context length.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Micro-batch size per forward/backward pass.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Number of gradient accumulation steps per optimizer step.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="Number of untimed warmup steps.",
    )
    parser.add_argument(
        "--bench-steps",
        type=int,
        default=20,
        help="Number of timed optimizer steps.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device: auto, cuda, mps, or cpu.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Precision: auto, bfloat16, float16, or float32.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile() on CUDA SM >= 8.0.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing per Transformer block.",
    )
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=4096,
        help="Token chunk size for chunked cross-entropy.",
    )
    parser.add_argument(
        "--full-logits",
        action="store_true",
        help="Compute standard full logits instead of chunked cross-entropy.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save benchmark results as JSON.",
    )
    return parser.parse_args()


def _sync(device: torch.device) -> None:
    """Synchronizes the accelerator for accurate timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _get_batch(
    data: object | None,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns a batch from memmap data or synthetic random tokens."""
    if data is not None:
        return sample_batch(data, batch_size, seq_len, device=device)  # type: ignore[arg-type]
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return x, y


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Runs warmup and timed training steps and returns summary metrics."""
    device, dtype = resolve_device_and_dtype(args.device, args.dtype)
    use_autocast = dtype != torch.float32
    use_scaler = dtype == torch.float16 and device.type == "cuda"

    gpt_config = GPTConfig.from_preset(args.model_size)
    if args.context_length is not None:
        gpt_config = dataclasses.replace(
            gpt_config, context_length=args.context_length
        )

    raw_model = GPT(gpt_config).to(device)
    if args.gradient_checkpointing:
        raw_model.gradient_checkpointing = True
    total_params, active_params = raw_model.count_parameters()

    model: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            model = torch.compile(raw_model)  # type: ignore[assignment]

    train_config = TrainConfig(
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        device=str(device),
        dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        cross_entropy_chunk_size=args.ce_chunk_size,
    )
    optimizer = configure_optimizer(raw_model, train_config, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    data = None
    if args.data_bin is not None:
        data = load_token_memmap(args.data_bin)

    model.train()
    return_logits = bool(args.full_logits)
    total_steps = args.warmup_steps + args.bench_steps
    tokens_per_step = (
        args.batch_size * args.grad_accum * gpt_config.context_length
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    elapsed_total = 0.0
    last_loss = 0.0
    t0 = time.perf_counter()
    with make_progress(
        total=total_steps,
        desc="Benchmark",
        unit="step",
    ) as pbar:
        for step in range(total_steps):
            if step == args.warmup_steps:
                _sync(device)
                t0 = time.perf_counter()

            step_start = time.perf_counter()
            for _ in range(args.grad_accum):
                x, y = _get_batch(
                    data,
                    gpt_config.vocab_size,
                    args.batch_size,
                    gpt_config.context_length,
                    device,
                )
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=dtype,
                    enabled=use_autocast,
                ):
                    _, loss = model(
                        x,
                        y,
                        return_logits=return_logits,
                        cross_entropy_chunk_size=args.ce_chunk_size,
                    )
                    assert loss is not None
                    loss = loss / args.grad_accum
                last_loss = loss.detach()
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            step_elapsed = max(time.perf_counter() - step_start, 1e-6)
            phase = "warmup" if step < args.warmup_steps else "bench"
            pbar.update(1)
            pbar.set_postfix(
                phase=phase,
                ms=f"{step_elapsed*1000:.0f}",
                tok_s=f"{tokens_per_step/step_elapsed:,.0f}",
                refresh=False,
            )

    _sync(device)
    elapsed_total = max(time.perf_counter() - t0, 1e-6)
    avg_step_ms = (elapsed_total / args.bench_steps) * 1000.0
    tok_per_sec = (tokens_per_step * args.bench_steps) / elapsed_total

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else None
    )

    hw_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else device.type.upper()
    )
    est_hours_5_9b = (5.9e9 / max(tok_per_sec, 1e-6)) / 3600.0
    results: dict[str, object] = {
        "hardware": hw_name,
        "dtype": str(dtype).replace("torch.", ""),
        "model_size": args.model_size,
        "total_params_m": round(total_params / 1e6, 2),
        "active_params_m": round(active_params / 1e6, 2),
        "context_length": gpt_config.context_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "tokens_per_step": tokens_per_step,
        "compile": args.compile,
        "gradient_checkpointing": args.gradient_checkpointing,
        "chunked_ce": not return_logits,
        "ce_chunk_size": args.ce_chunk_size,
        "data_source": str(args.data_bin) if args.data_bin else "synthetic",
        "warmup_steps": args.warmup_steps,
        "bench_steps": args.bench_steps,
        "ms_per_step": round(avg_step_ms, 2),
        "tokens_per_sec": round(tok_per_sec, 1),
        "est_hours_5_9b": round(est_hours_5_9b, 2),
        "peak_vram_gb": round(peak_vram_gb, 2) if peak_vram_gb is not None else None,
        "last_loss": round(float(last_loss.item()), 4),
    }

    print(
        f"Benchmark [{results['model_size']}] on {hw_name} ({results['dtype']}) | "
        f"T={gpt_config.context_length} B={args.batch_size}x{args.grad_accum} "
        f"({tokens_per_step:,} tok/step) | "
        f"compile={args.compile} ckpt={args.gradient_checkpointing} "
        f"chunked_ce={not return_logits}\n"
        f"  {avg_step_ms:.1f} ms/step | {tok_per_sec:,.0f} tok/s | "
        f"~{est_hours_5_9b:.1f}h / 5.9B tok | "
        + (f"peak VRAM {peak_vram_gb:.2f} GB" if peak_vram_gb is not None else "peak VRAM N/A")
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    """Entrypoint for the benchmark CLI."""
    args = _parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
