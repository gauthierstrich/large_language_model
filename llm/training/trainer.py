"""Pre-training loop, optimizer configuration, and checkpointing."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from llm.training.config import TrainConfig
from llm.training.device import resolve_device_and_dtype
from llm.training.scheduler import get_lr

logger = logging.getLogger(__name__)

_CKPT_PATTERN = re.compile(r"^ckpt_step_(\d+)\.pt$")


def find_latest_checkpoint(checkpoint_dir: Path | str) -> Path | None:
    """Returns the checkpoint with the highest step number in `checkpoint_dir`.

    Args:
        checkpoint_dir: Directory containing `ckpt_step_<N>.pt` files.

    Returns:
        Path to the latest checkpoint file, or `None` if none exist.
    """
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return None

    latest_step = -1
    latest_path: Path | None = None
    for path in ckpt_dir.iterdir():
        match = _CKPT_PATTERN.match(path.name)
        if match and path.is_file():
            step = int(match.group(1))
            if step > latest_step:
                latest_step = step
                latest_path = path
    return latest_path


def configure_optimizer(
    model: nn.Module,
    config: TrainConfig,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """Creates an AdamW optimizer with decoupled weight decay.

    Weight decay is applied only to 2D+ weight tensors (linear projections and
    embeddings) and disabled for 1D parameters (normalization scales and
    biases). Enables `fused=True` automatically on CUDA devices.

    Args:
        model: The PyTorch model to optimize.
        config: Training configuration specifying `learning_rate`,
            `weight_decay`, and `betas`.
        device: Optional target device used to enable fused CUDA kernels.

    Returns:
        A configured `torch.optim.AdamW` instance.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    decay_params = [p for p in params if p.dim() >= 2]
    nodecay_params = [p for p in params if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device is not None and device.type == "cuda"
    return torch.optim.AdamW(
        optim_groups,
        lr=config.learning_rate,
        betas=config.betas,
        fused=use_fused,
    )


class Trainer:
    """Manages mixed-precision pre-training, evaluation, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainConfig,
        compile_model: bool = False,
    ) -> None:
        """Initializes the trainer, optimizer, and mixed-precision state.

        Args:
            model: Language model returning `(logits, loss)` when given
                `(inputs, targets)`.
            train_loader: DataLoader yielding `(inputs, targets)` batches for
                training.
            val_loader: DataLoader yielding `(inputs, targets)` batches for
                validation.
            config: Training hyperparameters and runtime settings.
            compile_model: Whether to wrap `model` with `torch.compile` on CUDA.
        """
        self.config = config
        self.device, self.dtype = resolve_device_and_dtype(
            config.device, config.dtype
        )
        self.raw_model = model.to(self.device)
        if config.gradient_checkpointing and hasattr(
            self.raw_model, "gradient_checkpointing"
        ):
            self.raw_model.gradient_checkpointing = True
            logger.info("Enabled gradient checkpointing.")
        if compile_model and self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            if major >= 8:
                logger.info("Compiling model with torch.compile(dynamic=True)...")
                self.model: nn.Module = torch.compile(  # type: ignore[assignment]
                    self.raw_model, dynamic=True
                )
            else:
                logger.warning(
                    "Skipping torch.compile() on GPU with compute capability "
                    "%d.x (recommended for SM >= 8.0 such as L4/A100).",
                    major,
                )
                self.model = self.raw_model
        else:
            self.model = self.raw_model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = configure_optimizer(
            self.raw_model, config, device=self.device
        )

        self.non_blocking = self.device.type == "cuda"
        self.use_autocast = self.dtype != torch.float32
        use_scaler = self.dtype == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    @torch.no_grad()
    def evaluate(self, num_batches: int = 10) -> dict[str, float]:
        """Estimates mean train and validation loss over `num_batches`.

        Args:
            num_batches: Maximum number of batches to evaluate per split.

        Returns:
            Dictionary mapping `'train'` and `'val'` to their mean losses.
        """
        self.model.eval()
        results: dict[str, float] = {}
        splits = (("train", self.train_loader), ("val", self.val_loader))

        for name, loader in splits:
            losses: list[float] = []
            for i, (x, y) in enumerate(loader):
                if i >= num_batches:
                    break
                x = x.to(self.device, non_blocking=self.non_blocking)
                y = y.to(self.device, non_blocking=self.non_blocking)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.dtype,
                    enabled=self.use_autocast,
                ):
                    _, loss = self.model(
                        x,
                        y,
                        return_logits=False,
                        cross_entropy_chunk_size=self.config.cross_entropy_chunk_size,
                    )
                losses.append(loss.item())
            if losses:
                results[name] = sum(losses) / len(losses)

        self.model.train()
        return results

    def save_checkpoint(self, step: int) -> Path:
        """Saves model, optimizer, and config state to `checkpoint_dir`.

        Args:
            step: Current optimizer step index.

        Returns:
            Path to the written checkpoint file.
        """
        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"ckpt_step_{step}.pt"
        tmp_path = ckpt_dir / f".ckpt_step_{step}.pt.tmp"

        payload = {
            "model_state_dict": self.raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "step": step,
            "train_config": self.config,
            "model_config": getattr(self.raw_model, "config", None),
        }
        # Atomic write prevents corrupted checkpoints if Colab disconnects.
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        logger.info("Saved checkpoint at step %d to %s.", step, ckpt_path)

        if self.config.keep_last_checkpoints is not None:
            self._prune_old_checkpoints(ckpt_dir, self.config.keep_last_checkpoints)

        return ckpt_path

    @staticmethod
    def _prune_old_checkpoints(ckpt_dir: Path, keep_last: int) -> None:
        """Removes oldest checkpoints beyond `keep_last` in `ckpt_dir`."""
        checkpoints: list[tuple[int, Path]] = []
        for path in ckpt_dir.iterdir():
            match = _CKPT_PATTERN.match(path.name)
            if match and path.is_file():
                checkpoints.append((int(match.group(1)), path))
        checkpoints.sort(key=lambda item: item[0])
        for _, old_path in checkpoints[:-keep_last]:
            old_path.unlink(missing_ok=True)
            logger.info("Pruned old checkpoint %s.", old_path)

    def load_checkpoint(self, checkpoint_path: Path | str) -> int:
        """Restores model, optimizer, and scaler state from a checkpoint.

        Args:
            checkpoint_path: Path to a `.pt` checkpoint saved by
                `save_checkpoint`.

        Returns:
            The next optimizer step index (`saved_step + 1`) to resume from.

        Raises:
            FileNotFoundError: If `checkpoint_path` does not exist.
        """
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        payload = torch.load(
            path, map_location=self.device, weights_only=False
        )
        self.raw_model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scaler_state_dict" in payload:
            self.scaler.load_state_dict(payload["scaler_state_dict"])

        next_step = int(payload["step"]) + 1
        logger.info(
            "Loaded checkpoint from %s (resuming at step %d).", path, next_step
        )
        return next_step

    @staticmethod
    def _format_eta(seconds: float) -> str:
        """Formats remaining seconds as `HHh MMm SSs` or `MMm SSs`."""
        secs = max(0, int(seconds))
        hours, rem = divmod(secs, 3600)
        minutes, secs = divmod(rem, 60)
        if hours > 0:
            return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
        return f"{minutes:02d}m {secs:02d}s"

    def train(self, start_step: int = 0) -> None:
        """Runs the main training loop until `config.max_steps`.

        Args:
            start_step: Initial optimizer step index (for resuming runs).
        """
        self.model.train()
        train_iter = iter(self.train_loader)
        accum_steps = self.config.gradient_accumulation_steps

        last_saved_step = -1
        run_start = time.perf_counter()
        for step in range(start_step, self.config.max_steps):
            step_start = time.perf_counter()
            lr = get_lr(step, self.config)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            accum_loss = torch.zeros(
                (), device=self.device, dtype=torch.float32
            )
            tokens_this_step = 0
            for _ in range(accum_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    x, y = next(train_iter)

                tokens_this_step += x.numel()
                x = x.to(self.device, non_blocking=self.non_blocking)
                y = y.to(self.device, non_blocking=self.non_blocking)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.dtype,
                    enabled=self.use_autocast,
                ):
                    _, loss = self.model(
                        x,
                        y,
                        return_logits=False,
                        cross_entropy_chunk_size=self.config.cross_entropy_chunk_size,
                    )
                    loss = loss / accum_steps
                accum_loss = accum_loss + loss.detach()
                self.scaler.scale(loss).backward()

            if self.config.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.raw_model.parameters(), self.config.grad_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            if step % self.config.log_interval == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                now = time.perf_counter()
                elapsed = max(now - step_start, 1e-6)
                tok_per_sec = tokens_this_step / elapsed
                steps_done = step - start_step + 1
                steps_remaining = max(0, self.config.max_steps - 1 - step)
                avg_step_time = (now - run_start) / steps_done
                eta_str = self._format_eta(avg_step_time * steps_remaining)
                pct = 100.0 * (step + 1) / self.config.max_steps
                logger.info(
                    "step %d/%d (%.1f%%) | loss %.4f | lr %.2e | "
                    "%.0f ms/step | %.0f tok/s | ETA %s",
                    step,
                    self.config.max_steps,
                    pct,
                    accum_loss.item(),
                    lr,
                    elapsed * 1000.0,
                    tok_per_sec,
                    eta_str,
                )

            if step % self.config.eval_interval == 0:
                metrics = self.evaluate()
                train_loss = metrics.get("train", float("nan"))
                val_loss = metrics.get("val", float("nan"))
                logger.info(
                    "eval step %d | train_loss %.4f | val_loss %.4f | lr %.2e",
                    step,
                    train_loss,
                    val_loss,
                    lr,
                )

            if step > 0 and step % self.config.save_interval == 0:
                self.save_checkpoint(step)
                last_saved_step = step

        # Guarantee final evaluation and checkpoint at the end of training.
        final_step = self.config.max_steps - 1
        if start_step <= final_step and last_saved_step != final_step:
            metrics = self.evaluate()
            logger.info(
                "final eval step %d | train_loss %.4f | val_loss %.4f",
                final_step,
                metrics.get("train", float("nan")),
                metrics.get("val", float("nan")),
            )
            self.save_checkpoint(final_step)
