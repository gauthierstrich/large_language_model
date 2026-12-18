"""Remote pre-training orchestrator executed on a Google Colab GPU VM.

Intended to be invoked from a local machine via the Google Colab CLI:
    colab exec -s llm-gpt2 -f scripts/colab_remote_train.py

Prerequisites on the Colab session:
    1. A GPU runtime (A100, L4, or T4) allocated with `colab new`.
    2. Google Drive mounted at `/content/drive` with `colab drivemount`.

Optional environment variables (pass via `colab exec --env KEY=VAL`):
    - NUM_SAMPLES: Number of FineWeb-2 documents if corpus needs creation (default: 2000000).
    - MAX_STEPS: Total optimizer steps (default: 40000).
    - WARMUP_STEPS: Linear warmup steps (default: 1000).
    - EVAL_INTERVAL: Steps between validation evals (default: 250).
    - SAVE_INTERVAL: Steps between checkpoints on Drive (default: 500).
    - LOG_INTERVAL: Steps between progress logs (default: 20).
    - KEEP_CHECKPOINTS: Optional max checkpoints to keep (default: empty = keep all).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/gauthierstrich/large_language_model.git"
REPO_DIR = Path("/content/large_language_model")
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_DATA_DIR = DRIVE_ROOT / "llm_data_gpt2"
LOCAL_DATA_DIR = Path("/content/data")
CHECKPOINT_DIR = DRIVE_ROOT / "llm_runs/run_gpt2_124m/checkpoints"
REQUIRED_DATA_FILES = ("train.bin", "val.bin", "tokenizer.json")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    """Runs a subprocess command with live stdout/stderr streaming."""
    print(f"\n[colab-train] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _sync_repo() -> None:
    """Clones or updates the GitHub repository and installs the package."""
    if REPO_DIR.is_dir():
        _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
    else:
        _run(["git", "clone", REPO_URL, str(REPO_DIR)])
    _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR)])


def _prepare_or_copy_data(num_samples: int) -> None:
    """Ensures tokenized corpus exists on Drive and copies it to local SSD."""
    DRIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    data_ready_on_drive = all(
        (DRIVE_DATA_DIR / name).is_file() for name in REQUIRED_DATA_FILES
    )
    if not data_ready_on_drive:
        print(
            f"[colab-train] Data missing on Drive -> streaming {num_samples:,} "
            "FineWeb-2 French documents with Drive shard checkpoints...",
            flush=True,
        )
        _run(
            [
                sys.executable,
                "-u",
                "scripts/prepare_fineweb_resumable.py",
                "--num-samples",
                str(num_samples),
                "--shard-size",
                "250000",
                "--bpe-docs",
                "25000",
                "--val-ratio",
                "0.01",
                "--drive-dir",
                str(DRIVE_DATA_DIR),
                "--local-dir",
                str(LOCAL_DATA_DIR),
            ],
            cwd=REPO_DIR,
        )
    else:
        print(
            "[colab-train] Corpus found on Drive -> copying to local SSD "
            f"({LOCAL_DATA_DIR})...",
            flush=True,
        )
        for name in REQUIRED_DATA_FILES:
            dst = LOCAL_DATA_DIR / name
            src = DRIVE_DATA_DIR / name
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)


def _select_gpu_config() -> tuple[int, int, bool]:
    """Selects (batch_size, grad_accum, use_compile) for the allocated GPU."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected on this Colab VM. Provision with "
            "`colab new -s <name> --gpu A100` (or L4 / T4)."
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    major, minor = torch.cuda.get_device_capability(0)

    if vram_gb >= 70:  # A100 80 GB
        batch_size, grad_accum = 32, 2
    elif vram_gb >= 35:  # A100 40 GB
        batch_size, grad_accum = 16, 4
    elif vram_gb >= 20:  # L4 24 GB
        batch_size, grad_accum = 8, 8
    else:  # T4 16 GB
        batch_size, grad_accum = 4, 16

    use_compile = major >= 8
    print(
        f"[colab-train] GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, SM {major}.{minor}) "
        f"-> batch_size={batch_size}, grad_accum={grad_accum} (65,536 tok/step), "
        f"compile={use_compile}",
        flush=True,
    )
    return batch_size, grad_accum, use_compile


def main() -> None:
    """Runs end-to-end sync, data setup, and resumable GPT-2 pre-training."""
    if not DRIVE_ROOT.is_dir():
        raise RuntimeError(
            f"Google Drive is not mounted at {DRIVE_ROOT}. "
            "Run `colab drivemount -s <session>` first."
        )

    num_samples = int(os.environ.get("NUM_SAMPLES", "2000000"))
    max_steps = os.environ.get("MAX_STEPS", "40000")
    warmup_steps = os.environ.get("WARMUP_STEPS", "1000")
    eval_interval = os.environ.get("EVAL_INTERVAL", "250")
    save_interval = os.environ.get("SAVE_INTERVAL", "500")
    log_interval = os.environ.get("LOG_INTERVAL", "20")
    keep_checkpoints = os.environ.get("KEEP_CHECKPOINTS", "").strip()

    _sync_repo()
    _prepare_or_copy_data(num_samples)
    batch_size, grad_accum, use_compile = _select_gpu_config()

    cmd = [
        sys.executable,
        "scripts/train.py",
        "--model-size",
        "gpt2",
        "--train-bin",
        str(LOCAL_DATA_DIR / "train.bin"),
        "--val-bin",
        str(LOCAL_DATA_DIR / "val.bin"),
        "--checkpoint-dir",
        str(CHECKPOINT_DIR),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--max-steps",
        max_steps,
        "--warmup-steps",
        warmup_steps,
        "--log-interval",
        log_interval,
        "--eval-interval",
        eval_interval,
        "--save-interval",
        save_interval,
        "--num-workers",
        "2",
        "--device",
        "auto",
        "--dtype",
        "auto",
        "--resume",
        "auto",
    ]
    if use_compile:
        cmd.append("--compile")
    if keep_checkpoints:
        cmd.extend(["--keep-checkpoints", keep_checkpoints])

    _run(cmd, cwd=REPO_DIR)


if __name__ == "__main__":
    main()
