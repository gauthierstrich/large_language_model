"""Resumable, sharded FineWeb-2 streaming, BPE training, and binary encoding.

Streams directly from HuggingFace Hub without writing a multi-gigabyte JSONL
file, saves intermediate shards atomically to Google Drive every `--shard-size`
documents, and prints live throughput and ETA every `--log-every` documents.
"""

from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path
import shutil
import time

from datasets import load_dataset
import numpy as np
from tokenizers import Tokenizer
from tokenizers import decoders
from tokenizers import models
from tokenizers import pre_tokenizers
from tokenizers import trainers

from llm.data.tokenizer import EOS_TOKEN
from llm.data.tokenizer import SPECIAL_TOKENS
from llm.data.tokenizer import select_token_dtype


def _fmt_duration(seconds: float) -> str:
    """Formats seconds into a compact human-readable duration."""
    secs = max(0, int(seconds))
    mins, secs = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h{mins:02d}m{secs:02d}s"
    if mins > 0:
        return f"{mins}m{secs:02d}s"
    return f"{secs}s"


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copies `src` to `dst` atomically via a temporary sibling file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _stream_texts(
    dataset_name: str,
    subset_name: str,
    split: str,
    skip_docs: int = 0,
):
    """Yields non-empty document texts from a streaming HuggingFace dataset."""
    stream_ds = load_dataset(
        dataset_name,
        name=subset_name,
        split=split,
        streaming=True,
    )
    if skip_docs > 0:
        stream_ds = stream_ds.skip(skip_docs)
    for sample in stream_ds:
        text = sample.get("text", "")
        if text:
            yield text


def _ensure_tokenizer(
    drive_dir: Path,
    local_dir: Path,
    dataset_name: str,
    subset_name: str,
    split: str,
    bpe_docs: int,
    vocab_size: int,
) -> Tokenizer:
    """Loads tokenizer from Drive or trains a fresh BPE tokenizer on `bpe_docs`."""
    drive_tok = drive_dir / "tokenizer.json"
    local_tok = local_dir / "tokenizer.json"

    if drive_tok.is_file():
        print(f"[1/3] Tokenizer already on Drive -> {drive_tok}", flush=True)
        shutil.copy2(drive_tok, local_tok)
        return Tokenizer.from_file(str(local_tok))

    print(
        f"[1/3] Streaming {bpe_docs:,} docs to train BPE tokenizer "
        f"(vocab_size={vocab_size:,})...",
        flush=True,
    )
    t0 = time.perf_counter()
    texts: list[str] = []
    for i, text in enumerate(
        itertools.islice(
            _stream_texts(dataset_name, subset_name, split), bpe_docs
        ),
        start=1,
    ):
        texts.append(text)
        if i % 5_000 == 0 or i == bpe_docs:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            rate = i / elapsed
            eta = (bpe_docs - i) / max(rate, 1e-6)
            print(
                f"  [BPE fetch] {i:,}/{bpe_docs:,} docs ({100*i/bpe_docs:.1f}%) "
                f"| {rate:,.0f} docs/s | ETA {_fmt_duration(eta)}",
                flush=True,
            )

    print(
        f"  [BPE train] Training Byte-Level BPE on {len(texts):,} docs "
        "(usually 1-2 min)...",
        flush=True,
    )
    t_bpe = time.perf_counter()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        min_frequency=2,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    del texts

    local_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(local_tok))
    _atomic_copy(local_tok, drive_tok)
    print(
        f"  [BPE done] Saved tokenizer (vocab={tokenizer.get_vocab_size():,}) "
        f"to Drive in {_fmt_duration(time.perf_counter() - t_bpe)}.",
        flush=True,
    )
    return tokenizer


def _encode_shards(
    tokenizer: Tokenizer,
    drive_dir: Path,
    local_dir: Path,
    dataset_name: str,
    subset_name: str,
    split: str,
    num_samples: int,
    shard_size: int,
    batch_size: int,
    log_every: int,
) -> list[Path]:
    """Encodes the corpus into resumable Drive-backed binary shards."""
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"Tokenizer missing required EOS token {EOS_TOKEN!r}.")
    dtype = select_token_dtype(tokenizer.get_vocab_size())

    drive_shards_dir = drive_dir / "shards"
    local_shards_dir = local_dir / "shards"
    drive_shards_dir.mkdir(parents=True, exist_ok=True)
    local_shards_dir.mkdir(parents=True, exist_ok=True)

    num_shards = (num_samples + shard_size - 1) // shard_size
    shard_paths = [
        drive_shards_dir / f"shard_{idx:03d}.bin" for idx in range(num_shards)
    ]

    first_missing = 0
    while first_missing < num_shards and shard_paths[first_missing].is_file():
        first_missing += 1

    if first_missing == num_shards:
        print(
            f"[2/3] All {num_shards} shards already present on Drive!",
            flush=True,
        )
        return shard_paths

    skip_docs = first_missing * shard_size
    remaining_docs = num_samples - skip_docs
    print(
        f"[2/3] Encoding shards {first_missing + 1}/{num_shards}..{num_shards} "
        f"({remaining_docs:,} docs remaining, skipping {skip_docs:,} already "
        "saved on Drive)...",
        flush=True,
    )

    text_iter = _stream_texts(
        dataset_name, subset_name, split, skip_docs=skip_docs
    )
    global_t0 = time.perf_counter()
    global_encoded_docs = 0
    global_tokens = 0

    for shard_idx in range(first_missing, num_shards):
        target_docs = min(shard_size, num_samples - shard_idx * shard_size)
        local_shard = local_shards_dir / f"shard_{shard_idx:03d}.bin"
        drive_shard = shard_paths[shard_idx]

        shard_t0 = time.perf_counter()
        shard_docs = 0
        shard_tokens = 0
        next_log = log_every

        with local_shard.open("wb") as out_f:
            while shard_docs < target_docs:
                take = min(batch_size, target_docs - shard_docs)
                batch = list(itertools.islice(text_iter, take))
                if not batch:
                    break
                encodings = tokenizer.encode_batch(batch)
                chunk_ids: list[int] = []
                for enc in encodings:
                    chunk_ids.extend(enc.ids)
                    chunk_ids.append(eos_id)
                np.asarray(chunk_ids, dtype=dtype).tofile(out_f)

                n_batch = len(batch)
                shard_docs += n_batch
                global_encoded_docs += n_batch
                shard_tokens += len(chunk_ids)
                global_tokens += len(chunk_ids)

                if shard_docs >= next_log or shard_docs == target_docs:
                    elapsed_total = max(time.perf_counter() - global_t0, 1e-6)
                    rate = global_encoded_docs / elapsed_total
                    eta_shard = (target_docs - shard_docs) / max(rate, 1e-6)
                    eta_total = (remaining_docs - global_encoded_docs) / max(
                        rate, 1e-6
                    )
                    print(
                        f"  [Shard {shard_idx + 1}/{num_shards}] "
                        f"{shard_docs:,}/{target_docs:,} docs "
                        f"({100*shard_docs/target_docs:.1f}%) | "
                        f"{rate:,.0f} docs/s | {shard_tokens/1e6:.1f}M tok | "
                        f"ETA shard {_fmt_duration(eta_shard)} | "
                        f"ETA total {_fmt_duration(eta_total)}",
                        flush=True,
                    )
                    next_log += log_every

        _atomic_copy(local_shard, drive_shard)
        local_shard.unlink(missing_ok=True)
        print(
            f"  [Saved] {drive_shard.name} -> Drive "
            f"({shard_tokens/1e6:.1f}M tokens in "
            f"{_fmt_duration(time.perf_counter() - shard_t0)}).",
            flush=True,
        )

    return shard_paths


def _assemble_train_val(
    shard_paths: list[Path],
    drive_dir: Path,
    local_dir: Path,
    dtype: np.dtype,
    val_ratio: float,
) -> None:
    """Streams all shards into train.bin and val.bin locally and on Drive."""
    itemsize = dtype.itemsize
    total_tokens = sum(p.stat().st_size // itemsize for p in shard_paths)
    split_idx = int((1.0 - val_ratio) * total_tokens)
    val_tokens = total_tokens - split_idx

    print(
        f"[3/3] Assembling {total_tokens:,} tokens into train ({split_idx:,}) "
        f"and val ({val_tokens:,})...",
        flush=True,
    )
    local_train = local_dir / "train.bin"
    local_val = local_dir / "val.bin"
    chunk_tokens = 16_000_000
    written = 0

    with local_train.open("wb") as train_f, local_val.open("wb") as val_f:
        for shard_path in shard_paths:
            arr = np.memmap(shard_path, dtype=dtype, mode="r")
            n = len(arr)
            for start in range(0, n, chunk_tokens):
                end = min(start + chunk_tokens, n)
                chunk = np.asarray(arr[start:end], dtype=dtype)
                c_len = len(chunk)
                if written + c_len <= split_idx:
                    chunk.tofile(train_f)
                elif written >= split_idx:
                    chunk.tofile(val_f)
                else:
                    cut = split_idx - written
                    chunk[:cut].tofile(train_f)
                    chunk[cut:].tofile(val_f)
                written += c_len
            del arr

    print("  [3/3] Copying train.bin & val.bin to Google Drive...", flush=True)
    _atomic_copy(local_train, drive_dir / "train.bin")
    _atomic_copy(local_val, drive_dir / "val.bin")
    print(
        f"[Done] Corpus ready on Drive & local SSD ({local_train}, {local_val}).",
        flush=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable sharded FineWeb-2 data preparation."
    )
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--subset", type=str, default="fra_Latn")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--num-samples", type=int, default=2_000_000)
    parser.add_argument("--shard-size", type=int, default=250_000)
    parser.add_argument("--bpe-docs", type=int, default=25_000)
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--log-every", type=int, default=25_000)
    parser.add_argument("--drive-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.drive_dir.mkdir(parents=True, exist_ok=True)
    args.local_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _ensure_tokenizer(
        drive_dir=args.drive_dir,
        local_dir=args.local_dir,
        dataset_name=args.dataset,
        subset_name=args.subset,
        split=args.split,
        bpe_docs=args.bpe_docs,
        vocab_size=args.vocab_size,
    )
    shard_paths = _encode_shards(
        tokenizer=tokenizer,
        drive_dir=args.drive_dir,
        local_dir=args.local_dir,
        dataset_name=args.dataset,
        subset_name=args.subset,
        split=args.split,
        num_samples=args.num_samples,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        log_every=args.log_every,
    )
    dtype = select_token_dtype(tokenizer.get_vocab_size())
    _assemble_train_val(
        shard_paths=shard_paths,
        drive_dir=args.drive_dir,
        local_dir=args.local_dir,
        dtype=dtype,
        val_ratio=args.val_ratio,
    )


if __name__ == "__main__":
    main()
