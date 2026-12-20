"""Resumable, sharded Wikipedia FR + FineWeb-2 FR streaming, BPE, and encoding.

Streams directly from HuggingFace Hub without writing multi-gigabyte JSONL
files, saves intermediate shards atomically to Google Drive every
`--shard-size` documents, and prints live throughput (docs/s, MB/s) and ETA
at every stage.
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

# Approximate article count in wikimedia/wikipedia (20231101.fr) for live ETA.
_WIKI_FR_APPROX_DOCS = 2_560_000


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


def _atomic_copy(src: Path, dst: Path, show_progress: bool = False) -> None:
    """Copies `src` to `dst` atomically via a temporary sibling file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    if not show_progress:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return

    total_bytes = src.stat().st_size
    chunk_bytes = 16 * 1024 * 1024  # 16 MB
    copied = 0
    t0 = time.perf_counter()
    last_log = t0

    with src.open("rb") as f_in, tmp.open("wb") as f_out:
        while True:
            buf = f_in.read(chunk_bytes)
            if not buf:
                break
            f_out.write(buf)
            copied += len(buf)
            now = time.perf_counter()
            if now - last_log >= 2.0 or copied == total_bytes:
                elapsed = max(now - t0, 1e-6)
                mb_s = (copied / 1e6) / elapsed
                eta = (total_bytes - copied) / max(copied / elapsed, 1e-6)
                pct = 100.0 * copied / max(total_bytes, 1)
                print(
                    f"    [Copy {src.name}] {copied/1e9:.2f}/{total_bytes/1e9:.2f} Go "
                    f"({pct:.1f}%) | {mb_s:.1f} Mo/s | ETA {_fmt_duration(eta)}",
                    flush=True,
                )
                last_log = now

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
        print(f"[1/4] Tokenizer already on Drive -> {drive_tok}", flush=True)
        shutil.copy2(drive_tok, local_tok)
        return Tokenizer.from_file(str(local_tok))

    print(
        f"[1/4] Streaming {bpe_docs:,} docs to train BPE tokenizer "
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


def _encode_wiki_shards(
    tokenizer: Tokenizer,
    drive_dir: Path,
    local_dir: Path,
    wiki_dataset: str,
    wiki_subset: str,
    split: str,
    shard_size: int,
    batch_size: int,
    log_every: int,
) -> list[Path]:
    """Encodes the entire Wikipedia FR dataset into resumable Drive shards."""
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"Tokenizer missing required EOS token {EOS_TOKEN!r}.")
    dtype = select_token_dtype(tokenizer.get_vocab_size())

    drive_shards_dir = drive_dir / "shards"
    local_shards_dir = local_dir / "shards"
    drive_shards_dir.mkdir(parents=True, exist_ok=True)
    local_shards_dir.mkdir(parents=True, exist_ok=True)

    done_marker = drive_shards_dir / ".wiki_done"
    existing = sorted(drive_shards_dir.glob("wiki_shard_*.bin"))
    if done_marker.is_file() and existing:
        print(
            f"[2/4] Wikipedia FR already complete on Drive ({len(existing)} shards)!",
            flush=True,
        )
        return existing

    first_missing = len(existing)
    skip_docs = first_missing * shard_size
    print(
        f"[2/4] Streaming & encoding full Wikipedia FR ({wiki_dataset} / {wiki_subset}, "
        f"skipping {skip_docs:,} already saved docs)...",
        flush=True,
    )

    text_iter = _stream_texts(
        wiki_dataset, wiki_subset, split, skip_docs=skip_docs
    )
    global_t0 = time.perf_counter()
    global_encoded_docs = 0
    shard_paths = list(existing)
    shard_idx = first_missing

    while True:
        local_shard = local_shards_dir / f"wiki_shard_{shard_idx:03d}.bin"
        drive_shard = drive_shards_dir / f"wiki_shard_{shard_idx:03d}.bin"

        shard_t0 = time.perf_counter()
        shard_docs = 0
        shard_tokens = 0
        next_log = log_every
        exhausted = False

        with local_shard.open("wb") as out_f:
            while shard_docs < shard_size:
                take = min(batch_size, shard_size - shard_docs)
                batch = list(itertools.islice(text_iter, take))
                if not batch:
                    exhausted = True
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

                if shard_docs >= next_log or shard_docs == shard_size:
                    elapsed = max(time.perf_counter() - global_t0, 1e-6)
                    rate = global_encoded_docs / elapsed
                    total_done = skip_docs + global_encoded_docs
                    rem_est = max(0, _WIKI_FR_APPROX_DOCS - total_done)
                    eta_est = rem_est / max(rate, 1e-6)
                    print(
                        f"  [Wiki Shard {shard_idx + 1}] "
                        f"{total_done:,}/~{_WIKI_FR_APPROX_DOCS:,} docs "
                        f"| {rate:,.0f} docs/s | {shard_tokens/1e6:.1f}M tok "
                        f"| ETA ~{_fmt_duration(eta_est)}",
                        flush=True,
                    )
                    next_log += log_every

        if shard_docs > 0:
            _atomic_copy(local_shard, drive_shard)
            local_shard.unlink(missing_ok=True)
            shard_paths.append(drive_shard)
            print(
                f"  [Saved] {drive_shard.name} -> Drive "
                f"({shard_tokens/1e6:.1f}M tokens in "
                f"{_fmt_duration(time.perf_counter() - shard_t0)}).",
                flush=True,
            )
            shard_idx += 1
        else:
            local_shard.unlink(missing_ok=True)

        if exhausted:
            break

    done_marker.write_text(f"{len(shard_paths)} shards\n", encoding="utf-8")
    print(
        f"[2/4] Wikipedia FR complete ({len(shard_paths)} shards).",
        flush=True,
    )
    return shard_paths


def _encode_fineweb_shards(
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
    """Encodes FineWeb-2 FR into resumable Drive-backed binary shards."""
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
        drive_shards_dir / f"fw_shard_{idx:03d}.bin" for idx in range(num_shards)
    ]

    first_missing = 0
    while first_missing < num_shards and shard_paths[first_missing].is_file():
        first_missing += 1

    if first_missing == num_shards:
        print(
            f"[3/4] All {num_shards} FineWeb-2 shards already present on Drive!",
            flush=True,
        )
        return shard_paths

    skip_docs = first_missing * shard_size
    remaining_docs = num_samples - skip_docs
    print(
        f"[3/4] Encoding FineWeb-2 shards {first_missing + 1}/{num_shards}..{num_shards} "
        f"({remaining_docs:,} docs remaining, skipping {skip_docs:,} already "
        "saved on Drive)...",
        flush=True,
    )

    text_iter = _stream_texts(
        dataset_name, subset_name, split, skip_docs=skip_docs
    )
    global_t0 = time.perf_counter()
    global_encoded_docs = 0

    for shard_idx in range(first_missing, num_shards):
        target_docs = min(shard_size, num_samples - shard_idx * shard_size)
        local_shard = local_shards_dir / f"fw_shard_{shard_idx:03d}.bin"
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

                if shard_docs >= next_log or shard_docs == target_docs:
                    elapsed_total = max(time.perf_counter() - global_t0, 1e-6)
                    rate = global_encoded_docs / elapsed_total
                    eta_shard = (target_docs - shard_docs) / max(rate, 1e-6)
                    eta_total = (remaining_docs - global_encoded_docs) / max(
                        rate, 1e-6
                    )
                    print(
                        f"  [FineWeb {shard_idx + 1}/{num_shards}] "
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


def _interleave_shards(
    wiki_shards: list[Path],
    fw_shards: list[Path],
) -> list[Path]:
    """Interleaves Wikipedia and FineWeb shards evenly across the corpus."""
    if not wiki_shards:
        return fw_shards
    if not fw_shards:
        return wiki_shards

    merged: list[Path] = []
    n_wiki = len(wiki_shards)
    n_fw = len(fw_shards)
    w_idx = 0
    f_idx = 0
    while w_idx < n_wiki or f_idx < n_fw:
        if f_idx < n_fw and (
            w_idx >= n_wiki or (f_idx / n_fw) <= (w_idx / n_wiki)
        ):
            merged.append(fw_shards[f_idx])
            f_idx += 1
        else:
            merged.append(wiki_shards[w_idx])
            w_idx += 1
    return merged


def _assemble_train_val(
    shard_paths: list[Path],
    drive_dir: Path,
    local_dir: Path,
    dtype: np.dtype,
    val_ratio: float,
) -> None:
    """Streams all shards into train.bin and val.bin with live progress & ETA."""
    itemsize = dtype.itemsize
    total_tokens = sum(p.stat().st_size // itemsize for p in shard_paths)
    split_idx = int((1.0 - val_ratio) * total_tokens)
    val_tokens = total_tokens - split_idx

    print(
        f"[4/4] Assembling {total_tokens/1e9:.2f}B tokens "
        f"({len(shard_paths)} shards) into train ({split_idx/1e9:.2f}B) "
        f"and val ({val_tokens/1e6:.1f}M)...",
        flush=True,
    )
    local_train = local_dir / "train.bin"
    local_val = local_dir / "val.bin"
    chunk_tokens = 16_000_000
    written = 0
    t0 = time.perf_counter()

    with local_train.open("wb") as train_f, local_val.open("wb") as val_f:
        for idx, shard_path in enumerate(shard_paths, start=1):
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

            elapsed = max(time.perf_counter() - t0, 1e-6)
            tok_s = written / elapsed
            eta = (total_tokens - written) / max(tok_s, 1e-6)
            print(
                f"  [Assemble {idx}/{len(shard_paths)}] "
                f"{written/1e9:.2f}/{total_tokens/1e9:.2f}B tok "
                f"({100*written/total_tokens:.1f}%) | "
                f"{(tok_s * itemsize)/1e6:.1f} Mo/s | ETA {_fmt_duration(eta)}",
                flush=True,
            )

    print("  [4/4] Copying train.bin & val.bin to Google Drive...", flush=True)
    _atomic_copy(local_train, drive_dir / "train.bin", show_progress=True)
    _atomic_copy(local_val, drive_dir / "val.bin", show_progress=True)
    print(
        f"[Done] Corpus ready on Drive & local SSD ({local_train}, {local_val}).",
        flush=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable sharded Wikipedia FR + FineWeb-2 FR data preparation."
    )
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--subset", type=str, default="fra_Latn")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--wiki-dataset", type=str, default="wikimedia/wikipedia")
    parser.add_argument("--wiki-subset", type=str, default="20231101.fr")
    parser.add_argument(
        "--skip-wiki",
        action="store_true",
        help="Skip Wikipedia FR and encode only FineWeb-2.",
    )
    parser.add_argument("--num-samples", type=int, default=6_000_000)
    parser.add_argument("--shard-size", type=int, default=250_000)
    parser.add_argument("--bpe-docs", type=int, default=50_000)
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
    wiki_shards: list[Path] = []
    if not args.skip_wiki:
        wiki_shards = _encode_wiki_shards(
            tokenizer=tokenizer,
            drive_dir=args.drive_dir,
            local_dir=args.local_dir,
            wiki_dataset=args.wiki_dataset,
            wiki_subset=args.wiki_subset,
            split=args.split,
            shard_size=args.shard_size,
            batch_size=args.batch_size,
            log_every=args.log_every,
        )
    fw_shards = _encode_fineweb_shards(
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
    all_shards = _interleave_shards(wiki_shards, fw_shards)
    dtype = select_token_dtype(tokenizer.get_vocab_size())
    _assemble_train_val(
        shard_paths=all_shards,
        drive_dir=args.drive_dir,
        local_dir=args.local_dir,
        dtype=dtype,
        val_ratio=args.val_ratio,
    )


if __name__ == "__main__":
    main()
