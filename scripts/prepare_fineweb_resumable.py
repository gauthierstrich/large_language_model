"""Resumable, sharded Wikipedia FR + FineWeb-2 FR streaming, BPE, and encoding.

Streams directly from HuggingFace Hub without writing multi-gigabyte JSONL
files, saves intermediate shards atomically to Google Drive every
`--shard-size` documents, and prints live throughput (docs/s, MB/s) and ETA
at every stage.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import re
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
from llm.progress import format_duration
from llm.progress import make_progress
from llm.progress import progress_write

# Exact article count in OpenLLM-France/wikipedia (fr / 20240201) for live ETA.
_WIKI_FR_APPROX_DOCS = 2_647_717

_FR_MONTHS = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|"
    "août|aout|septembre|octobre|novembre|décembre|decembre"
)
_DATE_HOLE_RE = re.compile(
    r"\b(?:[Ll]e|[Ee]n|[Dd]u|[Aa]u|[Dd]epuis\s+le|[Jj]usqu['\u2019]au|"
    r"[Nn]é(?:e)?\s+le|[Mm]ort(?:e)?\s+le|[Dd]écédé(?:e)?\s+le)\s+"
    r"(?:[,;:)]|\.(?!\w))"
)
_FULL_DATE_RE = re.compile(
    rf"\b\d{{1,2}}(?:er)?\s+(?:{_FR_MONTHS})\s+\d{{3,4}}\b",
    re.IGNORECASE,
)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")


def _clean_text(text: str) -> str:
    """Normalizes non-breaking spaces and excessive blank lines."""
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_WS_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _fmt_duration(seconds: float) -> str:
    """Formats seconds into a compact human-readable duration."""
    return format_duration(seconds)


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

    with (
        src.open("rb") as f_in,
        tmp.open("wb") as f_out,
        make_progress(
            total=total_bytes,
            desc=f"Copy {src.name}",
            unit="B",
            unit_scale=True,
        ) as pbar,
    ):
        while True:
            buf = f_in.read(chunk_bytes)
            if not buf:
                break
            f_out.write(buf)
            pbar.update(len(buf))

    os.replace(tmp, dst)


def _stream_texts(
    dataset_name: str,
    subset_name: str,
    split: str,
    skip_docs: int = 0,
    min_chars: int = 0,
    clean: bool = True,
    raw_counter: list[int] | None = None,
):
    """Yields cleaned, non-empty document texts from a streaming HF dataset."""
    stream_ds = load_dataset(
        dataset_name,
        name=subset_name,
        split=split,
        streaming=True,
    )
    if skip_docs > 0:
        stream_ds = stream_ds.skip(skip_docs)
    for sample in stream_ds:
        if raw_counter is not None:
            raw_counter[0] += 1
        text = sample.get("text", "")
        if not text:
            continue
        if clean:
            text = _clean_text(text)
        if len(text) >= min_chars:
            yield text


def _load_raw_skip(progress_path: Path, expected_shards: int, fallback: int) -> int:
    """Loads exact raw-doc offset for resumable streaming, or returns fallback."""
    if progress_path.is_file():
        try:
            state = json.loads(progress_path.read_text(encoding="utf-8"))
            if int(state.get("shards", -1)) == expected_shards:
                return int(state["raw_docs_consumed"])
        except (ValueError, KeyError, OSError):
            pass
    return fallback


def _save_raw_skip(progress_path: Path, shards: int, raw_docs_consumed: int) -> None:
    """Atomically persists the exact raw-doc offset after saving a shard."""
    tmp = progress_path.parent / f".{progress_path.name}.tmp"
    payload = {"shards": shards, "raw_docs_consumed": raw_docs_consumed}
    tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    os.replace(tmp, progress_path)


def _ensure_tokenizer(
    drive_dir: Path,
    local_dir: Path,
    dataset_name: str,
    subset_name: str,
    split: str,
    bpe_docs: int,
    vocab_size: int,
    wiki_dataset: str | None = None,
    wiki_subset: str | None = None,
    min_chars: int = 150,
) -> Tokenizer:
    """Loads tokenizer from Drive or trains a fresh BPE tokenizer on a corpus mix."""
    drive_tok = drive_dir / "tokenizer.json"
    local_tok = local_dir / "tokenizer.json"

    if drive_tok.is_file():
        print(f"[1/4] Tokenizer already on Drive -> {drive_tok}", flush=True)
        if drive_tok.resolve() != local_tok.resolve():
            shutil.copy2(drive_tok, local_tok)
        return Tokenizer.from_file(str(local_tok))

    use_wiki_mix = bool(wiki_dataset and wiki_subset)
    fw_quota = bpe_docs // 2 if use_wiki_mix else bpe_docs
    wiki_quota = bpe_docs - fw_quota if use_wiki_mix else 0

    print(
        f"[1/4] Streaming {bpe_docs:,} docs to train BPE tokenizer "
        f"(vocab_size={vocab_size:,} | wiki={wiki_quota:,}, fw={fw_quota:,})...",
        flush=True,
    )
    t0 = time.perf_counter()
    texts: list[str] = []
    sources: list[tuple[str, str, str, int]] = [
        (dataset_name, subset_name, "FineWeb", fw_quota)
    ]
    if use_wiki_mix and wiki_dataset and wiki_subset:
        sources.insert(0, (wiki_dataset, wiki_subset, "Wiki", wiki_quota))

    for ds_name, ds_subset, label, quota in sources:
        with make_progress(
            total=quota,
            desc=f"[1/4] BPE fetch ({label})",
            unit="doc",
        ) as pbar:
            for text in itertools.islice(
                _stream_texts(ds_name, ds_subset, split, min_chars=min_chars),
                quota,
            ):
                texts.append(text)
                pbar.update(1)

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
    if local_tok.resolve() != drive_tok.resolve():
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
    min_chars: int = 150,
    max_holes_per_mb: float = 15.0,
    max_wiki_docs: int | None = None,
) -> list[Path]:
    """Encodes Wikipedia FR into resumable Drive shards with a date-hole gate."""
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
    kept_skip_docs = first_missing * shard_size
    if max_wiki_docs is not None and kept_skip_docs >= max_wiki_docs:
        print(
            f"[2/4] Wikipedia FR reached --max-wiki-docs={max_wiki_docs:,} "
            f"({len(existing)} shards).",
            flush=True,
        )
        return existing

    progress_file = drive_shards_dir / ".wiki_progress.json"
    raw_skip_docs = _load_raw_skip(
        progress_file, expected_shards=first_missing, fallback=kept_skip_docs
    )
    raw_counter = [raw_skip_docs]

    target_total = max_wiki_docs or _WIKI_FR_APPROX_DOCS
    print(
        f"[2/4] Streaming & encoding Wikipedia FR ({wiki_dataset} / {wiki_subset}, "
        f"skipping {raw_skip_docs:,} raw docs / {kept_skip_docs:,} kept docs, "
        f"min_chars={min_chars})...",
        flush=True,
    )

    text_iter = _stream_texts(
        wiki_dataset,
        wiki_subset,
        split,
        skip_docs=raw_skip_docs,
        min_chars=min_chars,
        raw_counter=raw_counter,
    )
    global_t0 = time.perf_counter()
    global_encoded_docs = 0
    shard_paths = list(existing)
    shard_idx = first_missing

    while True:
        if max_wiki_docs is not None and (kept_skip_docs + global_encoded_docs) >= max_wiki_docs:
            break

        local_shard = local_shards_dir / f"wiki_shard_{shard_idx:03d}.bin"
        drive_shard = drive_shards_dir / f"wiki_shard_{shard_idx:03d}.bin"

        shard_t0 = time.perf_counter()
        shard_docs = 0
        shard_tokens = 0
        shard_chars = 0
        shard_holes = 0
        shard_dates = 0
        next_log = log_every
        exhausted = False

        shard_limit = shard_size
        if max_wiki_docs is not None:
            remaining = max_wiki_docs - (kept_skip_docs + global_encoded_docs)
            shard_limit = min(shard_size, remaining)

        with (
            local_shard.open("wb") as out_f,
            make_progress(
                total=shard_limit,
                desc=f"[2/4] Wiki shard {shard_idx + 1}",
                unit="doc",
                leave=False,
            ) as pbar,
        ):
            while shard_docs < shard_limit:
                take = min(batch_size, shard_limit - shard_docs)
                batch = list(itertools.islice(text_iter, take))
                if not batch:
                    exhausted = True
                    break

                # Sample 1 in 10 docs for regex quality gate to cut CPU overhead 10x.
                for doc in batch[::10]:
                    shard_chars += len(doc)
                    shard_holes += len(_DATE_HOLE_RE.findall(doc))
                    shard_dates += len(_FULL_DATE_RE.findall(doc))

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
                pbar.update(n_batch)
                mb_so_far = max(shard_chars / 1e6, 1e-9)
                pbar.set_postfix(
                    tok=f"{shard_tokens/1e6:.1f}M",
                    dates_Mo=f"{shard_dates/mb_so_far:.0f}",
                    holes_Mo=f"{shard_holes/mb_so_far:.2f}",
                    refresh=False,
                )

                if shard_docs >= next_log or shard_docs == shard_limit:
                    next_log += log_every

        if shard_docs > 0:
            mb = max(shard_chars / 1e6, 1e-9)
            holes_per_mb = shard_holes / mb
            dates_per_mb = shard_dates / mb
            if max_holes_per_mb > 0 and holes_per_mb > max_holes_per_mb:
                local_shard.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Quality gate failed on {local_shard.name}: "
                    f"{holes_per_mb:.2f} date holes/Mo > threshold "
                    f"{max_holes_per_mb:.2f}/Mo (dates={dates_per_mb:.1f}/Mo)."
                )
            if local_shard.resolve() != drive_shard.resolve():
                _atomic_copy(local_shard, drive_shard)
                local_shard.unlink(missing_ok=True)
            shard_paths.append(drive_shard)
            shard_idx += 1
            _save_raw_skip(progress_file, shards=shard_idx, raw_docs_consumed=raw_counter[0])
            progress_write(
                f"  [Saved] {drive_shard.name} -> Drive "
                f"({shard_tokens/1e6:.1f}M tokens | "
                f"dates={dates_per_mb:.1f}/Mo, holes={holes_per_mb:.2f}/Mo | "
                f"{_fmt_duration(time.perf_counter() - shard_t0)})."
            )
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
    min_chars: int = 150,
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

    kept_skip_docs = first_missing * shard_size
    remaining_docs = num_samples - kept_skip_docs
    progress_file = drive_shards_dir / ".fw_progress.json"
    raw_skip_docs = _load_raw_skip(
        progress_file, expected_shards=first_missing, fallback=kept_skip_docs
    )
    raw_counter = [raw_skip_docs]

    print(
        f"[3/4] Encoding FineWeb-2 shards {first_missing + 1}/{num_shards}..{num_shards} "
        f"({remaining_docs:,} docs remaining, skipping {raw_skip_docs:,} raw docs / "
        f"{kept_skip_docs:,} kept docs, min_chars={min_chars})...",
        flush=True,
    )

    text_iter = _stream_texts(
        dataset_name,
        subset_name,
        split,
        skip_docs=raw_skip_docs,
        min_chars=min_chars,
        raw_counter=raw_counter,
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

        with (
            local_shard.open("wb") as out_f,
            make_progress(
                total=target_docs,
                desc=f"[3/4] FineWeb {shard_idx + 1}/{num_shards}",
                unit="doc",
                leave=False,
            ) as pbar,
        ):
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
                pbar.update(n_batch)
                pbar.set_postfix(tok=f"{shard_tokens/1e6:.1f}M", refresh=False)

        if local_shard.resolve() != drive_shard.resolve():
            _atomic_copy(local_shard, drive_shard)
            local_shard.unlink(missing_ok=True)
        _save_raw_skip(
            progress_file, shards=shard_idx + 1, raw_docs_consumed=raw_counter[0]
        )
        progress_write(
            f"  [Saved] {drive_shard.name} -> Drive "
            f"({shard_tokens/1e6:.1f}M tokens in "
            f"{_fmt_duration(time.perf_counter() - shard_t0)})."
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
    """Streams all shards into stratified train.bin and val.bin (per-shard split)."""
    itemsize = dtype.itemsize
    shard_lengths = [p.stat().st_size // itemsize for p in shard_paths]
    total_tokens = sum(shard_lengths)
    train_tokens = sum(int((1.0 - val_ratio) * n) for n in shard_lengths)
    val_tokens = total_tokens - train_tokens

    print(
        f"[4/4] Assembling {total_tokens/1e9:.2f}B tokens "
        f"({len(shard_paths)} shards, stratified per-shard split) into "
        f"train ({train_tokens/1e9:.2f}B) and val ({val_tokens/1e6:.1f}M)...",
        flush=True,
    )
    local_train = local_dir / "train.bin"
    local_val = local_dir / "val.bin"
    chunk_tokens = 16_000_000

    with (
        local_train.open("wb") as train_f,
        local_val.open("wb") as val_f,
        make_progress(
            total=total_tokens,
            desc="[4/4] Assemble train/val",
            unit="tok",
            unit_scale=True,
        ) as pbar,
    ):
        for idx, (shard_path, n) in enumerate(
            zip(shard_paths, shard_lengths), start=1
        ):
            arr = np.memmap(shard_path, dtype=dtype, mode="r")
            shard_split = int((1.0 - val_ratio) * n)
            pbar.set_postfix(shard=f"{idx}/{len(shard_paths)}", refresh=False)
            for start in range(0, n, chunk_tokens):
                end = min(start + chunk_tokens, n)
                chunk = np.asarray(arr[start:end], dtype=dtype)
                if end <= shard_split:
                    chunk.tofile(train_f)
                elif start >= shard_split:
                    chunk.tofile(val_f)
                else:
                    cut = shard_split - start
                    chunk[:cut].tofile(train_f)
                    chunk[cut:].tofile(val_f)
                pbar.update(end - start)
            del arr

    if local_dir.resolve() != drive_dir.resolve():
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
    parser.add_argument("--wiki-dataset", type=str, default="OpenLLM-France/wikipedia")
    parser.add_argument("--wiki-subset", type=str, default="fr")
    parser.add_argument(
        "--skip-wiki",
        action="store_true",
        help="Skip Wikipedia FR and encode only FineWeb-2.",
    )
    parser.add_argument(
        "--max-wiki-docs",
        type=int,
        default=None,
        help="Optional cap on Wikipedia FR documents (useful for smoke-test corpora).",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=150,
        help="Minimum document length in characters after cleaning.",
    )
    parser.add_argument(
        "--max-holes-per-mb",
        type=float,
        default=15.0,
        help="Abort if a Wikipedia shard exceeds this date-hole rate per MB (0 disables).",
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
        wiki_dataset=None if args.skip_wiki else args.wiki_dataset,
        wiki_subset=None if args.skip_wiki else args.wiki_subset,
        min_chars=args.min_chars,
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
            min_chars=args.min_chars,
            max_holes_per_mb=args.max_holes_per_mb,
            max_wiki_docs=args.max_wiki_docs,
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
        min_chars=args.min_chars,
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
