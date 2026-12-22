"""Byte-Level BPE tokenizer training and binary corpus encoding."""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import itertools
import json
import logging
import os
from pathlib import Path
from typing import Final

import numpy as np
from tokenizers import Tokenizer
from tokenizers import decoders
from tokenizers import models
from tokenizers import pre_tokenizers

from llm.progress import make_progress

logger = logging.getLogger(__name__)

EOS_TOKEN: Final[str] = "<|endoftext|>"
PAD_TOKEN: Final[str] = "<|pad|>"
SPECIAL_TOKENS: Final[tuple[str, ...]] = (EOS_TOKEN, PAD_TOKEN)
_UINT16_MAX: Final[int] = 65535


@dataclasses.dataclass(frozen=True)
class TokenizerConfig:
    """Configuration for BPE tokenizer training.

    Attributes:
        vocab_size: Target vocabulary size, including special tokens.
        min_frequency: Minimum pair frequency required for a BPE merge.
        special_tokens: Ordered tuple of special tokens to reserve.
    """

    vocab_size: int = 32000
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS
    max_train_docs: int | None = 25_000


def iter_jsonl_texts(jsonl_path: Path, text_field: str = "text") -> Iterator[str]:
    """Yields non-empty text fields from a JSONL file.

    Args:
        jsonl_path: Path to the input `.jsonl` file.
        text_field: Key containing the document text in each JSON object.

    Yields:
        Non-empty text strings extracted from each record.

    Raises:
        FileNotFoundError: If `jsonl_path` does not exist.
    """
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {jsonl_path}")

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            text = record.get(text_field, "")
            if text:
                yield text


def train_bpe_tokenizer(
    jsonl_path: Path,
    output_path: Path,
    config: TokenizerConfig | None = None,
) -> Tokenizer:
    """Trains a Byte-Level BPE tokenizer on a JSONL corpus and saves it.

    Args:
        jsonl_path: Path to the training corpus in JSONL format.
        output_path: Destination path for the serialized tokenizer JSON.
        config: Optional tokenizer hyperparameters. Uses defaults if omitted.

    Returns:
        The trained `tokenizers.Tokenizer` instance.
    """
    cfg = config or TokenizerConfig()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    from tokenizers import trainers

    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=list(cfg.special_tokens),
        min_frequency=cfg.min_frequency,
    )
    text_iter: Iterator[str] = iter_jsonl_texts(jsonl_path)
    if cfg.max_train_docs is not None:
        text_iter = itertools.islice(text_iter, cfg.max_train_docs)
    tokenizer.train_from_iterator(text_iter, trainer=trainer)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    logger.info(
        "Saved BPE tokenizer to %s (vocab_size=%d).",
        output_path,
        tokenizer.get_vocab_size(),
    )
    return tokenizer


def select_token_dtype(vocab_size: int) -> np.dtype:
    """Selects the smallest unsigned integer dtype that fits `vocab_size`.

    Args:
        vocab_size: Total number of tokens in the vocabulary.

    Returns:
        `np.uint16` when `vocab_size <= 65535`, otherwise `np.uint32`.
    """
    return np.dtype(np.uint16 if vocab_size <= _UINT16_MAX else np.uint32)


def encode_corpus_to_bin(
    jsonl_path: Path,
    tokenizer: Tokenizer,
    output_bin_path: Path,
    batch_size: int = 4096,
) -> int:
    """Encodes all documents into a flat binary file of token IDs.

    Uses Rust multi-threaded `encode_batch` in chunks of `batch_size` documents
    and appends `EOS_TOKEN` after each document.

    Args:
        jsonl_path: Path to the source JSONL corpus.
        tokenizer: Trained tokenizer used to encode documents.
        output_bin_path: Destination path for the raw binary token file.
        batch_size: Number of documents encoded per parallel batch.

    Returns:
        Total number of tokens written to `output_bin_path`.

    Raises:
        ValueError: If `EOS_TOKEN` is missing from the tokenizer vocabulary.
    """
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(
            f"Tokenizer vocabulary is missing required EOS token {EOS_TOKEN!r}."
        )

    dtype = select_token_dtype(tokenizer.get_vocab_size())
    output_bin_path.parent.mkdir(parents=True, exist_ok=True)

    # Stream parallel-encoded batches directly to disk to keep peak RAM bounded.
    total_tokens = 0
    total_docs = 0
    text_iter = iter_jsonl_texts(jsonl_path)
    with (
        output_bin_path.open("wb") as bin_file,
        make_progress(
            desc=f"Encode {jsonl_path.name}",
            unit="doc",
        ) as pbar,
    ):
        while True:
            batch = list(itertools.islice(text_iter, batch_size))
            if not batch:
                break
            encodings = tokenizer.encode_batch(batch)
            chunk_ids: list[int] = []
            for enc in encodings:
                chunk_ids.extend(enc.ids)
                chunk_ids.append(eos_id)
            np.asarray(chunk_ids, dtype=dtype).tofile(bin_file)
            total_tokens += len(chunk_ids)
            total_docs += len(batch)
            pbar.update(len(batch))
            pbar.set_postfix(tok=f"{total_tokens/1e6:.1f}M", refresh=False)

    logger.info(
        "Encoded %d tokens (%s) to %s.",
        total_tokens,
        dtype.name,
        output_bin_path,
    )
    return total_tokens


def split_token_bin(
    source_bin_path: Path,
    train_out_path: Path,
    val_out_path: Path,
    val_ratio: float,
    dtype: np.dtype,
) -> tuple[int, int]:
    """Splits a flat binary token file into contiguous train and val files.

    Uses memory-mapping to read the source file without loading the entire
    corpus into RAM at once.

    Args:
        source_bin_path: Path to the encoded binary token file.
        train_out_path: Destination path for the training split. May equal
            `source_bin_path` for an in-place split.
        val_out_path: Destination path for the validation split.
        val_ratio: Fraction of tokens reserved for validation, in `(0.0, 1.0)`.
        dtype: Unsigned integer dtype used when encoding `source_bin_path`.

    Returns:
        A tuple `(num_train_tokens, num_val_tokens)`.

    Raises:
        ValueError: If `val_ratio` is not in `(0.0, 1.0)` or if either split
            would be empty.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(
            f"val_ratio must be in (0.0, 1.0), got {val_ratio}."
        )

    data = np.memmap(source_bin_path, dtype=dtype, mode="r")
    total_tokens = len(data)
    split_idx = int((1.0 - val_ratio) * total_tokens)
    if split_idx <= 0 or split_idx >= total_tokens:
        raise ValueError(
            f"Corpus of {total_tokens} tokens cannot be split with "
            f"val_ratio={val_ratio}."
        )

    train_out_path.parent.mkdir(parents=True, exist_ok=True)
    val_out_path.parent.mkdir(parents=True, exist_ok=True)

    # Stream chunks from memmap so multi-billion token splits stay low-RAM.
    chunk_tokens = 16_000_000
    with make_progress(
        total=total_tokens,
        desc="Split train/val",
        unit="tok",
        unit_scale=True,
    ) as pbar:
        with val_out_path.open("wb") as val_file:
            for start in range(split_idx, total_tokens, chunk_tokens):
                end = min(start + chunk_tokens, total_tokens)
                np.asarray(data[start:end], dtype=dtype).tofile(val_file)
                pbar.update(end - start)

        in_place = train_out_path.resolve() == source_bin_path.resolve()
        train_target = (
            train_out_path.with_suffix(train_out_path.suffix + ".tmp")
            if in_place
            else train_out_path
        )
        with train_target.open("wb") as train_file:
            for start in range(0, split_idx, chunk_tokens):
                end = min(start + chunk_tokens, split_idx)
                np.asarray(data[start:end], dtype=dtype).tofile(train_file)
                pbar.update(end - start)

    del data
    if in_place:
        os.replace(train_target, train_out_path)

    num_train = split_idx
    num_val = total_tokens - split_idx
    logger.info(
        "Split %d tokens into train (%d -> %s) and val (%d -> %s).",
        total_tokens,
        num_train,
        train_out_path,
        num_val,
        val_out_path,
    )
    return num_train, num_val
