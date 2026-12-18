"""CLI entrypoint for BPE tokenizer training and binary corpus encoding."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from llm.data.tokenizer import TokenizerConfig
from llm.data.tokenizer import encode_corpus_to_bin
from llm.data.tokenizer import select_token_dtype
from llm.data.tokenizer import split_token_bin
from llm.data.tokenizer import train_bpe_tokenizer


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer and encode a JSONL corpus to .bin."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/echantillon_fr_dev.jsonl"),
        help="Input JSONL corpus path.",
    )
    parser.add_argument(
        "--tokenizer-out",
        type=Path,
        default=Path("data/processed/tokenizer.json"),
        help="Output path for the trained tokenizer JSON.",
    )
    parser.add_argument(
        "--bin-out",
        type=Path,
        default=Path("data/processed/train.bin"),
        help="Output path for the training binary token file.",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=Path("data/processed/val.bin"),
        help="Output path for the validation binary token file.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Fraction of tokens reserved for validation in (0.0, 1.0).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Target BPE vocabulary size.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency for BPE merges.",
    )
    return parser.parse_args()


def main() -> None:
    """Trains the BPE tokenizer, encodes the corpus, and creates train/val."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    config = TokenizerConfig(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    tokenizer = train_bpe_tokenizer(
        jsonl_path=args.input,
        output_path=args.tokenizer_out,
        config=config,
    )
    encode_corpus_to_bin(
        jsonl_path=args.input,
        tokenizer=tokenizer,
        output_bin_path=args.bin_out,
    )
    dtype = select_token_dtype(tokenizer.get_vocab_size())
    split_token_bin(
        source_bin_path=args.bin_out,
        train_out_path=args.bin_out,
        val_out_path=args.val_out,
        val_ratio=args.val_ratio,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()
