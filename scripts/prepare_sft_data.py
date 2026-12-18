"""CLI entrypoint for extracting and filtering an SFT dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from llm.data.sft_data import SFTDataConfig
from llm.data.sft_data import prepare_sft_dataset


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download, format, filter, and split an SFT JSONL dataset."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="OpenLLM-France/Luciole-PostTraining-Dataset-1.1",
        help="HuggingFace dataset repository ID.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="sft_instruct",
        help="Dataset subset/config name (use 'none' for single-config datasets).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to read from.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/processed/tokenizer.json"),
        help="Path to the pre-training tokenizer.json file.",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("data/sft/train.jsonl"),
        help="Output path for the training JSONL file.",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=Path("data/sft/val.jsonl"),
        help="Output path for the validation JSONL file.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=45_000,
        help="Maximum number of filtered examples to keep (0 for no limit).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.03,
        help="Fraction of kept examples reserved for validation in (0.0, 1.0).",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=1024,
        help="Maximum sequence length in tokens, including <|endoftext|>.",
    )
    parser.add_argument(
        "--min-response-tokens",
        type=int,
        default=10,
        help="Minimum number of tokens required in the assistant response.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling before the train/val split.",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Download the full dataset instead of streaming.",
    )
    return parser.parse_args()


def main() -> None:
    """Runs the SFT dataset preparation pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    subset = None if args.subset.lower() == "none" else args.subset
    max_examples = None if args.max_examples <= 0 else args.max_examples

    config = SFTDataConfig(
        dataset_name=args.dataset,
        subset_name=subset,
        split=args.split,
        tokenizer_path=args.tokenizer,
        train_out=args.train_out,
        val_out=args.val_out,
        max_examples=max_examples,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        min_response_tokens=args.min_response_tokens,
        seed=args.seed,
        streaming=not args.no_streaming,
    )
    prepare_sft_dataset(config)


if __name__ == "__main__":
    main()
