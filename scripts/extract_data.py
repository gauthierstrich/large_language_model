"""CLI entrypoint for extracting a raw text sample from HuggingFace Hub."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from llm.data.extract import ExtractConfig
from llm.data.extract import extract_fineweb_sample


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Stream and save a local JSONL sample from FineWeb-2."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-2",
        help="HuggingFace dataset repository ID.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="fra_Latn",
        help="Dataset language or configuration subset.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to stream from.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of documents to extract.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/echantillon_fr_dev.jsonl"),
        help="Output JSONL file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Runs the data extraction pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    config = ExtractConfig(
        dataset_name=args.dataset,
        subset_name=args.subset,
        split=args.split,
        num_samples=args.num_samples,
        output_path=args.output,
    )
    extract_fineweb_sample(config)


if __name__ == "__main__":
    main()
