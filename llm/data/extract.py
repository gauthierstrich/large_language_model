"""Utilities for streaming and extracting raw text corpora."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

from datasets import load_dataset

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ExtractConfig:
    """Configuration for extracting a raw text sample from HuggingFace Hub.

    Attributes:
        dataset_name: Repository ID of the HuggingFace dataset.
        subset_name: Configuration or language subset name.
        split: Dataset split to stream from (e.g., 'train').
        num_samples: Number of documents to extract.
        output_path: Destination path for the JSONL output file.
    """

    dataset_name: str = "HuggingFaceFW/fineweb-2"
    subset_name: str = "fra_Latn"
    split: str = "train"
    num_samples: int = 10
    output_path: Path = Path("data/raw/echantillon_fr_dev.jsonl")


def extract_fineweb_sample(config: ExtractConfig) -> Path:
    """Streams a sample of documents and writes them to a local JSONL file.

    Args:
        config: Extraction parameters specifying the source dataset, sample
            count, and output path.

    Returns:
        The path to the written JSONL file.

    Raises:
        ValueError: If `config.num_samples` is not strictly positive.
    """
    if config.num_samples <= 0:
        raise ValueError(
            f"num_samples must be positive, got {config.num_samples}."
        )

    logger.info(
        "Streaming %d samples from %s (%s, split=%s)...",
        config.num_samples,
        config.dataset_name,
        config.subset_name,
        config.split,
    )
    stream_ds = load_dataset(
        config.dataset_name,
        name=config.subset_name,
        split=config.split,
        streaming=True,
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with config.output_path.open("w", encoding="utf-8") as out_file:
        for sample in stream_ds.take(config.num_samples):
            record = {"text": sample["text"]} if "text" in sample else sample
            out_file.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )
            written += 1
            if written % 100_000 == 0:
                logger.info(
                    "Streamed %d / %d documents...", written, config.num_samples
                )

    logger.info("Saved %d documents to %s.", written, config.output_path)
    return config.output_path
