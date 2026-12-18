"""Utilities for extracting, formatting, and filtering SFT datasets."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
import random
import time
from typing import Any, Final

from datasets import load_dataset
from tokenizers import Tokenizer

from llm.data.tokenizer import EOS_TOKEN

logger = logging.getLogger(__name__)

USER_HEADER: Final[str] = "### Utilisateur :\n"
ASSISTANT_HEADER: Final[str] = "### Assistant :\n"


@dataclasses.dataclass(frozen=True)
class SFTDataConfig:
    """Configuration for building train/val JSONL files for SFT.

    Attributes:
        dataset_name: HuggingFace dataset repository ID.
        subset_name: Optional configuration or subset name (e.g., 'sft_instruct').
        split: Dataset split to read from (e.g., 'train').
        tokenizer_path: Path to the pre-training `tokenizer.json` file.
        train_out: Destination JSONL path for training examples.
        val_out: Destination JSONL path for validation examples.
        max_examples: Optional cap on the total number of kept examples.
        val_ratio: Fraction of kept examples reserved for validation in (0, 1).
        max_seq_len: Strict maximum sequence length in tokens (including EOS).
        min_response_tokens: Minimum allowed length for assistant responses.
        seed: Random seed used for shuffling before the train/val split.
        streaming: Whether to stream the dataset from HuggingFace Hub.
    """

    dataset_name: str = "angeluriot/french_instruct"
    subset_name: str | None = None
    split: str = "train"
    tokenizer_path: Path = Path("data/processed/tokenizer.json")
    train_out: Path = Path("data/sft/train.jsonl")
    val_out: Path = Path("data/sft/val.jsonl")
    max_examples: int | None = 45_000
    val_ratio: float = 0.03
    max_seq_len: int = 1024
    min_response_tokens: int = 10
    seed: int = 42
    streaming: bool = True


def _normalize_turns(
    turns: list[tuple[str, str]],
) -> list[dict[str, str]] | None:
    """Trims trailing non-assistant turns and validates a conversation."""
    while turns and turns[-1][0] != "assistant":
        turns.pop()
    if len(turns) < 2:
        return None
    if not any(role == "user" for role, _ in turns):
        return None
    if not any(role == "assistant" for role, _ in turns):
        return None
    return [{"role": role, "content": content} for role, content in turns]


def extract_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    """Extracts normalized `[{"role", "content"}, ...]` turns from a raw record.

    Supports both chat-style (`messages` / `conversations`) and single-turn
    instruction-style (`instruction` / `prompt` / `question` + `output` /
    `response` / `answer`) schemas.
    """
    messages = (
        record.get("messages")
        or record.get("conversations")
        or record.get("conversation")
    )
    if isinstance(messages, list) and messages:
        turns: list[tuple[str, str]] = []
        context = str(record.get("context") or "").strip()
        if context:
            turns.append(("system", context))
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            raw_role = str(msg.get("role") or msg.get("from") or "")
            content = str(
                msg.get("content") or msg.get("value") or msg.get("text") or ""
            ).strip()
            role = _normalize_role(raw_role)
            if role is not None and content:
                turns.append((role, content))
        return _normalize_turns(turns)

    user_text = (
        record.get("instruction")
        or record.get("prompt")
        or record.get("question")
        or record.get("context")
    )
    extra_input = record.get("input")
    response_text = (
        record.get("output")
        or record.get("response")
        or record.get("answer")
    )

    if not user_text or not response_text:
        return None

    user_str = str(user_text).strip()
    if extra_input and str(extra_input).strip():
        user_str = f"{user_str}\n\n{str(extra_input).strip()}"
    response_str = str(response_text).strip()

    if not user_str or not response_str:
        return None

    return [
        {"role": "user", "content": user_str},
        {"role": "assistant", "content": response_str},
    ]


def _format_turns(turns: list[tuple[str, str]]) -> tuple[str, str] | None:
    """Formats normalized `(role, content)` turns into `(prompt, response)`."""
    # Keep only turns up to the last assistant reply.
    while turns and turns[-1][0] != "assistant":
        turns.pop()
    if len(turns) < 2:
        return None

    last_role, last_content = turns[-1]
    if last_role != "assistant" or not last_content:
        return None

    prompt_parts: list[str] = []
    for role, content in turns[:-1]:
        if role == "user":
            prompt_parts.append(f"{USER_HEADER}{content}\n\n")
        elif role == "assistant":
            prompt_parts.append(f"{ASSISTANT_HEADER}{content}\n\n")
        elif role == "system":
            prompt_parts.append(f"{content}\n\n")

    if not any(role == "user" for role, _ in turns[:-1]):
        return None

    prompt_parts.append(ASSISTANT_HEADER)
    return "".join(prompt_parts), last_content


def _normalize_role(raw_role: str) -> str | None:
    role = raw_role.strip().lower()
    if role in {"user", "human", "utilisateur"}:
        return "user"
    if role in {"assistant", "gpt", "bot", "model"}:
        return "assistant"
    if role == "system":
        return "system"
    return None


def extract_prompt_and_response(record: dict[str, Any]) -> tuple[str, str] | None:
    """Extracts a formatted `(prompt, response)` pair from a raw HF record.

    Supports both chat-style (`messages` / `conversations`) and single-turn
    instruction-style (`instruction` / `prompt` / `question` + `output` /
    `response` / `answer`) schemas.

    Args:
        record: Raw dataset record dictionary.

    Returns:
        A `(formatted_prompt, response_text)` tuple, or `None` if the record
        cannot be converted into a valid supervised example.
    """
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list) and messages:
        turns: list[tuple[str, str]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            raw_role = str(msg.get("role") or msg.get("from") or "")
            content = str(msg.get("content") or msg.get("value") or "").strip()
            role = _normalize_role(raw_role)
            if role is not None and content:
                turns.append((role, content))
        return _format_turns(turns)

    user_text = (
        record.get("instruction")
        or record.get("prompt")
        or record.get("question")
        or record.get("context")
    )
    extra_input = record.get("input")
    response_text = (
        record.get("output")
        or record.get("response")
        or record.get("answer")
    )

    if not user_text or not response_text:
        return None

    user_str = str(user_text).strip()
    if extra_input and str(extra_input).strip():
        user_str = f"{user_str}\n\n{str(extra_input).strip()}"
    response_str = str(response_text).strip()

    if not user_str or not response_str:
        return None

    formatted_prompt = f"{USER_HEADER}{user_str}\n\n{ASSISTANT_HEADER}"
    return formatted_prompt, response_str


def _write_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def _format_eta(seconds: float) -> str:
    """Formats a duration in seconds as `HHh MMm SSs` or `MMm SSs`."""
    secs = max(0, int(seconds))
    hours, rem = divmod(secs, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
    return f"{minutes:02d}m {secs:02d}s"


def count_conversation_tokens(
    messages: list[dict[str, str]],
    tokenizer: Tokenizer,
) -> tuple[int, int]:
    """Returns `(total_tokens_with_eos, total_assistant_tokens)` for messages."""
    total_tokens = 0
    assistant_tokens = 0
    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        is_last = i == len(messages) - 1
        if role == "system":
            total_tokens += len(tokenizer.encode(f"{content}\n\n").ids)
        elif role == "user":
            total_tokens += len(
                tokenizer.encode(f"{USER_HEADER}{content}\n\n").ids
            )
        elif role == "assistant":
            header_ids = tokenizer.encode(ASSISTANT_HEADER).ids
            suffix = "" if is_last else "\n\n"
            resp_ids = tokenizer.encode(f"{content}{suffix}").ids
            total_tokens += len(header_ids) + len(resp_ids)
            assistant_tokens += len(resp_ids)
    # +1 accounts for the trailing <|endoftext|> token.
    return total_tokens + 1, assistant_tokens


def prepare_sft_dataset(config: SFTDataConfig) -> dict[str, int]:
    """Downloads, formats, filters, and splits an SFT dataset into JSONL files.

    Args:
        config: Extraction, filtering, and output configuration.

    Returns:
        Dictionary summarizing the number of seen, dropped, and written examples.

    Raises:
        FileNotFoundError: If `config.tokenizer_path` does not exist.
        ValueError: If `val_ratio`, `max_seq_len`, or `min_response_tokens`
            are invalid, or if no valid examples remain after filtering.
    """
    if not config.tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer file not found: {config.tokenizer_path}"
        )
    if not (0.0 < config.val_ratio < 1.0):
        raise ValueError(
            f"val_ratio must be in (0.0, 1.0), got {config.val_ratio}."
        )
    if config.max_seq_len <= 1:
        raise ValueError(
            f"max_seq_len must be > 1, got {config.max_seq_len}."
        )
    if config.min_response_tokens < 1:
        raise ValueError(
            f"min_response_tokens must be >= 1, got {config.min_response_tokens}."
        )

    tokenizer = Tokenizer.from_file(str(config.tokenizer_path))
    if not hasattr(tokenizer, "token_to_id") and hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(
            f"EOS token {EOS_TOKEN!r} not found in {config.tokenizer_path}."
        )

    logger.info(
        "Loading %s (subset=%s, split=%s, streaming=%s)...",
        config.dataset_name,
        config.subset_name,
        config.split,
        config.streaming,
    )
    dataset = load_dataset(
        config.dataset_name,
        name=config.subset_name,
        split=config.split,
        streaming=config.streaming,
    )
    if config.streaming:
        # Shuffle streaming buffer to avoid sampling bias from concatenated sources.
        dataset = dataset.shuffle(seed=config.seed, buffer_size=50_000)

    stats = {
        "seen": 0,
        "kept": 0,
        "dropped_invalid": 0,
        "dropped_too_short": 0,
        "dropped_too_long": 0,
    }
    examples: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for record in dataset:
        stats["seen"] += 1
        messages = extract_messages(record)
        if messages is None:
            stats["dropped_invalid"] += 1
            continue

        total_len, assistant_len = count_conversation_tokens(messages, tokenizer)

        if assistant_len < config.min_response_tokens:
            stats["dropped_too_short"] += 1
            continue

        if total_len > config.max_seq_len:
            stats["dropped_too_long"] += 1
            continue

        examples.append({"messages": messages})
        stats["kept"] += 1

        if stats["kept"] % 5_000 == 0:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            rate = stats["kept"] / elapsed
            if config.max_examples is not None:
                pct = 100.0 * stats["kept"] / config.max_examples
                eta = (config.max_examples - stats["kept"]) / max(rate, 1e-6)
                logger.info(
                    "Kept %d/%d (%.1f%%) | ETA %s | seen=%d, too_long=%d, "
                    "too_short=%d, invalid=%d",
                    stats["kept"],
                    config.max_examples,
                    pct,
                    _format_eta(eta),
                    stats["seen"],
                    stats["dropped_too_long"],
                    stats["dropped_too_short"],
                    stats["dropped_invalid"],
                )
            else:
                logger.info(
                    "Kept %d examples (%.0f ex/s) | seen=%d, too_long=%d, "
                    "too_short=%d, invalid=%d",
                    stats["kept"],
                    rate,
                    stats["seen"],
                    stats["dropped_too_long"],
                    stats["dropped_too_short"],
                    stats["dropped_invalid"],
                )

        if config.max_examples is not None and stats["kept"] >= config.max_examples:
            break

    if len(examples) < 2:
        raise ValueError(
            f"Not enough valid examples kept after filtering ({len(examples)})."
        )

    rng = random.Random(config.seed)
    rng.shuffle(examples)

    val_count = max(1, int(len(examples) * config.val_ratio))
    val_examples = examples[:val_count]
    train_examples = examples[val_count:]

    _write_jsonl(config.train_out, train_examples)
    _write_jsonl(config.val_out, val_examples)

    stats["train_count"] = len(train_examples)
    stats["val_count"] = len(val_examples)

    logger.info(
        "Done. Saved %d train examples to %s and %d val examples to %s.",
        stats["train_count"],
        config.train_out,
        stats["val_count"],
        config.val_out,
    )
    return stats
