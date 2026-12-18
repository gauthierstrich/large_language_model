"""PyTorch Dataset and dynamic collate function for Supervised Fine-Tuning."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

from tokenizers import Tokenizer
import torch
from torch.utils.data import Dataset

from llm.data.sft_data import ASSISTANT_HEADER
from llm.data.sft_data import USER_HEADER
from llm.data.tokenizer import EOS_TOKEN
from llm.data.tokenizer import PAD_TOKEN

IGNORE_INDEX: int = -100


class SFTDataset(Dataset):
    """Example-by-example PyTorch dataset for SFT with prompt loss masking.

    Each JSONL record must contain `"prompt"` and `"response"` string fields.
    The prompt tokens are masked with `IGNORE_INDEX` (`-100`) in `targets` so
    that cross-entropy loss is computed exclusively on the assistant response
    and its trailing `<|endoftext|>` token.
    """

    def __init__(
        self,
        jsonl_path: Path | str,
        tokenizer_path: Path | str,
        max_seq_len: int = 1024,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        """Loads, tokenizes, and prepares SFT examples in memory.

        Args:
            jsonl_path: Path to the prepared `train.jsonl` or `val.jsonl`.
            tokenizer_path: Path to the pre-training `tokenizer.json`.
            max_seq_len: Maximum sequence length in tokens (including EOS).
            ignore_index: Target label value ignored by `F.cross_entropy`.

        Raises:
            FileNotFoundError: If `jsonl_path` or `tokenizer_path` is missing.
            ValueError: If `max_seq_len <= 1` or special tokens are missing.
        """
        data_path = Path(jsonl_path)
        tok_path = Path(tokenizer_path)
        if not data_path.is_file():
            raise FileNotFoundError(f"SFT JSONL file not found: {data_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        if max_seq_len <= 1:
            raise ValueError(f"max_seq_len must be > 1, got {max_seq_len}.")

        tokenizer = Tokenizer.from_file(str(tok_path))
        if not hasattr(tokenizer, "token_to_id") and hasattr(tokenizer, "compile"):
            tokenizer = tokenizer.compile()
        eos_id = tokenizer.token_to_id(EOS_TOKEN)
        pad_id = tokenizer.token_to_id(PAD_TOKEN)
        if eos_id is None:
            raise ValueError(f"EOS token {EOS_TOKEN!r} not found in {tok_path}.")
        if pad_id is None:
            raise ValueError(f"PAD token {PAD_TOKEN!r} not found in {tok_path}.")

        self.eos_id: int = eos_id
        self.pad_id: int = pad_id
        self.max_seq_len: int = max_seq_len
        self.ignore_index: int = ignore_index
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []

        with data_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                pair = self._encode_record(record, tokenizer)
                if pair is not None:
                    self.examples.append(pair)

    def _encode_record(
        self,
        record: dict,
        tokenizer: Tokenizer,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Encodes a single JSONL record (`messages` or `prompt`/`response`)."""
        if "messages" in record and isinstance(record["messages"], list):
            return self._encode_messages(record["messages"], tokenizer)

        prompt_text = record.get("prompt", "")
        response_text = record.get("response", "")
        if not prompt_text or not response_text:
            return None

        prompt_ids = tokenizer.encode(prompt_text).ids
        response_ids = tokenizer.encode(response_text).ids + [self.eos_id]
        tokens = prompt_ids + response_ids

        if len(tokens) > self.max_seq_len or len(tokens) < 2:
            return None

        inputs = torch.tensor(tokens[:-1], dtype=torch.int64)
        targets = torch.tensor(tokens[1:], dtype=torch.int64)

        mask_end = max(0, len(prompt_ids) - 1)
        if mask_end > 0:
            targets[:mask_end] = self.ignore_index
        return inputs, targets

    def _encode_messages(
        self,
        messages: list[dict[str, str]],
        tokenizer: Tokenizer,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Encodes multi-turn messages, computing loss on all assistant turns."""
        tokens: list[int] = []
        loss_mask: list[bool] = []

        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if not content:
                continue
            is_last = i == len(messages) - 1

            if role == "system":
                ids = tokenizer.encode(f"{content}\n\n").ids
                tokens.extend(ids)
                loss_mask.extend([False] * len(ids))
            elif role == "user":
                ids = tokenizer.encode(f"{USER_HEADER}{content}\n\n").ids
                tokens.extend(ids)
                loss_mask.extend([False] * len(ids))
            elif role == "assistant":
                header_ids = tokenizer.encode(ASSISTANT_HEADER).ids
                tokens.extend(header_ids)
                loss_mask.extend([False] * len(header_ids))

                suffix = "" if is_last else "\n\n"
                resp_ids = tokenizer.encode(f"{content}{suffix}").ids
                tokens.extend(resp_ids)
                loss_mask.extend([True] * len(resp_ids))

        tokens.append(self.eos_id)
        loss_mask.append(True)

        if len(tokens) > self.max_seq_len or len(tokens) < 2:
            return None
        if not any(loss_mask[1:]):
            return None

        inputs = torch.tensor(tokens[:-1], dtype=torch.int64)
        targets = torch.tensor(tokens[1:], dtype=torch.int64)
        mask_tensor = torch.tensor(loss_mask[1:], dtype=torch.bool)
        targets = targets.masked_fill(~mask_tensor, self.ignore_index)
        return inputs, targets

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def make_sft_collate_fn(
    pad_id: int,
    ignore_index: int = IGNORE_INDEX,
    pad_to_multiple_of: int = 64,
    max_seq_len: int | None = None,
) -> Callable[
    [list[tuple[torch.Tensor, torch.Tensor]]],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Creates a `collate_fn` that dynamically right-pads SFT batches.

    Rounding `max_len` up to `pad_to_multiple_of` minimizes `torch.compile()`
    recompilations while keeping padding overhead small.

    Args:
        pad_id: Token ID used to pad `inputs`.
        ignore_index: Value used to pad `targets` so padding contributes no loss.
        pad_to_multiple_of: Round batch length up to a multiple of this value
            (use `1` to disable rounding).
        max_seq_len: Optional upper bound on padded sequence length.

    Returns:
        A callable turning a list of `(inputs, targets)` pairs into a batched
        `(inputs_batch, targets_batch)` tuple of shape `(B, padded_len)`.
    """

    def collate_fn(
        batch: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(inputs.size(0) for inputs, _ in batch)
        if pad_to_multiple_of > 1:
            max_len = (
                (max_len + pad_to_multiple_of - 1) // pad_to_multiple_of
            ) * pad_to_multiple_of
        if max_seq_len is not None:
            max_len = min(max_len, max_seq_len)
        batch_size = len(batch)

        inputs_batch = torch.full(
            (batch_size, max_len), pad_id, dtype=torch.int64
        )
        targets_batch = torch.full(
            (batch_size, max_len), ignore_index, dtype=torch.int64
        )

        for i, (inputs, targets) in enumerate(batch):
            seq_len = inputs.size(0)
            inputs_batch[i, :seq_len] = inputs
            targets_batch[i, :seq_len] = targets

        return inputs_batch, targets_batch

    return collate_fn
