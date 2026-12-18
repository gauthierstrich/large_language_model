"""Unit tests for SFT data extraction, dataset loss masking, and collation."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer
import torch

from llm.data.sft_data import ASSISTANT_HEADER
from llm.data.sft_data import USER_HEADER
from llm.data.sft_data import count_conversation_tokens
from llm.data.sft_data import extract_messages
from llm.data.sft_dataset import IGNORE_INDEX
from llm.data.sft_dataset import SFTDataset
from llm.data.sft_dataset import make_sft_collate_fn
from llm.data.tokenizer import EOS_TOKEN
from llm.data.tokenizer import PAD_TOKEN

TOKENIZER_PATH = Path("data/processed/tokenizer.json")


def _get_tokenizer_path() -> Path:
    assert TOKENIZER_PATH.is_file(), f"Missing {TOKENIZER_PATH}"
    return TOKENIZER_PATH


def test_extract_messages_chat_and_instruction() -> None:
    chat_record = {
        "messages": [
            {"role": "system", "content": "Tu es un assistant utile."},
            {"role": "user", "content": "Salut"},
            {"role": "assistant", "content": "Bonjour !"},
            {"role": "user", "content": "Comment ça va ?"},
            {"role": "assistant", "content": "Très bien, merci !"},
            {"role": "user", "content": "Trailing user turn should be trimmed"},
        ]
    }
    msgs = extract_messages(chat_record)
    assert msgs is not None
    assert len(msgs) == 5
    assert msgs[-1]["role"] == "assistant"
    assert msgs[-1]["content"] == "Très bien, merci !"

    instr_record = {
        "instruction": "Résume ce texte.",
        "input": "Le chat dort.",
        "output": "Un chat se repose.",
    }
    msgs2 = extract_messages(instr_record)
    assert msgs2 == [
        {"role": "user", "content": "Résume ce texte.\n\nLe chat dort."},
        {"role": "assistant", "content": "Un chat se repose."},
    ]

    french_instruct_record = {
        "context": "Contexte historique.",
        "conversation": [
            {"role": "user", "text": "Qui était Napoléon ?"},
            {"role": "assistant", "text": "Un empereur français."},
        ],
    }
    msgs3 = extract_messages(french_instruct_record)
    assert msgs3 == [
        {"role": "system", "content": "Contexte historique."},
        {"role": "user", "content": "Qui était Napoléon ?"},
        {"role": "assistant", "content": "Un empereur français."},
    ]


def _load_tokenizer(tok_path: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(tok_path))
    if not hasattr(tokenizer, "token_to_id") and hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    return tokenizer


def test_sft_dataset_multi_turn_loss_masking(tmp_path: Path) -> None:
    tok_path = _get_tokenizer_path()
    tokenizer = _load_tokenizer(tok_path)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    messages = [
        {"role": "user", "content": "Salut"},
        {"role": "assistant", "content": "Bonjour"},
        {"role": "user", "content": "Capitale ?"},
        {"role": "assistant", "content": "Paris"},
    ]
    jsonl_path = tmp_path / "sft.jsonl"
    jsonl_path.write_text(
        json.dumps({"messages": messages}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    total_len, assistant_len = count_conversation_tokens(messages, tokenizer)
    dataset = SFTDataset(jsonl_path, tok_path, max_seq_len=1024)
    assert len(dataset) == 1

    inputs, targets = dataset[0]
    assert inputs.size(0) == total_len - 1
    assert targets.size(0) == total_len - 1
    # Final target must be EOS and must NOT be masked.
    assert targets[-1].item() == eos_id
    # Number of unmasked targets equals assistant tokens across ALL turns + EOS.
    unmasked = (targets != IGNORE_INDEX).sum().item()
    assert unmasked == assistant_len + 1
    # First prompt token's target must be masked.
    assert targets[0].item() == IGNORE_INDEX


def test_sft_dataset_legacy_prompt_response_masking(tmp_path: Path) -> None:
    tok_path = _get_tokenizer_path()
    tokenizer = _load_tokenizer(tok_path)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    prompt = f"{USER_HEADER}Salut\n\n{ASSISTANT_HEADER}"
    response = "Bonjour"
    jsonl_path = tmp_path / "legacy.jsonl"
    jsonl_path.write_text(
        json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    dataset = SFTDataset(jsonl_path, tok_path, max_seq_len=1024)
    assert len(dataset) == 1
    inputs, targets = dataset[0]

    prompt_ids = tokenizer.encode(prompt).ids
    response_ids = tokenizer.encode(response).ids
    # Last token of prompt predicts first token of response.
    boundary = len(prompt_ids) - 1
    assert torch.all(targets[:boundary] == IGNORE_INDEX)
    assert targets[boundary].item() == response_ids[0]
    assert targets[-1].item() == eos_id


def test_make_sft_collate_fn_rounds_to_multiple_of_64(tmp_path: Path) -> None:
    tok_path = _get_tokenizer_path()
    tokenizer = _load_tokenizer(tok_path)
    pad_id = tokenizer.token_to_id(PAD_TOKEN)
    assert pad_id is not None

    collate_fn = make_sft_collate_fn(
        pad_id=pad_id,
        pad_to_multiple_of=64,
        max_seq_len=1024,
    )
    batch = [
        (torch.tensor([1, 2, 3]), torch.tensor([-100, 2, 3])),
        (torch.tensor([4, 5, 6, 7, 8]), torch.tensor([-100, -100, 6, 7, 8])),
    ]
    inputs_b, targets_b = collate_fn(batch)
    assert inputs_b.shape == (2, 64)
    assert targets_b.shape == (2, 64)
    assert torch.all(inputs_b[0, 3:] == pad_id)
    assert torch.all(targets_b[0, 3:] == IGNORE_INDEX)
    assert torch.all(inputs_b[1, 5:] == pad_id)
    assert torch.all(targets_b[1, 5:] == IGNORE_INDEX)
