"""CLI entrypoint for text generation from a trained GPT checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer
import torch

from llm.data.sft_data import ASSISTANT_HEADER
from llm.data.sft_data import USER_HEADER
from llm.data.tokenizer import EOS_TOKEN
from llm.models.config import GPTConfig
from llm.models.gpt import GPT
from llm.training.device import detect_best_device
from llm.training.trainer import find_latest_checkpoint


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a trained GPT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/v2"),
        help="Path to a .pt checkpoint file or a checkpoint directory.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/processed/v2/tokenizer.json"),
        help="Path to the trained tokenizer.json file.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Bonjour, ",
        help="Input prompt text.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0.0 for greedy decoding).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling cutoff (0 disables top-k).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus (top-p) sampling threshold in (0, 1] (1.0 disables top-p).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.15,
        help="Repetition penalty >= 1.0 (1.0 disables it).",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Wrap --prompt with the SFT chat template (Utilisateur / Assistant).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device: auto, cuda, mps, or cpu.",
    )
    return parser.parse_args()


def main() -> None:
    """Loads checkpoint and tokenizer, then generates text from `--prompt`."""
    args = _parse_args()
    device = (
        detect_best_device()
        if args.device == "auto"
        else torch.device(args.device)
    )

    ckpt_path = args.checkpoint
    if ckpt_path.is_dir():
        latest = find_latest_checkpoint(ckpt_path)
        if latest is None:
            raise FileNotFoundError(
                f"No ckpt_step_*.pt files found in {ckpt_path}."
            )
        ckpt_path = latest

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_config = payload.get("model_config") or GPTConfig()

    model = GPT(model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if not hasattr(tokenizer, "token_to_id") and hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    eos_id = tokenizer.token_to_id(EOS_TOKEN)

    prompt_text = args.prompt
    if args.chat:
        prompt_text = f"{USER_HEADER}{prompt_text}\n\n{ASSISTANT_HEADER}"

    encoded = tokenizer.encode(prompt_text)
    if not encoded.ids:
        raise ValueError("Prompt encoded to zero tokens.")

    idx = torch.tensor([encoded.ids], dtype=torch.long, device=device)
    top_k = args.top_k if args.top_k > 0 else None
    top_p = args.top_p if args.top_p < 1.0 else None
    output_ids = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=eos_id,
    )
    if args.chat:
        generated_ids = output_ids[0, len(encoded.ids) :].tolist()
        print(tokenizer.decode(generated_ids))
    else:
        print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
