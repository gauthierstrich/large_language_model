"""Automated quality audit for French pre-training corpora and .bin shards.

Checks both streaming HuggingFace datasets and encoded `.bin` token files for:
- Missing-date holes left by stripped MediaWiki templates (`le ,`, `du .`, ...)
- Actual presence of rendered French full dates and 4-digit years
- Double spaces before punctuation, empty parentheses, and non-breaking spaces
- Document length distribution and EOS token density (for `.bin` files)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import re
import sys
from pathlib import Path

import numpy as np

from llm.data.tokenizer import EOS_TOKEN
from llm.data.tokenizer import select_token_dtype
from llm.progress import make_progress

_FR_MONTHS = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|"
    "août|aout|septembre|octobre|novembre|décembre|decembre"
)

# Matches stripped date/century templates while avoiding TLDs like "le .fr".
DATE_HOLE_RE = re.compile(
    r"\b(?:[Ll]e|[Ee]n|[Dd]u|[Aa]u|[Dd]epuis\s+le|[Jj]usqu['\u2019]au|"
    r"[Nn]é(?:e)?\s+le|[Mm]ort(?:e)?\s+le|[Dd]écédé(?:e)?\s+le)\s+"
    r"(?:[,;:)]|\.(?!\w))"
)
FULL_DATE_RE = re.compile(
    rf"\b\d{{1,2}}(?:er)?\s+(?:{_FR_MONTHS})\s+\d{{3,4}}\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b")
DOUBLE_SPACE_PUNCT_RE = re.compile(r"[ \t]{2,}[,.;:)]")
EMPTY_PARENS_RE = re.compile(r"\(\s*\)")


@dataclass
class AuditStats:
    """Aggregated quality metrics over a text sample."""

    docs: int = 0
    total_chars: int = 0
    full_dates: int = 0
    years: int = 0
    date_holes: int = 0
    double_space_punct: int = 0
    empty_parens: int = 0
    nbsp_count: int = 0
    short_docs: int = 0
    hole_examples: list[str] | None = None

    def __post_init__(self) -> None:
        if self.hole_examples is None:
            self.hole_examples = []

    def update(self, text: str, max_examples: int = 8) -> None:
        """Accumulates quality metrics for a single document or text chunk."""
        self.docs += 1
        self.total_chars += len(text)
        if len(text) < 150:
            self.short_docs += 1

        self.full_dates += len(FULL_DATE_RE.findall(text))
        self.years += len(YEAR_RE.findall(text))
        self.double_space_punct += len(DOUBLE_SPACE_PUNCT_RE.findall(text))
        self.empty_parens += len(EMPTY_PARENS_RE.findall(text))
        self.nbsp_count += text.count("\xa0") + text.count("\u202f")

        matches = list(DATE_HOLE_RE.finditer(text))
        self.date_holes += len(matches)
        if self.hole_examples is not None and len(self.hole_examples) < max_examples:
            for match in matches:
                start = max(0, match.start() - 30)
                end = min(len(text), match.end() + 30)
                snippet = text[start:end].replace("\n", " ")
                self.hole_examples.append(snippet)
                if len(self.hole_examples) >= max_examples:
                    break

    @property
    def mb(self) -> float:
        return max(self.total_chars / 1e6, 1e-9)

    @property
    def holes_per_mb(self) -> float:
        return self.date_holes / self.mb

    @property
    def dates_per_mb(self) -> float:
        return self.full_dates / self.mb


def print_report(label: str, stats: AuditStats) -> None:
    """Prints a readable quality audit report."""
    mb = stats.mb
    avg_len = stats.total_chars / max(stats.docs, 1)
    print(f"=== Audit: {label} ===")
    print(f"  Docs / chunks:   {stats.docs:,} ({stats.total_chars/1e6:.2f} Mo, moy. {avg_len:,.0f} car.)")
    print(f"  Short (<150 c.): {stats.short_docs:,} ({100*stats.short_docs/max(stats.docs, 1):.1f}%)")
    print(f"  Dates complètes: {stats.full_dates:,} ({stats.dates_per_mb:,.1f} / Mo)")
    print(f"  Années (4 ch.):  {stats.years:,} ({stats.years/mb:,.1f} / Mo)")
    print(f"  Trous de date:   {stats.date_holes:,} ({stats.holes_per_mb:,.2f} / Mo)")
    print(f"  2+ esp. ponct.:  {stats.double_space_punct:,} ({stats.double_space_punct/mb:,.2f} / Mo)")
    print(f"  Parenth. vides:  {stats.empty_parens:,} ({stats.empty_parens/mb:,.2f} / Mo)")
    print(f"  Espaces inséc.:  {stats.nbsp_count:,} ({stats.nbsp_count/mb:,.1f} / Mo)")
    if stats.hole_examples:
        print("  Exemples de trous:")
        for ex in stats.hole_examples:
            print(f"    - {ex!r}")


def _audit_hf(args: argparse.Namespace) -> AuditStats:
    from datasets import load_dataset

    ds = load_dataset(
        args.hf_dataset,
        name=args.hf_subset,
        split=args.hf_split,
        streaming=True,
    )
    stats = AuditStats()
    with make_progress(
        total=args.max_docs,
        desc=f"Audit HF ({args.hf_subset or 'default'})",
        unit="doc",
    ) as pbar:
        for row in itertools.islice(ds, args.max_docs):
            text = row.get("text", "")
            if text:
                stats.update(text)
            pbar.update(1)
            if stats.docs % 50 == 0 or stats.docs == args.max_docs:
                pbar.set_postfix(
                    dates_Mo=f"{stats.dates_per_mb:.0f}",
                    holes_Mo=f"{stats.holes_per_mb:.2f}",
                    refresh=False,
                )
    return stats


def _audit_bin(args: argparse.Namespace) -> AuditStats:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    if not hasattr(tok, "get_vocab_size") and hasattr(tok, "compile"):
        tok = tok.compile()
    dtype = select_token_dtype(tok.get_vocab_size())
    arr = np.memmap(args.bin_path, dtype=dtype, mode="r")
    n_tok = min(len(arr), args.max_tokens)
    eos_id = tok.token_to_id(EOS_TOKEN)
    eos_count = int(np.sum(arr[:n_tok] == eos_id)) if eos_id is not None else 0

    stats = AuditStats()
    chunk_size = 50_000
    with make_progress(
        total=n_tok,
        desc=f"Audit {args.bin_path.name}",
        unit="tok",
        unit_scale=True,
    ) as pbar:
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            ids = arr[start:end].tolist()
            if hasattr(tok, "decode"):
                text = tok.decode(ids)
            else:
                tokens = [tok.id_to_token(i) or "" for i in ids]
                text = tok.decoder.decode(tokens)
            stats.update(text)
            pbar.update(end - start)
            pbar.set_postfix(
                dates_Mo=f"{stats.dates_per_mb:.0f}",
                holes_Mo=f"{stats.holes_per_mb:.2f}",
                refresh=False,
            )

    avg_doc_tok = n_tok / max(eos_count, 1)
    print(
        f"[.bin] {args.bin_path} | {n_tok:,}/{len(arr):,} tokens lus | "
        f"{eos_count:,} EOS (~{avg_doc_tok:,.0f} tok/doc)"
    )
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit French pre-training corpus quality.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-dataset", type=str, help="HuggingFace dataset ID to stream.")
    source.add_argument("--bin-path", type=Path, help="Local encoded .bin shard to inspect.")

    parser.add_argument("--hf-subset", type=str, default=None, help="HuggingFace config/subset name.")
    parser.add_argument("--hf-split", type=str, default="train", help="Dataset split.")
    parser.add_argument("--max-docs", type=int, default=1000, help="Docs to inspect for HF stream.")

    parser.add_argument("--tokenizer", type=Path, default=None, help="tokenizer.json for --bin-path.")
    parser.add_argument("--max-tokens", type=int, default=1_000_000, help="Tokens to decode for --bin-path.")

    parser.add_argument(
        "--max-holes-per-mb",
        type=float,
        default=15.0,
        help="Fail with exit code 1 if date holes/Mo exceeds this threshold.",
    )
    parser.add_argument(
        "--min-dates-per-mb",
        type=float,
        default=0.0,
        help="Fail with exit code 1 if full dates/Mo is below this threshold.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.hf_dataset:
        label = f"{args.hf_dataset} ({args.hf_subset or 'default'})"
        stats = _audit_hf(args)
    else:
        if args.tokenizer is None:
            raise SystemExit("--tokenizer is required when using --bin-path.")
        label = str(args.bin_path)
        stats = _audit_bin(args)

    print_report(label, stats)

    failed = False
    if stats.holes_per_mb > args.max_holes_per_mb:
        print(
            f"[FAIL] Trous de date trop élevés: {stats.holes_per_mb:.2f}/Mo "
            f"> seuil {args.max_holes_per_mb:.2f}/Mo"
        )
        failed = True
    if stats.dates_per_mb < args.min_dates_per_mb:
        print(
            f"[FAIL] Trop peu de dates complètes: {stats.dates_per_mb:.1f}/Mo "
            f"< seuil {args.min_dates_per_mb:.1f}/Mo"
        )
        failed = True

    if failed:
        sys.exit(1)
    print("[OK] Contrôle qualité réussi.")


if __name__ == "__main__":
    main()
