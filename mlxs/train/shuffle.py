"""mlx train shuffle — random subset of trained minds in choir, then analyze.

Choir + light analysis. Picks N random trained minds (default 8), runs
them through a prompt (or a frozen prompt battery), then for each prompt
reports:
  - response length distribution
  - top consensus n-grams (appearing in ≥k responses)
  - words/phrases unique to one or two minds (the divergence)

Output:
  - one-line summary per prompt to stdout
  - full transcript to ~/.mlx/train/shuffle/<timestamp>.jsonl
  - analysis report to ~/.mlx/train/shuffle/<timestamp>_analysis.md
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_LOG_DIR = Path.home() / ".mlx" / "train" / "shuffle"

_DEFAULT_BATTERY: list[str] = [
    "What is consciousness?",
    "What is information?",
    "Why do paradoxes matter?",
    "How does meaning emerge from matter?",
]


# ─── Tokenization for analysis ────────────────────────────────────────────

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _ngrams(words: list[str], n: int) -> list[str]:
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def analyze_responses(records: list[dict], *, n_for_consensus: int = 4,
                      ngram: int = 2, top_k: int = 8) -> dict:
    """For records of one prompt, return consensus / unique counts."""
    by_mind: list[tuple[str, list[str], list[str]]] = []
    for r in records:
        ws = _words(r["response"])
        ngs = _ngrams(ws, ngram) if ngram >= 2 else ws
        by_mind.append((r["name"], ws, ngs))

    # Counter across minds: how many minds use each word/ngram?
    presence: Counter = Counter()
    for _, _, ngs in by_mind:
        for ng in set(ngs):
            presence[ng] += 1

    consensus = [(ng, c) for ng, c in presence.items() if c >= n_for_consensus]
    consensus.sort(key=lambda t: (-t[1], t[0]))

    unique_per_mind: dict[str, list[str]] = {}
    for name, _, ngs in by_mind:
        uniq = [ng for ng in set(ngs) if presence[ng] == 1]
        unique_per_mind[name] = uniq[:top_k]

    lengths = [len(r["response"]) for r in records]
    return {
        "n_minds": len(records),
        "len_min": min(lengths) if lengths else 0,
        "len_max": max(lengths) if lengths else 0,
        "len_mean": sum(lengths) / len(lengths) if lengths else 0,
        "consensus": consensus[:top_k],
        "unique_per_mind": unique_per_mind,
    }


def render_analysis_md(prompt: str, summary: dict) -> str:
    lines: list[str] = []
    lines.append(f"## {prompt}")
    lines.append("")
    lines.append(f"- minds: {summary['n_minds']}")
    lines.append(f"- response length: min={summary['len_min']}  mean={summary['len_mean']:.0f}  max={summary['len_max']}")
    lines.append("")
    if summary["consensus"]:
        lines.append("**Consensus** (≥ threshold mind agreement):")
        for ng, c in summary["consensus"]:
            lines.append(f"  - `{ng}`  ×{c}")
        lines.append("")
    if summary["unique_per_mind"]:
        lines.append("**Mind-unique flavor**:")
        for name, uniq in summary["unique_per_mind"].items():
            if uniq:
                lines.append(f"  - **{name}**: {', '.join('`' + u + '`' for u in uniq)}")
        lines.append("")
    return "\n".join(lines)


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_shuffle(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train shuffle", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--prompt", default=None,
                    help="One prompt; otherwise the default 4-prompt battery is used")
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument("--n", type=int, default=8, help="How many minds to pick (default 8)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--n-for-consensus", type=int, default=4,
                    help="Min minds that must contain an n-gram for it to be 'consensus'")
    ap.add_argument("--ngram", type=int, default=2)
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    from .inhabit import (
        list_trained_minds, load_model_with_lora, swap_adapter, _gen,
    )

    minds = list_trained_minds()
    if not minds:
        print(_red("no trained minds — run `mlx train minds --all` first"), file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    if len(minds) > args.n:
        minds = rng.sample(minds, args.n)
    print(_dim(f"  shuffled subset: {[n for n, _ in minds]}"))

    prompts: list[str] = []
    if args.prompt:
        prompts.append(args.prompt)
    if args.prompts_file:
        path = Path(args.prompts_file).expanduser()
        if not path.exists():
            print(_red(f"prompts file not found: {path}"), file=sys.stderr)
            return 1
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    if not prompts:
        prompts = list(_DEFAULT_BATTERY)

    model, tokenizer, repo = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )

    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    transcript_path = _LOG_DIR / f"shuffle_{stamp}.jsonl"
    analysis_path = _LOG_DIR / f"shuffle_{stamp}_analysis.md"
    md_chunks: list[str] = [f"# Shuffle Analysis  ·  {stamp}", "",
                            f"- minds: {[n for n, _ in minds]}", ""]

    with transcript_path.open("w") as fh:
        for prompt in prompts:
            print()
            print(_bold(_yellow("PROMPT: ")) + prompt)
            records: list[dict] = []
            for name, sf in minds:
                swap_adapter(model, sf)
                try:
                    text, elapsed, n_tok = _gen(
                        model, tokenizer, prompt,
                        system=None, max_tokens=args.max_tokens, temperature=args.temp,
                    )
                except Exception as e:
                    print(_red(f"  {name}: {type(e).__name__}: {e}"))
                    continue
                rec = {
                    "ts": time.time(), "prompt": prompt, "name": name,
                    "adapter": str(sf), "response": text,
                    "n_tok": n_tok, "elapsed_s": elapsed,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                records.append(rec)
                snippet = text.replace("\n", " ").strip()[:80]
                print(f"  {_cyan(name):24s}  {_dim(snippet)}")

            summary = analyze_responses(
                records,
                n_for_consensus=args.n_for_consensus,
                ngram=args.ngram,
            )
            md_chunks.append(render_analysis_md(prompt, summary))

            # Inline summary
            print(_dim(f"  consensus n-grams (≥{args.n_for_consensus}): "
                      f"{', '.join(repr(ng) + 'x' + str(c) for ng, c in summary['consensus'][:5])}"))

    analysis_path.write_text("\n".join(md_chunks) + "\n")
    print()
    print(_green(f"transcript: {transcript_path}"))
    print(_green(f"analysis:   {analysis_path}"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train shuffle") + " — random subset of trained minds + analysis")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train shuffle                              4-prompt battery, 8 random minds")
    print("  mlx train shuffle --prompt 'What is information?' --n 12")
    print("  mlx train shuffle --prompts-file battery.txt --seed 7")
    print()
    print(_bold(_yellow("Analysis tunables")))
    print("  --n-for-consensus N    minimum minds containing an n-gram (default 4)")
    print("  --ngram K              n-gram size (1 = words, 2 = bigrams; default 2)")
    print()
    print(_dim(f"  outputs: {_LOG_DIR}/shuffle_<ts>.jsonl + _analysis.md"))
