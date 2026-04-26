"""mlx train converse — two trained minds in dialogue.

Two adapters take turns. Mind A produces a question or claim, Mind B
responds, A reacts, B reacts back. For N rounds. The transcript is saved
as JSONL — every turn carries its adapter and its full text.

This is the cross-mind cross-talk that the choir tool can't see (choir
asks the same prompt of every mind in parallel; converse asks one mind
to *react to another*). The transcripts are raw material for whatever
the eventual synthesis turns out to be.

Usage:
  mlx train converse <name_a> <name_b> --topic "What is information?"
  mlx train converse claude_shannon douglas_hofstadter --rounds 4
  mlx train converse hofstadter feynman --topic "..." --max-tokens 160 --temp 0.7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


_LOG_DIR = Path.home() / ".mlx" / "train" / "converse"


def _cmd_train_converse(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train converse", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("name_a", nargs="?")
    ap.add_argument("name_b", nargs="?")
    ap.add_argument("--topic", default="What is the deepest pattern in human thought?",
                    help="Opening prompt seeded to mind A")
    ap.add_argument("--rounds", type=int, default=3,
                    help="Each round = mind A + mind B response (default 3)")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.6)
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.name_a or not args.name_b:
        print(_red("converse needs two adapter names"), file=sys.stderr)
        return 1

    from .inhabit import (
        resolve_adapter, load_model_with_lora, swap_adapter, _gen,
    )

    sf_a = resolve_adapter(args.name_a)
    sf_b = resolve_adapter(args.name_b)
    if sf_a is None or sf_b is None:
        miss = args.name_a if sf_a is None else args.name_b
        print(_red(f"adapter not found: {miss}"), file=sys.stderr)
        return 1

    model, tokenizer, repo = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )

    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_path = _LOG_DIR / f"converse_{args.name_a}__{args.name_b}_{stamp}.jsonl"

    print(_bold(_cyan("[converse]")) +
          _dim(f"  {args.name_a} ↔ {args.name_b}  ·  rounds={args.rounds}"))
    print(_dim(f"  topic: {args.topic}"))
    print(_dim(f"  log:   {log_path}"))
    print()

    # Build the conversation as a growing list of messages, where the
    # current speaker alternates. For each turn we set the model's adapter
    # to the current speaker's, encode the *prior* dialogue as their
    # context, and generate.
    transcript: list[dict] = []
    log = log_path.open("w")

    def turn(speaker: str, sf, prior: list[dict], opening: str | None = None) -> str:
        swap_adapter(model, sf)
        if opening is not None:
            prompt = opening
            text, elapsed, n_tok = _gen(
                model, tokenizer, prompt,
                system=None, max_tokens=args.max_tokens, temperature=args.temp,
            )
        else:
            # Compose the prompt from the prior turns. Cast each prior turn
            # into "PERSPECTIVE NAME: text" form so the model has a clear
            # frame for who is talking.
            convo_lines: list[str] = [f"Topic: {args.topic}"]
            for t in prior:
                convo_lines.append(f"\n{t['speaker'].upper()}:\n{t['text']}")
            convo_lines.append(f"\n{speaker.upper()}:\n")
            prompt = "\n".join(convo_lines)
            text, elapsed, n_tok = _gen(
                model, tokenizer, prompt,
                system=None, max_tokens=args.max_tokens, temperature=args.temp,
            )
        rec = {
            "ts": time.time(),
            "speaker": speaker,
            "text": text,
            "n_tok": n_tok,
            "elapsed_s": elapsed,
        }
        transcript.append(rec)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        return text

    try:
        # Mind A opens.
        text = turn(args.name_a, sf_a, transcript, opening=args.topic)
        print(_bold(_magenta(f"── {args.name_a} ──")))
        print(text)
        print()

        for r in range(1, args.rounds + 1):
            # B reacts to everything so far.
            text = turn(args.name_b, sf_b, transcript)
            print(_bold(_magenta(f"── {args.name_b} (round {r}) ──")))
            print(text)
            print()
            if r == args.rounds:
                break
            # A reacts.
            text = turn(args.name_a, sf_a, transcript)
            print(_bold(_magenta(f"── {args.name_a} (round {r}) ──")))
            print(text)
            print()
    finally:
        log.close()

    print(_green(f"transcript: {log_path}"))
    print(_dim(f"  {len(transcript)} turns"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train converse") + " — pit two trained minds against each other")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train converse douglas_hofstadter claude_shannon")
    print("  mlx train converse hofstadter feynman --topic 'What is information?' --rounds 4")
    print()
    print(_bold(_yellow("Defaults")))
    print("  --rounds 3  --max-tokens 160  --temp 0.6  --model llama-tiny")
    print()
    print(_dim(f"  log: {_LOG_DIR}/converse_<a>__<b>_<timestamp>.jsonl"))
