"""mlx train pipeline — watch → auto bridge.

Pulls high-metacog turns out of a session file and feeds them as prompts
to one auto session against a target. The "the system noticed something
was interesting in this conversation, so let's train against it" path.

Usage:
  mlx train pipeline session.json --target hofstadter --turns 20
  mlx train pipeline transcript.jsonl --target DAW --target-kind operator
  mlx train pipeline session.json --target hofstadter --marker-threshold 3 --print
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


def _cmd_train_pipeline(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train pipeline", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("session", nargs="?",
                    help="Path to a session JSON or JSONL")
    ap.add_argument("--target", default=None,
                    help="Mind / operator name to train against")
    ap.add_argument("--target-kind", default="mind", choices=("mind", "operator"))
    ap.add_argument("--marker-threshold", type=int, default=2)
    ap.add_argument("--min-chars", type=int, default=120)
    ap.add_argument("--turns", type=int, default=20,
                    help="Cap to first N qualifying turns (0 = no cap)")
    ap.add_argument("--methods", default="gradient_lora,wave,mirror_descent,propagate",
                    help="Method pool for the auto run")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--eval-mode", default="bigram",
                    choices=("bigram", "marker", "embedding", "judge", "composite"))
    ap.add_argument("--print", action="store_true",
                    help="Don't run auto — just show what prompts would feed it")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.session:
        print(_red("pipeline needs a session path"), file=sys.stderr)
        return 1
    if not args.target:
        print(_red("pipeline needs --target"), file=sys.stderr)
        return 1

    from .watch import read_turns, score_turn

    path = Path(args.session).expanduser()
    if not path.exists():
        print(_red(f"path not found: {path}"), file=sys.stderr)
        return 1

    turns = read_turns(path)
    if not turns:
        print(_red("no turns parsed"), file=sys.stderr)
        return 1

    print(_bold(_cyan("[pipeline]")) +
          _dim(f"  parsed {len(turns)} turns from {path.name}"))

    # Filter to qualifying
    qualifying: list[str] = []
    for i, t in enumerate(turns, 1):
        ok, info = score_turn(t, marker_threshold=args.marker_threshold,
                              min_chars=args.min_chars)
        if ok:
            qualifying.append(t["prompt"])
            snippet = (t["response"].replace("\n", " "))[:80]
            print(f"  ✓ #{i:03d}  meta={info['metacog_n']}  {_dim(snippet)}")
    if not qualifying:
        print(_yellow("  no qualifying turns — nothing to feed auto"))
        return 0
    if args.turns and len(qualifying) > args.turns:
        qualifying = qualifying[: args.turns]
    print()
    print(_bold(_yellow(f"  → {len(qualifying)} prompts queued for auto")))

    if args.print:
        for p in qualifying:
            print(f"    {p}")
        return 0

    # Run auto with these prompts as the implicit corpus.
    # Auto reads prompts via mind/operator discovery; to feed our extracted
    # prompts we materialize them into a temp prompts file and override
    # the loop to use it. Simplest: drive `mlx train auto --explore` is
    # wrong (we want a real target); use a small wrapper that drives
    # auto.run_session directly with our prompts.
    from .auto import AutoConfig, run_session
    from .methods import has_method

    pool = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in pool if not has_method(m)]
    if bad:
        print(_red(f"unknown methods: {bad}"), file=sys.stderr)
        return 1

    cfg = AutoConfig(
        target_kind=args.target_kind,
        target=args.target,
        methods=pool,
        turns=len(qualifying),
        eval_every=max(2, len(qualifying) // 4),
        model_alias=args.model,
        eval_mode=args.eval_mode,
    )
    # auto.run_session uses the target's own corpus for prompts; we
    # monkey-patch by writing the qualifying prompts into the corpus
    # source path indirectly. Simplest robust path: write a temp prompts
    # file and tell auto to use it via the same env var convention used
    # by minds.py. For v0, we patch the resolver.
    from . import auto as auto_mod
    original = auto_mod._resolve_target_corpus

    def patched(_cfg):
        sys_text, _ = original(_cfg)
        return sys_text, qualifying
    auto_mod._resolve_target_corpus = patched
    try:
        summary = run_session(cfg)
    finally:
        auto_mod._resolve_target_corpus = original

    return 0 if "error" not in summary else 1


def _print_help() -> None:
    print(_bold("mlx train pipeline") + " — feed `watch`-qualifying prompts into one `auto` run")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train pipeline <session_path> --target <name>")
    print("  mlx train pipeline transcript.jsonl --target hofstadter --turns 20")
    print("  mlx train pipeline session.json --target DAW --target-kind operator --print")
    print()
    print(_bold(_yellow("Pipeline stages")))
    print("  1. parse session/transcript")
    print("  2. score every turn → keep those with metacog_n ≥ threshold")
    print("  3. run `mlx train auto` against --target with those prompts as the corpus")
    print()
    print(_dim("  the bridge between passive observation (`watch`) and active training (`auto`)."))
