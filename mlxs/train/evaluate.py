"""mlx train evaluate-mind — measure voice fidelity of a trained mind.

The question: does Hofstadter-LoRA actually sound like Hofstadter?

The probe: take the held-out source corpus (the LAST extras file from
~/benchmarks/Work/brilliant_minds/minds/<name>/), compute its bigram
fingerprint. Run the default probe battery through both the BASE model
(no LoRA) and the TRAINED mind. For each response, compute bigram
Jaccard with the held-out fingerprint. Voice-fidelity score is the
*shift*:

    score(mind) = mean( jaccard(adapter_response_i, target) )
                - mean( jaccard(base_response_i, target) )

Positive score means the LoRA moved the model toward the target. Zero
or negative means no shift, or the LoRA shifted *away* from the target
(possibly toward a different attractor — the v8/v11 progress note story).

This is intentionally a coarse metric — bigram Jaccard is a keyword-
gameable proxy. But it's diagnostic enough to tell us "this LoRA changed
something" vs "this LoRA changed nothing" and "this LoRA changed the
right thing direction-wise" — which is what we need at this stage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_MINDS_ROOT = Path.home() / "benchmarks" / "Work" / "brilliant_minds" / "minds"
_REPORTS_ROOT = Path.home() / ".mlx" / "train" / "evaluate"

_DEFAULT_PROBES: list[str] = [
    "What is consciousness?",
    "What is information?",
    "Why do paradoxes matter?",
    "How does meaning emerge from matter?",
    "What is the role of pattern in cognition?",
    "What is the deepest pattern in human thought?",
]


# ─── Tokenization ─────────────────────────────────────────────────────────

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _bigrams(text: str) -> set[str]:
    words = _tokenize(text)
    return {f"{a} {b}" for a, b in zip(words, words[1:])}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


# ─── Corpus selection ─────────────────────────────────────────────────────

def held_out_text(mind_name: str) -> str | None:
    d = _MINDS_ROOT / mind_name
    if not d.exists():
        return None
    extras = sorted(p for p in d.iterdir()
                    if p.is_file() and p.suffix == ".md" and p.name != "IDENTITY.md")
    if not extras:
        # Fall back to second half of IDENTITY.md
        identity = d / "IDENTITY.md"
        if identity.exists():
            text = identity.read_text()
            return text[len(text) // 2 :]
        return None
    # Take the last (alphabetically) — typically a flavor-rich extra
    return extras[-1].read_text()


# ─── Scoring ──────────────────────────────────────────────────────────────

def score_responses(responses: list[str], target_bg: set[str]) -> dict:
    if not responses:
        return {"mean": 0.0, "max": 0.0, "min": 0.0, "n": 0}
    scores = [jaccard(_bigrams(r), target_bg) for r in responses]
    return {
        "mean": sum(scores) / len(scores),
        "max": max(scores),
        "min": min(scores),
        "n": len(scores),
        "scores": scores,
    }


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_evaluate(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train evaluate-mind", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("name", nargs="?", help="Mind name (under ~/.mlx/adapters/minds/)")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--prompts", default=None,
                    help="Path to prompts file; default = built-in 6-probe battery")
    ap.add_argument("--eval-mode", default="bigram",
                    choices=("bigram", "marker", "embedding", "composite"),
                    help="Scoring mode (default: bigram)")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.name:
        print(_red("evaluate-mind needs a mind name"), file=sys.stderr)
        return 1

    from .inhabit import (
        resolve_adapter, load_model_with_lora, swap_adapter, zero_lora, _gen,
    )

    sf = resolve_adapter(args.name)
    if sf is None:
        print(_red(f"adapter not found: {args.name}"), file=sys.stderr)
        return 1

    target_text = held_out_text(args.name)
    if not target_text:
        print(_red(f"no source corpus for {args.name} at {_MINDS_ROOT / args.name}"),
              file=sys.stderr)
        return 1
    target_bg = _bigrams(target_text)
    print(_dim(f"  target corpus: {len(target_bg)} bigrams · eval-mode: {args.eval_mode}"))

    if args.prompts:
        path = Path(args.prompts).expanduser()
        prompts = [
            ln.strip() for ln in path.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    else:
        prompts = list(_DEFAULT_PROBES)
    print(_dim(f"  probes: {len(prompts)}"))

    model, tokenizer, repo = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )

    # Base run: zero LoRA, generate.
    print(_dim(f"  [base run]"))
    zero_lora(model)
    base_resp: list[str] = []
    for p in prompts:
        text, _, _ = _gen(model, tokenizer, p, system=None,
                          max_tokens=args.max_tokens, temperature=args.temp)
        base_resp.append(text)

    # Adapter run: load LoRA, generate.
    print(_dim(f"  [adapter run] {sf}"))
    swap_adapter(model, sf)
    adapter_resp: list[str] = []
    for p in prompts:
        text, _, _ = _gen(model, tokenizer, p, system=None,
                          max_tokens=args.max_tokens, temperature=args.temp)
        adapter_resp.append(text)

    if args.eval_mode == "bigram":
        base_score = score_responses(base_resp, target_bg)
        adapter_score = score_responses(adapter_resp, target_bg)
    else:
        from .eval_modes import score_many
        base_score = score_many(base_resp, target_text, mode=args.eval_mode,
                                model=model, tokenizer=tokenizer)
        adapter_score = score_many(adapter_resp, target_text, mode=args.eval_mode,
                                   model=model, tokenizer=tokenizer)
    shift = adapter_score["mean"] - base_score["mean"]

    print()
    print(_bold(_yellow(f"VOICE FIDELITY  ·  {args.name}")))
    print(f"  base    mean={base_score['mean']:.4f}  max={base_score['max']:.4f}")
    print(f"  adapter mean={adapter_score['mean']:.4f}  max={adapter_score['max']:.4f}")
    arrow = _green("▲") if shift > 0 else _red("▼") if shift < 0 else _dim("─")
    print(f"  shift   {arrow}  {shift:+.4f}    "
          f"{'(adapter shifted toward target)' if shift > 0 else '(adapter did not move toward target)' if shift <= 0 else ''}")
    print()

    # Per-prompt comparison
    print(_bold(_yellow("PER-PROMPT")))
    width = max(len(p) for p in prompts)
    width = min(width, 50)
    for p, b, a in zip(prompts, base_score["scores"], adapter_score["scores"]):
        delta = a - b
        m = _green("▲") if delta > 0 else _red("▼") if delta < 0 else _dim("─")
        print(f"  {(p[:width]).ljust(width)}  base={b:.3f}  adapter={a:.3f}  {m} {delta:+.3f}")

    _REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    report_path = _REPORTS_ROOT / f"{args.name}_{stamp}.json"
    report_path.write_text(json.dumps({
        "name": args.name,
        "ts": time.time(),
        "model": repo,
        "adapter": str(sf),
        "n_prompts": len(prompts),
        "n_target_bigrams": len(target_bg),
        "base": {"mean": base_score["mean"], "scores": base_score["scores"]},
        "adapter": {"mean": adapter_score["mean"], "scores": adapter_score["scores"]},
        "shift": shift,
        "responses": {"base": base_resp, "adapter": adapter_resp},
    }, indent=2))
    print()
    print(_dim(f"  report: {report_path}"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train evaluate-mind") + " — measure if a trained adapter sounds like its target")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train evaluate-mind douglas_hofstadter")
    print("  mlx train evaluate-mind claude_shannon --prompts ~/probes.txt")
    print()
    print(_dim("  reports: ~/.mlx/train/evaluate/<name>_<timestamp>.json"))
