"""mlx train inhabit / compare / choir — the observation tools.

These are how you LOOK at a trained adapter (or many) without doing more
training. They're how the 65th will eventually surface — by listening to
the choir and noticing what they have in common, what they argue about,
and what only emerges when several speak at once.

  inhabit <name>          load one adapter; chat with it
  compare <name1> <name2..>  load each in turn; ask the same prompt; show all responses
  choir <prompt>          load every trained mind sequentially; emit each
                          response with its name header; save full transcript
                          to ~/.mlx/train/choir/<timestamp>.json

`<name>` resolves in order: a path, an adapter slot under
~/.mlx/adapters/minds/, then ~/.mlx/adapters/operators/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)
from mlxs.models_registry import resolve as _resolve_model


_MIND_ADAPTERS = Path.home() / ".mlx" / "adapters" / "minds"
_OPERATOR_ADAPTERS = Path.home() / ".mlx" / "adapters" / "operators"
_CHOIR_LOG_DIR = Path.home() / ".mlx" / "train" / "choir"


# ─── Adapter resolution ───────────────────────────────────────────────────

def resolve_adapter(name_or_path: str) -> Path | None:
    """name → safetensors path, looking through:
       1. literal path (.safetensors or directory containing it)
       2. ~/.mlx/adapters/minds/<name>/adapter.safetensors
       3. ~/.mlx/adapters/operators/<name>/adapter.safetensors
    """
    p = Path(name_or_path).expanduser()
    if p.is_file() and p.suffix == ".safetensors":
        return p
    if p.is_dir():
        cand = p / "adapter.safetensors"
        if cand.exists():
            return cand
    for root in (_MIND_ADAPTERS, _OPERATOR_ADAPTERS):
        cand = root / name_or_path / "adapter.safetensors"
        if cand.exists():
            return cand
    return None


def list_trained_minds() -> list[tuple[str, Path]]:
    """All mind adapters currently on disk."""
    if not _MIND_ADAPTERS.exists():
        return []
    out: list[tuple[str, Path]] = []
    for d in sorted(_MIND_ADAPTERS.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
            continue
        sf = d / "adapter.safetensors"
        if sf.exists():
            out.append((d.name, sf))
    return out


def list_trained_operators() -> list[tuple[str, Path]]:
    if not _OPERATOR_ADAPTERS.exists():
        return []
    out: list[tuple[str, Path]] = []
    for d in sorted(_OPERATOR_ADAPTERS.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
            continue
        sf = d / "adapter.safetensors"
        if sf.exists():
            out.append((d.name, sf))
    return out


# ─── Shared model setup ───────────────────────────────────────────────────

def load_model_with_lora(model_alias: str, *, num_layers: int, rank: int,
                        scale: float, dropout: float = 0.0):
    repo = _resolve_model(model_alias)
    print(_bold(_cyan("[load]")) + _dim(f" {repo}"))
    from mlx_lm import load
    from mlx_lm.tuner import linear_to_lora_layers
    model, tokenizer = load(repo)
    linear_to_lora_layers(model, num_layers, {
        "rank": rank, "scale": scale, "dropout": dropout,
    })
    return model, tokenizer, repo


def swap_adapter(model, sf_path: Path) -> None:
    weights = mx.load(str(sf_path))
    nested = tree_unflatten(list(weights.items()))
    model.update(nested)
    mx.eval(model.parameters())


def zero_lora(model) -> None:
    """Reset all LoRA params to zero — for clean swaps between adapters."""
    flat = dict(tree_flatten(model.trainable_parameters()))
    zeros = {k: mx.zeros_like(v) for k, v in flat.items()}
    model.update(tree_unflatten(list(zeros.items())))
    mx.eval(model.parameters())


def _gen(model, tokenizer, prompt: str, *, system: str | None,
         max_tokens: int, temperature: float) -> tuple[str, float, int]:
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.models.cache import make_prompt_cache

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.encode(text, add_special_tokens=False)

    sampler = make_sampler(temp=temperature)
    cache = make_prompt_cache(model)
    chunks: list[str] = []
    n_tok = 0
    t0 = time.time()
    for resp in stream_generate(
        model, tokenizer, prompt=tokens, max_tokens=max_tokens,
        sampler=sampler, prompt_cache=cache,
    ):
        chunks.append(resp.text)
        n_tok += 1
    return ("".join(chunks), time.time() - t0, n_tok)


# ─── inhabit ──────────────────────────────────────────────────────────────

def _cmd_train_inhabit(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_inhabit_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train inhabit", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("name", nargs="?", help="Adapter name (mind or operator) or .safetensors path")
    ap.add_argument("--list", action="store_true", help="List trained adapters and exit")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--system", default=None,
                    help="Override system prompt (default: nothing — adapter speaks freely)")
    args = ap.parse_args(argv)

    if args.help:
        _print_inhabit_help()
        return 0
    if args.list or not args.name:
        _print_adapter_list()
        return 0

    sf = resolve_adapter(args.name)
    if sf is None:
        print(_red(f"adapter not found: {args.name}"), file=sys.stderr)
        _print_adapter_list()
        return 1

    model, tokenizer, repo = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )
    swap_adapter(model, sf)
    print(_green(f"  loaded adapter: {sf}"))
    print(_dim("  type a prompt; :exit to leave; :swap NAME to change adapter; :raw to clear adapter"))

    while True:
        try:
            line = input(_bold(_green("inhabit> ")))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        if line.startswith(":"):
            cmd, *rest = line[1:].split()
            if cmd in ("exit", "quit", "q"):
                break
            if cmd == "swap" and rest:
                cand = resolve_adapter(rest[0])
                if cand is None:
                    print(_red(f"  not found: {rest[0]}"))
                    continue
                swap_adapter(model, cand)
                print(_dim(f"  swapped → {cand}"))
                continue
            if cmd == "raw":
                zero_lora(model)
                print(_dim("  LoRA zeroed (base model voice)"))
                continue
            print(_red(f"  unknown: :{cmd}"))
            continue
        text, elapsed, n_tok = _gen(
            model, tokenizer, line,
            system=args.system, max_tokens=args.max_tokens, temperature=args.temp,
        )
        print()
        print(_dim("─" * 64))
        print(text)
        print(_dim("─" * 64))
        print(_dim(f"  {n_tok} tokens · {n_tok / max(elapsed, 0.01):.1f} tps · {elapsed:.2f}s"))
        print()
    return 0


# ─── compare ──────────────────────────────────────────────────────────────

def _cmd_train_compare(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_compare_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train compare", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("names", nargs="*", help="2+ adapter names (or paths)")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--system", default=None)
    ap.add_argument("--prompt", default=None,
                    help="One prompt to ask all of them; otherwise enter REPL mode")
    args = ap.parse_args(argv)

    if args.help:
        _print_compare_help()
        return 0
    if len(args.names) < 2:
        print(_red("compare needs at least 2 adapters"), file=sys.stderr)
        _print_adapter_list()
        return 1

    paths: list[tuple[str, Path]] = []
    for n in args.names:
        sf = resolve_adapter(n)
        if sf is None:
            print(_red(f"adapter not found: {n}"), file=sys.stderr)
            return 1
        paths.append((n, sf))

    model, tokenizer, _ = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )

    def ask(prompt: str) -> None:
        for name, sf in paths:
            swap_adapter(model, sf)
            text, elapsed, n_tok = _gen(
                model, tokenizer, prompt,
                system=args.system, max_tokens=args.max_tokens, temperature=args.temp,
            )
            print()
            print(_bold(_magenta(f"  ── {name} ──")))
            print(text)
            print(_dim(f"  {n_tok} tok · {n_tok / max(elapsed, 0.01):.1f} tps"))

    if args.prompt:
        ask(args.prompt)
        return 0

    print(_dim("  REPL mode: type a prompt to ask all loaded adapters; :exit to leave"))
    while True:
        try:
            line = input(_bold(_green("compare> ")))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        if line.startswith(":") and line[1:].split()[0] in ("exit", "quit", "q"):
            break
        ask(line)
    return 0


# ─── choir ────────────────────────────────────────────────────────────────

def _cmd_train_choir(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_choir_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train choir", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("prompt", nargs="?", help="Prompt to ask every trained mind")
    ap.add_argument("--prompts-file", default=None,
                    help="Read prompts from file (one per line); chains them")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--system", default=None)
    ap.add_argument("--include-operators", action="store_true",
                    help="Add ~/.mlx/adapters/operators/* to the choir too")
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap to first N adapters (testing)")
    args = ap.parse_args(argv)

    if args.help:
        _print_choir_help()
        return 0
    if not args.prompt and not args.prompts_file:
        print(_red("choir needs a prompt (or --prompts-file)"), file=sys.stderr)
        return 1

    minds = list_trained_minds()
    if args.include_operators:
        minds = minds + [(f"operator/{n}", p) for n, p in list_trained_operators()]
    if not minds:
        print(_red("no trained minds yet — run `mlx train minds --all` first"), file=sys.stderr)
        return 1
    if args.limit:
        minds = minds[: args.limit]

    prompts: list[str] = []
    if args.prompt:
        prompts.append(args.prompt)
    if args.prompts_file:
        for line in Path(args.prompts_file).expanduser().read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)

    model, tokenizer, repo = load_model_with_lora(
        args.model, num_layers=args.num_layers, rank=args.rank, scale=args.scale,
    )

    _CHOIR_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out_path = _CHOIR_LOG_DIR / f"choir_{stamp}.jsonl"

    print(_bold(_cyan(f"[choir]")) +
          _dim(f"  {len(minds)} adapters × {len(prompts)} prompts → {out_path}"))

    n_done = 0
    with out_path.open("w") as fh:
        for prompt in prompts:
            print()
            print(_bold(_yellow(f"PROMPT: ")) + prompt)
            print(_dim("─" * 64))
            for name, sf in minds:
                swap_adapter(model, sf)
                try:
                    text, elapsed, n_tok = _gen(
                        model, tokenizer, prompt,
                        system=args.system, max_tokens=args.max_tokens, temperature=args.temp,
                    )
                except Exception as e:
                    print(_red(f"  {name}: {type(e).__name__}: {e}"))
                    continue
                rec = {
                    "ts": time.time(),
                    "prompt": prompt,
                    "adapter": str(sf),
                    "name": name,
                    "model": repo,
                    "response": text,
                    "n_tok": n_tok,
                    "elapsed_s": elapsed,
                    "temperature": args.temp,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                snippet = text.replace("\n", " ").strip()[:120]
                print(f"  {_cyan(name):24s}  {_dim(snippet)}")
                n_done += 1
    print()
    print(_green(f"choir transcript: {out_path}"))
    print(_dim(f"  {n_done} responses captured"))
    return 0


# ─── help screens ─────────────────────────────────────────────────────────

def _print_inhabit_help() -> None:
    print(_bold("mlx train inhabit") + " — chat with one trained adapter")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train inhabit                    list available adapters")
    print("  mlx train inhabit --list             same")
    print("  mlx train inhabit douglas_hofstadter")
    print("  mlx train inhabit douglas_hofstadter --model llama-tiny --temp 0.7")
    print()
    print(_bold(_yellow("Inside")))
    print("  :swap NAME      switch to a different adapter (no model reload)")
    print("  :raw            zero the LoRA — listen to the base model voice")
    print("  :exit           leave")


def _print_compare_help() -> None:
    print(_bold("mlx train compare") + " — same prompt, multiple adapters")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train compare douglas_hofstadter claude_shannon richard_feynman")
    print("  mlx train compare hofstadter shannon --prompt 'What is information?'")
    print()
    print(_dim("  REPL: type prompts; :exit to leave"))


def _print_choir_help() -> None:
    print(_bold("mlx train choir") + " — every trained mind answers the same prompt")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train choir 'What is consciousness?'")
    print("  mlx train choir 'What is information?' --limit 8 --max-tokens 120")
    print("  mlx train choir --prompts-file frozen_battery.txt --include-operators")
    print()
    print(_bold(_yellow("Outputs")))
    print(f"  {_dim('transcript:')}  ~/.mlx/train/choir/choir_<timestamp>.jsonl")
    print(_dim("    one line per (adapter, prompt) — full response, timing, model"))
    print()
    print(_dim("  This is the pre-65th observation tool. Listen to the choir."))


def _print_adapter_list() -> None:
    minds = list_trained_minds()
    ops = list_trained_operators()
    if not minds and not ops:
        print(_dim("  no trained adapters yet"))
        print(_dim("    run `mlx train minds --all` or `mlx train operator --all`"))
        return
    if minds:
        print(_bold(_yellow(f"Trained minds  ({len(minds)})")))
        for name, _ in minds:
            print(f"  {_cyan(name)}")
    if ops:
        print()
        print(_bold(_yellow(f"Trained operators  ({len(ops)})")))
        for name, _ in ops:
            print(f"  {_cyan(name)}")
