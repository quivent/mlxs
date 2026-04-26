"""mlx train cycle — train ONE adapter by rotating through multiple minds.

Distinct from `mlx train minds --all` (which produces N separate
adapters) and from the `--cycle methods` flag (which rotates training
*methods*). Here the rotation is over MIND CONTEXTS:

  - Each turn samples one mind from the cycle list.
  - That mind's IDENTITY.md becomes the system prompt for the turn.
  - The training prompt is drawn from that mind's corpus (or the default
    battery if no corpus is present).
  - The same single LoRA receives the update.

Result: a single adapter trained under N contexts in rotation. Whether
this is interestingly different from a fresh LoRA on the union, or from
post-hoc merging the N per-mind adapters, is exactly the kind of
question the synthesis-by-tooling design (b) wants us to answer
empirically.

Usage:
  mlx train cycle hofstadter shannon feynman                      training defaults
  mlx train cycle hofstadter shannon --turns 60 --method gradient_lora
  mlx train cycle --all-minds-with-adapters --turns 200            cycle whatever is trained
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_CYCLES_ROOT = Path.home() / ".mlx" / "adapters" / "cycles"
_RUN_ROOT = Path.home() / ".mlx" / "train" / "cycles"


def _cmd_train_cycle(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train cycle", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("names", nargs="*", help="Mind names to cycle through")
    ap.add_argument("--all-minds-with-adapters", action="store_true",
                    help="Cycle through every mind that already has an adapter")
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle", action="store_true",
                    help="Shuffle the rotation order (default: round-robin)")
    ap.add_argument("--out", default=None, help="Output adapter name")

    # Forwarded to `mlx train live`
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--method", default="gradient_lora")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--hp", action="append", default=[])
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    from .minds import discover_minds, prompts_for, system_for
    from .inhabit import list_trained_minds

    available = {m["name"]: m for m in discover_minds()}
    if not available:
        print(_red("no minds discovered in registry"), file=sys.stderr)
        return 1

    target_names: list[str]
    if args.all_minds_with_adapters:
        target_names = [n for n, _ in list_trained_minds() if n in available]
        if not target_names:
            print(_red("no trained minds yet — pass names explicitly or run `mlx train minds --all` first"),
                  file=sys.stderr)
            return 1
    elif args.names:
        target_names = list(args.names)
    else:
        print(_red("cycle needs mind names (or --all-minds-with-adapters)"), file=sys.stderr)
        return 1

    bad = [n for n in target_names if n not in available]
    if bad:
        print(_red(f"unknown minds: {bad}"), file=sys.stderr)
        return 1
    print(_dim(f"  cycle: {' → '.join(target_names)}  ·  turns={args.turns}"))

    # Build the per-turn schedule.
    rng = random.Random(args.seed)
    schedule: list[str] = []
    if args.shuffle:
        for _ in range(args.turns):
            schedule.append(rng.choice(target_names))
    else:
        for i in range(args.turns):
            schedule.append(target_names[i % len(target_names)])

    # Build a flat prompts file. Each line is just a prompt; the system
    # prompt rotation is captured separately by writing per-turn manifest.
    out_name = args.out or f"cycle_{'_'.join(target_names)[:48]}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = _RUN_ROOT / out_name
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = run_dir / "prompts.txt"
    schedule_path = run_dir / "schedule.jsonl"

    # Per turn pick a prompt from the active mind's corpus.
    rng2 = random.Random(args.seed + 1)
    prompts_lines: list[str] = []
    sched_lines: list[dict] = []
    for turn_idx, name in enumerate(schedule, 1):
        m = available[name]
        ps = prompts_for(m)
        if not ps:
            ps = ["What is the deepest pattern in human thought?"]
        prompt = rng2.choice(ps)
        prompts_lines.append(prompt)
        sched_lines.append({"turn": turn_idx, "mind": name, "prompt": prompt})
    prompts_path.write_text("\n".join(prompts_lines) + "\n")
    schedule_path.write_text("\n".join(json.dumps(s) for s in sched_lines) + "\n")

    # We can't rotate the system prompt mid-session through the standard
    # `mlx train live` invocation — it's set once and held. So we use the
    # FIRST mind's IDENTITY as the system anchor and rely on the prompt
    # diversity (which is already cycling through the chosen minds) to
    # spread the training. This is a v0 simplification; a richer cycle
    # that re-:system'd each turn would require driving the REPL directly.
    # The schedule file records exactly what was sampled per turn, so the
    # variant can be evaluated post-hoc.
    anchor = available[target_names[0]]
    system_text = system_for(anchor)

    print(_dim(f"  system anchor: {target_names[0]} ({len(system_text)} chars)"))
    print(_dim(f"  prompts file:  {prompts_path}"))
    print(_dim(f"  schedule:      {schedule_path}"))

    from .cli import _cmd_train_live
    argv_live = [
        "--model", args.model,
        "--method", args.method,
        "--num-layers", str(args.num_layers),
        "--rank", str(args.rank),
        "--scale", str(args.scale),
        "--max-tokens", str(args.max_tokens),
        "--temp", str(args.temp),
        "--prompts", str(prompts_path),
        "--auto",
        "--system", system_text,
        "--run-root", str(run_dir),
    ]
    for hp in args.hp:
        argv_live += ["--hp", hp]

    rc = _cmd_train_live(argv_live)
    if rc != 0:
        return rc

    # Find the live-train run dir and copy adapter to the canonical cycle slot.
    runs = sorted(
        (d for d in run_dir.iterdir() if d.is_dir() and (d / "adapter.safetensors").exists()),
        key=lambda d: d.stat().st_mtime,
    )
    if not runs:
        print(_red("no run dir produced"), file=sys.stderr)
        return 1
    latest = runs[-1]

    import shutil
    dst_dir = _CYCLES_ROOT / out_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest / "adapter.safetensors", dst_dir / "adapter.safetensors")
    cfg = latest / "adapter_config.json"
    if cfg.exists():
        shutil.copy2(cfg, dst_dir / "adapter_config.json")
    (dst_dir / "cycle_metadata.json").write_text(json.dumps({
        "minds": target_names,
        "turns": args.turns,
        "shuffle": args.shuffle,
        "seed": args.seed,
        "method": args.method,
        "model": args.model,
        "anchor_mind": target_names[0],
        "schedule_path": str(schedule_path),
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    print()
    print(_green(f"cycle adapter → {dst_dir / 'adapter.safetensors'}"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train cycle") + " — train ONE adapter by rotating mind contexts")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train cycle hofstadter shannon feynman --turns 60")
    print("  mlx train cycle --all-minds-with-adapters --turns 200")
    print("  mlx train cycle hofstadter shannon --shuffle --method gradient_lora")
    print()
    print(_dim(f"  outputs: {_CYCLES_ROOT}/<out>/adapter.safetensors"))
