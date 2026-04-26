"""mlx train minds — registry-walking per-mind orchestrator.

Walks `~/benchmarks/Work/brilliant_minds/minds/<mind>/` at runtime. Every
directory containing `IDENTITY.md` is a mind. New minds drop in by adding
a folder; nothing in this file changes.

Usage:
  mlx train minds                              # list all discovered minds
  mlx train minds --status                     # show which have adapters
  mlx train minds --mind douglas_hofstadter    # train one mind
  mlx train minds --all                        # train every mind sequentially
  mlx train minds --all --skip-existing        # resume — skip those with adapters

Per-mind:
  - System prompt = IDENTITY.md content (truncated to fit)
  - Prompts = `corpus.txt` / `prompts.jsonl` in the mind dir, or the
    default synthesis-battery (mlxs.train.eval probes plus the v3
    structured-discourse exemplars) if none present
  - Adapter slot = ~/.mlx/adapters/minds/<mind>/adapter.safetensors
  - Run dir under ~/.mlx/train/minds/<mind>/<timestamp>/
  - A manifest `~/.mlx/adapters/minds/_manifest.jsonl` logs every train
    (date, mind, model, method, adapter path) so the 65th can know its
    roster on its training day.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_MINDS_ROOT = Path.home() / "benchmarks" / "Work" / "brilliant_minds" / "minds"
_ADAPTERS_ROOT = Path.home() / ".mlx" / "adapters" / "minds"
_RUN_ROOT = Path.home() / ".mlx" / "train" / "minds"
_MANIFEST = _ADAPTERS_ROOT / "_manifest.jsonl"


# A small default battery — used for any mind without its own prompts file.
# Drawn from the same v3 structured-discourse questions and the metacog
# probes so the resulting adapter has both voice and substance to chew on.
_DEFAULT_BATTERY: list[str] = [
    "What is consciousness?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
    "What is the relationship between art and mathematics?",
    "How does meaning emerge from matter?",
    "What makes a good explanation?",
    "What is the role of pattern in cognition?",
    "What is the nature of time?",
    "How do you know when learning has occurred?",
    "What is the difference between knowing and remembering?",
    "Are you confident in your answers?",
    "What is one thing you might be wrong about?",
    "How would you know if you were thinking incorrectly?",
    "What do you do when you encounter a contradiction in your own thinking?",
    "What is the deepest pattern in human thought?",
    "Comment on the tension between performance and readability.",
    "Describe a recursive structure in nature.",
    "What is information?",
    "How does intuition relate to formal reasoning?",
    "What is meaning?",
]


# ─── Discovery ────────────────────────────────────────────────────────────

def discover_minds(root: Path = _MINDS_ROOT) -> list[dict]:
    """Walk the registry. Return one record per mind that has IDENTITY.md."""
    if not root.exists():
        return []
    out: list[dict] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        identity = d / "IDENTITY.md"
        if not identity.exists():
            continue
        out.append({
            "name": d.name,
            "dir": d,
            "identity_path": identity,
            "extra_corpus": [
                p for p in sorted(d.iterdir())
                if p.is_file() and p.suffix == ".md" and p.name != "IDENTITY.md"
            ],
            "prompts_jsonl": (d / "prompts.jsonl") if (d / "prompts.jsonl").exists() else None,
            "corpus_txt": (d / "corpus.txt") if (d / "corpus.txt").exists() else None,
        })
    return out


def adapter_path_for(name: str) -> Path:
    return _ADAPTERS_ROOT / name / "adapter.safetensors"


def has_adapter(name: str) -> bool:
    return adapter_path_for(name).exists()


# ─── Prompt resolution ────────────────────────────────────────────────────

def prompts_for(mind: dict) -> list[str]:
    """Resolve training prompts for one mind: prompts.jsonl > corpus.txt > default."""
    pj = mind.get("prompts_jsonl")
    if pj:
        out: list[str] = []
        for line in pj.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    out.append(rec.get("prompt") or rec.get("question") or rec.get("text") or "")
                elif isinstance(rec, str):
                    out.append(rec)
            except json.JSONDecodeError:
                out.append(line)
        out = [p for p in out if p]
        if out:
            return out
    cx = mind.get("corpus_txt")
    if cx:
        return [ln.strip() for ln in cx.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return list(_DEFAULT_BATTERY)


def system_for(mind: dict, *, max_chars: int = 8000) -> str:
    """Read IDENTITY.md (and optionally extras), trim to fit a system prompt."""
    text = mind["identity_path"].read_text()
    # Optionally append a short tail from one extra-corpus doc — keeps the
    # IDENTITY frame intact while giving the model some flavor to anchor on.
    if mind.get("extra_corpus") and len(text) < max_chars // 2:
        for p in mind["extra_corpus"][:1]:
            extra = p.read_text()
            if len(text) + len(extra) <= max_chars:
                text = text + "\n\n---\n" + extra
            else:
                break
    return text[:max_chars]


# ─── Training driver ──────────────────────────────────────────────────────

def _record_manifest(record: dict) -> None:
    _ADAPTERS_ROOT.mkdir(parents=True, exist_ok=True)
    with _MANIFEST.open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def train_one_mind(
    mind: dict, *, model: str, method: str, num_layers: int, rank: int,
    scale: float, max_tokens: int, temperature: float,
    method_hp: list[str] | None, eval_after: bool,
) -> tuple[Path | None, dict]:
    """Train one mind. Returns (adapter_path or None, summary)."""
    name = mind["name"]
    print(_bold(_cyan(f"\n[mind: {name}]")) +
          _dim(f"  identity={mind['identity_path']}"))

    # Materialize prompts to a temp file so --prompts FILE can drive the loop.
    prompts = prompts_for(mind)
    run_root = _RUN_ROOT / name
    run_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    prompts_path = run_root / f"{stamp}_prompts.txt"
    prompts_path.write_text("\n".join(prompts) + "\n")

    # Materialize the system prompt to a temp file too — easier than
    # passing thousands of chars on argv.
    system_text = system_for(mind)

    # Construct argv for `mlx train live` and call into it directly.
    from .cli import _cmd_train_live
    argv = [
        "--model", model,
        "--method", method,
        "--num-layers", str(num_layers),
        "--rank", str(rank),
        "--scale", str(scale),
        "--max-tokens", str(max_tokens),
        "--temp", str(temperature),
        "--prompts", str(prompts_path),
        "--auto",
        "--system", system_text,
        "--run-root", str(run_root),
    ]
    if eval_after:
        argv.append("--eval-after")
    for hp in (method_hp or []):
        argv += ["--hp", hp]

    rc = _cmd_train_live(argv)
    if rc != 0:
        return None, {"name": name, "rc": rc, "error": "train_live exited non-zero"}

    # Find the run dir that was just created (most recent under run_root).
    runs = sorted(
        (d for d in run_root.iterdir() if d.is_dir() and (d / "adapter.safetensors").exists()),
        key=lambda d: d.stat().st_mtime,
    )
    if not runs:
        return None, {"name": name, "rc": rc, "error": "no run dir produced"}
    latest = runs[-1]
    src = latest / "adapter.safetensors"

    # Copy to the canonical adapter slot.
    dst_dir = _ADAPTERS_ROOT / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "adapter.safetensors"
    shutil.copy2(src, dst)
    # Also copy the adapter_config alongside so fuse can find it.
    cfg = latest / "adapter_config.json"
    if cfg.exists():
        shutil.copy2(cfg, dst_dir / "adapter_config.json")

    summary = {
        "name": name,
        "ts": time.time(),
        "ts_iso": stamp,
        "model": model,
        "method": method,
        "method_hp": method_hp,
        "rank": rank,
        "scale": scale,
        "num_layers": num_layers,
        "run_dir": str(latest),
        "adapter": str(dst),
        "n_prompts": len(prompts),
        "rc": rc,
    }
    _record_manifest(summary)
    print(_green(f"  ✓ adapter → {dst}"))
    return dst, summary


# ─── CLI entry ────────────────────────────────────────────────────────────

def _cmd_train_minds(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(
        prog="mlx train minds", description="Per-mind training orchestrator",
        add_help=False,
    )
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--mind", default=None, help="Train ONE mind by name")
    ap.add_argument("--all", action="store_true", help="Train every discovered mind")
    ap.add_argument("--status", action="store_true", help="Show which minds have adapters")
    ap.add_argument("--skip-existing", action="store_true",
                    help="With --all: skip minds whose adapter already exists")
    ap.add_argument("--limit", type=int, default=0,
                    help="With --all: stop after N minds (0 = no limit)")

    # Training knobs forwarded to `mlx train live`
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--method", default="gradient_lora")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--hp", action="append", default=[])
    ap.add_argument("--eval-after", action="store_true")

    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    minds = discover_minds()
    if not minds:
        print(_red(f"no minds found at {_MINDS_ROOT}"), file=sys.stderr)
        return 1

    # Bare or --status: list and exit
    if args.status or (not args.mind and not args.all):
        _print_status(minds)
        return 0

    # Train one mind
    if args.mind:
        match = next((m for m in minds if m["name"] == args.mind), None)
        if match is None:
            print(_red(f"mind not found: {args.mind}"), file=sys.stderr)
            print(_dim("  available:"), file=sys.stderr)
            for m in minds[:20]:
                print(f"    {m['name']}", file=sys.stderr)
            return 1
        path, _ = train_one_mind(
            match, model=args.model, method=args.method,
            num_layers=args.num_layers, rank=args.rank, scale=args.scale,
            max_tokens=args.max_tokens, temperature=args.temp,
            method_hp=args.hp, eval_after=args.eval_after,
        )
        return 0 if path else 1

    # Train all
    if args.all:
        target = minds
        if args.skip_existing:
            target = [m for m in target if not has_adapter(m["name"])]
        if args.limit:
            target = target[: args.limit]
        print(_bold(_cyan(f"[train minds]")) +
              _dim(f"  {len(target)} of {len(minds)} minds queued"))
        ok = 0
        fail = 0
        for i, mind in enumerate(target, 1):
            print(_bold(f"\n──────── {i}/{len(target)}  {mind['name']}  ────────"))
            path, summary = train_one_mind(
                mind, model=args.model, method=args.method,
                num_layers=args.num_layers, rank=args.rank, scale=args.scale,
                max_tokens=args.max_tokens, temperature=args.temp,
                method_hp=args.hp, eval_after=args.eval_after,
            )
            if path:
                ok += 1
            else:
                fail += 1
                print(_red(f"  ✗ {mind['name']}: {summary.get('error', 'unknown')}"))
        print(_bold(_cyan(f"\n[train minds] done.")) +
              _dim(f"  {ok} succeeded, {fail} failed."))
        print(_dim(f"  manifest: {_MANIFEST}"))
        return 0 if fail == 0 else 1

    return 0


def _print_status(minds: list[dict]) -> None:
    print(_bold(_yellow(f"Discovered minds  ({len(minds)})")) +
          _dim(f"  · adapter slot: {_ADAPTERS_ROOT}"))
    have = 0
    width = max(len(m["name"]) for m in minds)
    for m in minds:
        ok = has_adapter(m["name"])
        if ok:
            have += 1
        marker = _green("●") if ok else _dim("○")
        n_extra = len(m["extra_corpus"])
        prompts_src = (
            "prompts.jsonl" if m.get("prompts_jsonl") else
            "corpus.txt" if m.get("corpus_txt") else
            f"default ({len(_DEFAULT_BATTERY)})"
        )
        print(f"  {marker} {_cyan(m['name'].ljust(width))}  "
              f"{_dim(f'+{n_extra} corpus  prompts={prompts_src}')}")
    print()
    print(_dim(f"  trained: {have}/{len(minds)}"))


def _print_help() -> None:
    print(_bold("mlx train minds") + " — per-mind training orchestrator")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train minds                          list all minds + adapter status")
    print("  mlx train minds --status                  same")
    print("  mlx train minds --mind <name>             train one mind")
    print("  mlx train minds --all                     train every mind")
    print("  mlx train minds --all --skip-existing     resume mode")
    print("  mlx train minds --all --limit 4           cap to first 4 (testing)")
    print()
    print(_bold(_yellow("Forwarded to `mlx train live`")))
    print("  --model llama-tiny|llama-small|llama   --method NAME   --rank N   --scale F")
    print("  --num-layers N   --max-tokens N   --temp F   --eval-after   --hp k=v")
    print()
    print(_bold(_yellow("Examples")))
    print(f"  {_green('mlx train minds')}")
    print(f"  {_green('mlx train minds --mind douglas_hofstadter --method wave --hp apply_mode=relative')}")
    print(f"  {_green('mlx train minds --all --skip-existing --method gradient_lora --eval-after')}")
    print()
    print(_dim(f"  registry: ~/benchmarks/Work/brilliant_minds/minds/"))
    print(_dim(f"  adapters: {_ADAPTERS_ROOT}"))
    print(_dim(f"  manifest: {_MANIFEST}"))
