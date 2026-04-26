"""mlx train live — entry point.

Loads a model, attaches LoRA, optionally resumes from a prior adapter,
opens the REPL (or runs through a batch prompts file).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)
from mlxs.models_registry import resolve as _resolve_model, by_alias as _by_alias

from .session import TrainSession
from .snapshot import make_run_dir, write_adapter_config
from .methods import list_methods, has_method


def _print_help() -> None:
    print(_bold("mlx train live") + " — interactive per-turn fine-tuning")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train live [--model ALIAS] [--method NAME] [--num-layers N] [--rank N]")
    print("                 [--scale F] [--adapter PATH] [--system TEXT] [--goal TEXT]")
    print("                 [--max-tokens N] [--temp F] [--top-p F] [--no-autosave]")
    print("                 [--prompts FILE] [--auto] [--eval-after]")
    print()
    print(_bold(_yellow("Models")))
    for alias, repo in [
        ("llama-tiny",  "Llama-3.2-1B-Instruct-4bit (16 layers)"),
        ("llama-small", "Llama-3.2-3B-Instruct-4bit (28 layers)"),
        ("llama",       "Llama-3.3-70B-Instruct-4bit (80 layers)"),
    ]:
        print(f"  {_cyan(alias.ljust(11))}  {_dim(repo)}")
    print()
    print(_bold(_yellow("Methods")))
    width = max(len(m.name) for m in list_methods())
    for m in list_methods():
        status = _green(m.status) if m.status == "working" else _yellow(m.status)
        print(f"  {_cyan(m.name.ljust(width))}  [{status}]  {_dim(m.description)}")
    print()
    print(_bold(_yellow("Examples")))
    print(f"  {_green('mlx train live --model llama-tiny --method wave')}")
    print(f"  {_green('mlx train live --model llama-tiny --method noop')}    {_dim('# loop sanity check')}")
    print(f"  {_green('mlx train live --method gradient_lora --eval-after')}    {_dim('# baseline + per-turn capability check')}")
    print(f"  {_green('mlx train live --method wave --hp apply_mode=relative --hp lr=0.001')}    {_dim('# safer apply mode + bigger lr')}")
    print(f"  {_green('mlx train live --prompts session.txt --auto')}    {_dim('# non-interactive batch')}")
    print(f"  {_green('mlx train live --adapter ~/.mlx/train/<run>/adapter.safetensors')}    {_dim('# resume')}")
    print()
    print(_bold(_yellow("REPL commands")) + _dim(" (after starting)"))
    cmds = [
        (":help",                  "list all commands"),
        (":methods",               "list registered methods"),
        (":method <name>",         "switch active method"),
        (":hp",                    "show / set / save / load / list hyperparams"),
        (":hp k=v",                "fast-set"),
        (":bench <hp> v1 v2 ...",   "sweep one hp on the last turn"),
        (":eval [groups]",         "run frozen probes (factual / synthesis / non_knowing)"),
        (":undo",                  "revert LoRA to the previous turn"),
        (":turns",                 "recent history"),
        (":probe <prompt>",        "generate without training"),
        (":goal <text>",           "set ideal response (used by contrast_pair)"),
        (":save / :reset / :exit", ""),
    ]
    cw = max(len(c) for c, _ in cmds)
    for c, d in cmds:
        print(f"  {_cyan(c.ljust(cw))}  {_dim(d)}")


def _resume_adapter(model, path: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    weights = mx.load(str(path))
    nested = tree_unflatten(list(weights.items()))
    model.update(nested)
    mx.eval(model.parameters())


def _cmd_train_live(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(
        prog="mlx train live", description="Interactive per-turn fine-tuning suite",
        add_help=False,
    )
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--model", default="llama-tiny",
                    help="Model alias (llama-tiny|llama-small|llama) or full repo. Default: llama-tiny")
    ap.add_argument("--method", default="noop",
                    help="Initial method (switch with :method in REPL). Default: noop")
    ap.add_argument("--num-layers", type=int, default=16,
                    help="LoRA layer count (default 16)")
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank (default 32)")
    ap.add_argument("--scale", type=float, default=20.0, help="LoRA scale (default 20)")
    ap.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout (default 0)")
    ap.add_argument("--adapter", default=None, help="Resume from this safetensors path")
    ap.add_argument("--system", default=None, help="System prompt")
    ap.add_argument("--goal", default=None, help="Initial :goal text (for contrast_pair / dpo_pair)")
    ap.add_argument("--reject", default=None, help="Initial :reject text (for dpo_pair)")
    ap.add_argument("--cycle", default=None,
                    help="Comma-separated method names to rotate per turn (e.g. wave,gradient_lora)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--no-autosave", action="store_true")
    ap.add_argument("--run-root", default=None,
                    help="Override the parent dir for run snapshots (default ~/.mlx/train)")
    ap.add_argument("--hp", action="append", default=[],
                    help="Set a method hp upfront: --hp k=v (repeatable)")
    ap.add_argument("--prompts", default=None,
                    help="Path to a prompt file (one prompt per line, # for comments)")
    ap.add_argument("--auto", action="store_true",
                    help="With --prompts: run all prompts and exit (no REPL)")
    ap.add_argument("--eval-after", action="store_true",
                    help="Run frozen factual probes after every turn")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    if not has_method(args.method):
        print(_red(f"unknown method: {args.method}"), file=sys.stderr)
        for m in list_methods():
            print(f"  {m.name}", file=sys.stderr)
        return 2

    repo = _resolve_model(args.model)
    print(_bold(_cyan("[train live]")) + _dim(f"  loading model: {repo}"))
    try:
        from mlx_lm import load
    except ImportError:
        print(_red("mlx_lm is required (pip install mlx-lm)"), file=sys.stderr)
        return 1

    model, tokenizer = load(repo)
    n_total = len(model.model.layers)

    print(_dim(f"  attaching LoRA: rank={args.rank} scale={args.scale} "
              f"layers={args.num_layers} of {n_total}"))
    try:
        from mlx_lm.tuner import linear_to_lora_layers
    except ImportError:
        print(_red("mlx_lm.tuner is required for LoRA attach"), file=sys.stderr)
        return 1

    linear_to_lora_layers(model, args.num_layers, {
        "rank": args.rank, "scale": args.scale, "dropout": args.dropout,
    })

    if args.adapter:
        adapter_path = Path(args.adapter).expanduser()
        if not adapter_path.exists():
            print(_red(f"--adapter does not exist: {adapter_path}"), file=sys.stderr)
            return 1
        print(_dim(f"  resuming from {adapter_path}"))
        _resume_adapter(model, adapter_path)

    run_root = Path(args.run_root).expanduser() if args.run_root else None
    run_dir = make_run_dir(run_root)
    print(_dim(f"  run dir: {run_dir}"))

    write_adapter_config(
        run_dir,
        model_repo=repo, num_layers=args.num_layers, rank=args.rank,
        scale=args.scale, dropout=args.dropout,
        extras={
            "model_alias": args.model,
            "n_total_layers": n_total,
            "resumed_from": str(Path(args.adapter).expanduser()) if args.adapter else None,
        },
    )

    session = TrainSession(
        model=model,
        tokenizer=tokenizer,
        model_alias=args.model,
        model_repo=repo,
        n_total_layers=n_total,
        lora_num_layers=args.num_layers,
        lora_rank=args.rank,
        lora_scale=args.scale,
        lora_dropout=args.dropout,
        run_dir=run_dir,
        adapter_path=Path(args.adapter).expanduser() if args.adapter else None,
        system=args.system,
        contrast_goal=args.goal,
        reject_response=args.reject,
    )

    # Method cycle (rotates per-turn)
    if args.cycle:
        cycle = [c.strip() for c in args.cycle.split(",") if c.strip()]
        bad = [c for c in cycle if not has_method(c)]
        if bad:
            print(_red(f"--cycle has unknown methods: {bad}"), file=sys.stderr)
            return 2
        session.method_cycle = cycle
        print(_dim(f"  cycle: {' → '.join(cycle)}"))

    # Apply --hp k=v upfront
    if args.hp:
        from .methods import get_method
        m = get_method(args.method)
        for kv in args.hp:
            if "=" not in kv:
                print(_yellow(f"  ignoring --hp {kv!r}: expected k=v"))
                continue
            k, _, v = kv.partition("=")
            if k not in m.hp:
                print(_yellow(f"  ignoring --hp {kv!r}: {args.method} has no hp {k!r}"))
                continue
            # Cheap cast
            try:
                pv: object = int(v)
            except ValueError:
                try:
                    pv = float(v)
                except ValueError:
                    pv = v if v.lower() not in ("true", "false", "none") else (
                        True if v.lower() == "true" else
                        False if v.lower() == "false" else None)
            m.hp[k] = pv
            print(_dim(f"  hp: {args.method}.{k} = {m.hp[k]}"))

    # Optional batch prompts
    prompts: list[str] | None = None
    if args.prompts:
        from .batch import load_prompts
        path = Path(args.prompts).expanduser()
        if not path.exists():
            print(_red(f"--prompts file not found: {path}"), file=sys.stderr)
            return 1
        prompts = load_prompts(path)
        print(_dim(f"  loaded {len(prompts)} prompts from {path}"))

    from .repl import repl as run_repl
    return run_repl(
        session,
        default_method=args.method,
        max_tokens=args.max_tokens,
        temperature=args.temp,
        top_p=args.top_p,
        autosave=not args.no_autosave,
        prompts=prompts if (prompts and args.auto) else None,
        auto=args.auto,
        eval_after=args.eval_after,
    )


# ─────────────────────────────────────────────────────────────────────────
#  mlx train report
# ─────────────────────────────────────────────────────────────────────────

def _cmd_train_report(argv: list[str]) -> int:
    """Lab-notebook report from one (or two) run dirs."""
    if argv and argv[0] in ("-h", "--help"):
        _print_report_help()
        return 0

    ap = argparse.ArgumentParser(
        prog="mlx train report",
        description="Lab-notebook report from a `mlx train live` run dir",
        add_help=False,
    )
    ap.add_argument("run_dir", nargs="?", default=None,
                    help="Path to a run dir (defaults to --latest if omitted)")
    ap.add_argument("--latest", action="store_true",
                    help="Use the most recent run under ~/.mlx/train/")
    ap.add_argument("--diff", nargs=2, metavar=("RUN_A", "RUN_B"),
                    help="Compare two runs side-by-side instead of single-run report")
    ap.add_argument("--output", default=None,
                    help="Write report to PATH (default: stdout)")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args(argv)

    if args.help:
        _print_report_help()
        return 0

    from .report import render_run_report, render_diff_report, find_latest_run

    if args.diff:
        a, b = Path(args.diff[0]).expanduser(), Path(args.diff[1]).expanduser()
        for p in (a, b):
            if not p.exists():
                print(_red(f"missing run dir: {p}"), file=sys.stderr)
                return 1
        out = render_diff_report(a, b)
    else:
        if args.latest or not args.run_dir:
            target = find_latest_run()
            if target is None:
                print(_red("no runs found under ~/.mlx/train/"), file=sys.stderr)
                return 1
        else:
            target = Path(args.run_dir).expanduser()
        if not target.exists():
            print(_red(f"run dir not found: {target}"), file=sys.stderr)
            return 1
        out = render_run_report(target)

    if args.output:
        path = Path(args.output).expanduser()
        path.write_text(out + "\n")
        print(_green(f"report → {path}"), file=sys.stderr)
    else:
        print(out)
    return 0


def _print_report_help() -> None:
    print(_bold("mlx train report") + " — lab-notebook report from a training run")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train report [RUN_DIR]            single-run report")
    print("  mlx train report --latest             use the most recent run")
    print("  mlx train report --diff A B           compare two runs")
    print("  mlx train report --output FILE        write to file")
    print()
    print(_bold(_yellow("Examples")))
    print(f"  {_green('mlx train report --latest')}")
    print(f"  {_green('mlx train report ~/.mlx/train/2026-04-25_18-42-13')}")
    print(f"  {_green('mlx train report --latest --output ~/lab-notebook.md')}")
    print(f"  {_green('mlx train report --diff ~/.mlx/train/run-A ~/.mlx/train/run-B')}")
