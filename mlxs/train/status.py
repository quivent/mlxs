"""mlx train status — what's been trained, what's pending, how to resume.

A read-only snapshot. Walks the registry and the trained-adapter slots,
prints a clean status table, and emits the exact command(s) to resume
any partial state. Pair with `mlx train graph` (the lineage tree) and
`mlx train observatory` (the full dashboard).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


def _cmd_train_status(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train status", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    from .minds import discover_minds, has_adapter as has_mind_adapter
    from .operator import discover_projects, has_adapter as has_op_adapter

    minds = discover_minds()
    projects = discover_projects()

    minds_done = sum(1 for m in minds if has_mind_adapter(m["name"]))
    minds_pending = len(minds) - minds_done
    ops_done = sum(1 for p in projects if has_op_adapter(p["name"]))
    ops_pending = len(projects) - ops_done

    print(_bold(_yellow("[train status]")))
    print()
    print(f"  minds        {_green(str(minds_done))} trained  /  "
          f"{_yellow(str(minds_pending))} pending  "
          f"(total {len(minds)})")
    print(f"  operators    {_green(str(ops_done))} trained  /  "
          f"{_yellow(str(ops_pending))} pending  "
          f"(total {len(projects)})")
    print()

    if minds_pending:
        first_pending = next(m["name"] for m in minds if not has_mind_adapter(m["name"]))
        print(_bold(_cyan("Resume minds")))
        print(_dim(f"  next pending: {first_pending}"))
        print(_green(f"    mlx train minds --all --skip-existing"))
        print()
    if ops_pending:
        first_pending = next(p["name"] for p in projects if not has_op_adapter(p["name"]))
        print(_bold(_cyan("Resume operators")))
        print(_dim(f"  next pending: {first_pending}"))
        print(_green(f"    mlx train operator --all --skip-existing"))
        print()
    if minds_done == 0 and ops_done == 0:
        print(_dim("  Nothing trained yet. Try:"))
        print(_green("    mlx train minds --all --limit 5 --method gradient_lora"))
        print(_dim("  or aim a single mind:"))
        print(_green("    mlx train minds --mind douglas_hofstadter --method gradient_lora"))
    elif not minds_pending and not ops_pending:
        print(_green("  All registry items have adapters. Time to observe:"))
        print(_dim("    mlx train observatory"))
        print(_dim("    mlx train choir 'What is consciousness?'"))
        print(_dim("    mlx train shuffle --n 10"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train status") + " — what's trained, what's pending, how to resume")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train status")
    print()
    print(_dim("  read-only. Suggests resume commands; doesn't run them."))
