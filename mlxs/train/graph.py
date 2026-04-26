"""mlx train graph — visualize the lineage tree of trained adapters.

Reads:
  ~/.mlx/adapters/minds/_manifest.jsonl
  ~/.mlx/adapters/operators/_manifest.jsonl
  ~/.mlx/adapters/heads/_manifest.jsonl

Each line is one training event. Groups by (kind, name) and prints an
ASCII tree showing every trained artifact, with its most recent training
event's method, model, and timestamp. Optional --recent only shows entries
trained in the last N days.

Output is plain text by default; --markdown emits a markdown table for
pasting into a notebook or report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


_KINDS: list[tuple[str, Path]] = [
    ("minds",     Path.home() / ".mlx" / "adapters" / "minds" / "_manifest.jsonl"),
    ("operators", Path.home() / ".mlx" / "adapters" / "operators" / "_manifest.jsonl"),
    ("heads",     Path.home() / ".mlx" / "adapters" / "heads" / "_manifest.jsonl"),
]


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _group_events(events: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        name = e.get("name") or e.get("model_alias") or "<unknown>"
        out[name].append(e)
    for name in out:
        out[name].sort(key=lambda e: e.get("ts") or 0.0)
    return out


def _ts_to_iso(ts: float | None) -> str:
    if not ts:
        return "?"
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except Exception:
        return "?"


def _filter_recent(events: list[dict], days: float) -> list[dict]:
    if days <= 0:
        return events
    cutoff = time.time() - days * 86400
    return [e for e in events if (e.get("ts") or 0.0) >= cutoff]


def render_tree(*, recent_days: float = 0.0) -> str:
    lines: list[str] = []
    for kind, manifest_path in _KINDS:
        events = _read_manifest(manifest_path)
        if recent_days > 0:
            events = _filter_recent(events, recent_days)
        groups = _group_events(events)
        header = _bold(_yellow(f"{kind}/")) + _dim(f"  ({len(groups)} entities, {len(events)} events)")
        lines.append(header)
        if not groups:
            lines.append(_dim(f"  └── (no manifest at {manifest_path})") if not manifest_path.exists()
                          else _dim("  └── (empty)"))
            lines.append("")
            continue
        names = sorted(groups.keys())
        for i, name in enumerate(names):
            evs = groups[name]
            last = evs[-1]
            connector = "└──" if i == len(names) - 1 else "├──"
            method = last.get("method", "?")
            model = last.get("model_alias") or last.get("model") or "?"
            method_color = _green if method != "?" else _dim
            head = (
                f"  {connector} {_cyan(name)}  "
                f"{method_color(method)}  on {_dim(model)}  "
                f"{_dim(_ts_to_iso(last.get('ts')))}"
            )
            lines.append(head)
            if len(evs) > 1:
                pad = "  │   " if i < len(names) - 1 else "      "
                lines.append(_dim(f"{pad}{len(evs)} training events"))
        lines.append("")
    return "\n".join(lines)


def render_markdown(*, recent_days: float = 0.0) -> str:
    rows: list[str] = ["| kind | name | model | method | last trained | events |",
                       "| --- | --- | --- | --- | --- | --- |"]
    for kind, manifest_path in _KINDS:
        events = _read_manifest(manifest_path)
        if recent_days > 0:
            events = _filter_recent(events, recent_days)
        groups = _group_events(events)
        for name in sorted(groups.keys()):
            evs = groups[name]
            last = evs[-1]
            rows.append(
                f"| {kind} | {name} | "
                f"{last.get('model_alias') or last.get('model') or '?'} | "
                f"{last.get('method', '?')} | "
                f"{_ts_to_iso(last.get('ts'))} | "
                f"{len(evs)} |"
            )
    return "\n".join(rows)


def _cmd_train_graph(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train graph", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--markdown", action="store_true",
                    help="Emit a markdown table instead of an ASCII tree")
    ap.add_argument("--recent", type=float, default=0.0,
                    help="Only include events from the last N days (0 = all)")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    out = render_markdown(recent_days=args.recent) if args.markdown \
          else render_tree(recent_days=args.recent)
    print(out)
    return 0


def _print_help() -> None:
    print(_bold("mlx train graph") + " — show the trained-adapter lineage")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train graph                           ASCII tree of all trained adapters")
    print("  mlx train graph --recent 7                only events from last 7 days")
    print("  mlx train graph --markdown                paste-ready markdown table")
    print()
    print(_dim("  reads ~/.mlx/adapters/{minds,operators,heads}/_manifest.jsonl"))
