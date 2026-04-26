"""mlx train corpus — dump the suite as model-training corpus.

Walks every train subcommand, captures its --help screen + structured
metadata, and emits ONE corpus document. This is the file an
operator-LoRA trains on to BE this CLI: every command's purpose, every
flag's meaning, every output's shape.

Two output formats:

  --format md        markdown (default; readable, glow-friendly)
  --format jsonl     one JSON record per command (training-pipeline-friendly)

Either way the surface is the same: command name, group, description,
help-screen text, examples (extracted from help), schema markers.
"""
from __future__ import annotations

import argparse
import io
import contextlib
import json
import re
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow,
)
from ._banner import GROUPS, SCHEMA_VERSION, BANNER


def _capture_help(fn) -> str:
    """Run a `_cmd_train_*` function with --help, capture stdout, return text."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            fn(["--help"])
        except SystemExit:
            pass
    return _strip_ansi(buf.getvalue())


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(s: str) -> str:
    return _ANSI.sub("", s)


def _example_lines(help_text: str) -> list[str]:
    """Heuristic: lines that start with '  mlx ' under an Examples header."""
    out: list[str] = []
    in_examples = False
    for line in help_text.splitlines():
        low = line.strip().lower()
        if low.startswith("examples"):
            in_examples = True
            continue
        if in_examples:
            stripped = line.strip()
            if not stripped:
                if out:
                    break  # blank after some collected examples = end of section
                continue
            if stripped.startswith("mlx "):
                out.append(stripped)
            elif line.startswith("  mlx "):
                out.append(stripped)
    return out


# ─── Subcommand fn registry ──────────────────────────────────────────────

def _all_subcommands() -> list[tuple[str, str, callable]]:
    """Return [(group_name, command_name, _cmd_fn), …] for every train subcommand."""
    from .cli import _cmd_train_live, _cmd_train_report
    from .minds import _cmd_train_minds
    from .operator import _cmd_train_operator
    from .inhabit import _cmd_train_inhabit, _cmd_train_compare, _cmd_train_choir
    from .heads import _cmd_train_heads
    from .converse import _cmd_train_converse
    from .graph import _cmd_train_graph
    from .shuffle import _cmd_train_shuffle
    from .evaluate import _cmd_train_evaluate
    from .merge import _cmd_train_merge
    from .cycle import _cmd_train_cycle
    from .serve import _cmd_train_serve
    from .watch import _cmd_train_watch
    from .spec import _cmd_train_spec
    from .diff import _cmd_train_diff
    from .observatory import _cmd_train_observatory
    from .status import _cmd_train_status
    from .auto import _cmd_train_auto
    from .teach import _cmd_train_teach
    from .propagate_grid import _cmd_train_propagate_grid
    from .pipeline import _cmd_train_pipeline
    from .aware import _cmd_train_aware
    from .scan import _cmd_train_scan
    return [
        ("Training",     "live",            _cmd_train_live),
        ("Training",     "auto",            _cmd_train_auto),
        ("Training",     "cycle",           _cmd_train_cycle),
        ("Training",     "minds",           _cmd_train_minds),
        ("Training",     "operator",        _cmd_train_operator),
        ("Training",     "heads",           _cmd_train_heads),
        ("Observation",  "inhabit",         _cmd_train_inhabit),
        ("Observation",  "compare",         _cmd_train_compare),
        ("Observation",  "choir",           _cmd_train_choir),
        ("Observation",  "converse",        _cmd_train_converse),
        ("Observation",  "shuffle",         _cmd_train_shuffle),
        ("Observation",  "evaluate-mind",   _cmd_train_evaluate),
        ("Observation",  "diff",            _cmd_train_diff),
        ("Synthesis",    "merge",           _cmd_train_merge),
        ("Synthesis",    "spec",            _cmd_train_spec),
        ("Synthesis",    "propagate-grid",  _cmd_train_propagate_grid),
        ("Awareness",    "aware",           _cmd_train_aware),
        ("Awareness",    "status",          _cmd_train_status),
        ("Awareness",    "graph",           _cmd_train_graph),
        ("Awareness",    "observatory",     _cmd_train_observatory),
        ("Awareness",    "report",          _cmd_train_report),
        ("Awareness",    "scan",            _cmd_train_scan),
        ("Meta",         "teach-me",        _cmd_train_teach),
        ("Meta",         "pipeline",        _cmd_train_pipeline),
        ("Meta",         "watch",           _cmd_train_watch),
        ("Meta",         "serve",           _cmd_train_serve),
    ]


def collect_corpus() -> list[dict]:
    """Capture every subcommand's help text + parsed examples."""
    out: list[dict] = []
    for group, name, fn in _all_subcommands():
        help_text = _capture_help(fn)
        examples = _example_lines(help_text)
        out.append({
            "schema": SCHEMA_VERSION,
            "group": group,
            "command": f"mlx train {name}",
            "help": help_text.strip(),
            "examples": examples,
            "n_lines": len(help_text.splitlines()),
        })
    return out


def render_md(records: list[dict]) -> str:
    lines: list[str] = []
    lines.append(f"# mlxs.train — operator-LoRA training corpus")
    lines.append("")
    lines.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}.  "
                 f"Schema: `{SCHEMA_VERSION}`.  "
                 f"{len(records)} subcommands.")
    lines.append("")
    lines.append("## What this is")
    lines.append("")
    lines.append("Every `mlx train <subcommand>` help screen, captured verbatim and grouped.")
    lines.append("This is the surface a future operator-LoRA trains on to BE this CLI:")
    lines.append("- the command names form its vocabulary")
    lines.append("- the help-screen shape (Usage/Examples/Defaults) is the format it generates")
    lines.append("- the example-line structure (`mlx train X --flag Y`) is its action grammar")
    lines.append("- the section markers (`Patterns I've noticed`, `Per-method aggregate`) are")
    lines.append("  the report formats it'll write back when asked to summarize")
    lines.append("")
    lines.append("```")
    lines.append(BANNER.strip("\n"))
    lines.append("```")
    lines.append("")
    # group by GROUPS order
    groups_order = [g[0] for g in GROUPS]
    for gname in groups_order:
        in_group = [r for r in records if r["group"] == gname]
        if not in_group:
            continue
        lines.append(f"## {gname}")
        lines.append("")
        for r in in_group:
            lines.append(f"### `{r['command']}`")
            lines.append("")
            lines.append("```")
            lines.append(r["help"])
            lines.append("```")
            if r["examples"]:
                lines.append("")
                lines.append("Captured examples:")
                lines.append("")
                for ex in r["examples"]:
                    lines.append(f"- `{ex}`")
            lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Operator-LoRA training notes")
    lines.append("")
    lines.append("- Total help screens: " + str(len(records)))
    lines.append("- Total help lines: " + str(sum(r["n_lines"] for r in records)))
    lines.append("- Total captured examples: " + str(sum(len(r["examples"]) for r in records)))
    lines.append("- Stable color palette: cyan=training, yellow=observation, magenta=synthesis,")
    lines.append("  green=awareness, blue=meta, dim=self.")
    lines.append("- Every dashboard ends with `WORTH NOTICING` / `SUGGESTED NEXT STEPS` —")
    lines.append("  the model should learn to terminate its own outputs the same way.")
    return "\n".join(lines)


def render_jsonl(records: list[dict]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in records)


def _cmd_train_corpus(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train corpus", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--format", choices=("md", "jsonl"), default="md")
    ap.add_argument("--output", default=None,
                    help="Write to file (default: stdout)")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    print(_dim(f"# capturing every train subcommand's --help..."), file=sys.stderr)
    records = collect_corpus()
    out = render_md(records) if args.format == "md" else render_jsonl(records)
    if args.output:
        path = Path(args.output).expanduser()
        path.write_text(out + "\n")
        print(_green(f"corpus → {path}  ({len(records)} subcommands · "
                    f"{len(out)} chars)"), file=sys.stderr)
    else:
        print(out)
    return 0


def _print_help() -> None:
    print(_bold("mlx train corpus") + " — dump the suite as operator-LoRA training corpus")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train corpus                          markdown to stdout")
    print("  mlx train corpus --format jsonl           one JSON record per command")
    print("  mlx train corpus --output corpus.md       write to file")
    print()
    print(_dim("  walks every `mlx train <X>` subcommand, runs `--help`, captures the screen,"))
    print(_dim("  parses examples, groups by purpose. The CLI IS the corpus."))
    print(_dim(f"  Schema: {SCHEMA_VERSION}"))
