"""mlx train docs — readable, structured docs for humans.

Different from `mlx train corpus` (which dumps EVERYTHING for an
operator-LoRA's training input). `docs` is the human read-me: an
overview, the architecture, the typical workflows, the schema, and a
quickstart. Markdown to stdout (or `--output PATH`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green, yellow as _yellow,
)
from ._banner import GROUPS, BANNER, SCHEMA_VERSION


_QUICKSTART = """\
## Quickstart

```bash
# 1. Look around — what's on this machine?
mlx train scan                        # alias: mlx train s

# 2. What does the system know about itself?
mlx train mind                        # alias: mlx train m
mlx train tree --all                  # alias: mlx train ts --all

# 3. Train a single mind, smallest substrate
mlx train auto --mind douglas_hofstadter --turns 10 --model llama-tiny
                                      # alias: mlx train au …

# 4. After running: what worked?
mlx train mind --best douglas_hofstadter
mlx train teach-me --target douglas_hofstadter --rounds 5

# 5. Let Llama drive (needs a running mlx serve)
mlx serve llama-tiny &
mlx train drive --max-steps 6         # alias: mlx train d
```
"""


_ARCHITECTURE = """\
## Architecture

The CLI is a layered system. Bottom layers do the work; upper layers
orchestrate, observe, and teach.

  ┌─ surface          ───── help screens · banner · color groups ─────┐
  │                                                                    │
  │  ┌─ observation     scan · graph · observatory · diff · tree ───┐  │
  │  │                                                              │  │
  │  │  ┌─ orchestration  auto · minds · operator · cycle · pipeline │ │
  │  │  │                                                            │ │
  │  │  │  ┌─ training       live · 18 methods · synthetic 161,280pt │ │
  │  │  │  │                                                          │ │
  │  │  │  │  ┌─ persistence  mind (SQLite) · learnings.md · safetensors
  │  │  │  │  │                                                       │
  │  │  │  │  └─ adapters & datasets in ~/.mlx/                       │
  │  │  │  └─ awareness     hardware · memory · ports · processes     │
  │  │  └─ models           catalog · signatures · embedded seed      │
  │  └─ corpus              dump the whole surface for the operator-LoRA
  └─ drive (Llama)          a model operates the CLI through this surface
"""


_PLAYBOOK = """\
## Playbook — concrete sequences

### "I'm new. What do I do?"

```bash
mlx train s              # see the machine, the registry, the existing state
mlx train m              # see what the system has already learned
mlx train ts             # commands tree
mlx train dx             # this manual
```

### "I want to train one mind on the smallest model"

```bash
mlx train aware --can-load llama-tiny             # pre-flight memory
mlx train au --mind douglas_hofstadter --turns 10 --model llama-tiny
mlx train m --best douglas_hofstadter             # what worked
mlx train tm --target douglas_hofstadter          # let the system tutor you
```

### "The methods are unstable — find a working point"

```bash
mlx train pg --lr 1e-5 --top 12                   # propagate-grid finds the stable subspace
mlx train m --search propagate                    # confirm the system recorded it
mlx train au --methods propagate --hp granularity=connectivity --hp source=v --hp apply_mode=weight_aligned
```

### "I want Llama to drive"

```bash
mlx serve llama-tiny &                             # start a server
mlx train d --can-reach                            # confirm reachable
mlx train d --max-steps 6                          # hand Llama the keys (read-only)
mlx train d --allow-mutate --max-steps 12          # let Llama train too
```

### "I want to ship the system pre-loaded with what it learned"

```bash
mlx train au --mind douglas_hofstadter --turns 50  # accumulate experience
mlx train m --bundle                               # snapshot the mind into a seed
                                                   # (lands at <package>/mind.seed.db)
# next compile/build picks it up; first launch in the binary copies it to
# ~/.mlx/train/mind.db
```

### "Things broke. What's running, what's stale?"

```bash
mlx train aware                                    # active sessions, memory, hardware
mlx train aware --processes                        # mlx-related procs
mlx train aware --ports                             # who's listening (◉ managed / ○ unknown)
mlx train aware --cleanup                           # remove stale heartbeats
```

### "I want to know what was tried, what worked, what regressed"

```bash
mlx train m --history                               # every session
mlx train m --best <target>                         # ranked by mean reward
mlx train m --patterns                              # discovered patterns
mlx train m --search <substring>                    # full-text in patterns + reflections
```
"""


_DATA_FLOW = """\
## Data flow — where everything lands

  ~/.mlx/train/auto/history.jsonl     append-only turn-trail (every auto turn)
  ~/.mlx/train/auto/learnings.md      pattern report; rewritten per session
  ~/.mlx/train/auto/runs/<ts>/         per-session adapter + sidecars
  ~/.mlx/train/mind.db                 SQLite mind — structured rows
  ~/.mlx/train/awareness/<sid>.json    heartbeats from running sessions
  ~/.mlx/adapters/minds/<n>/           canonical mind adapter slots
  ~/.mlx/adapters/operators/<n>/        canonical operator slots
  ~/.mlx/adapters/heads/<model>/       MTP head slots
  ~/.mlx/adapters/cycles/<n>/           multi-mind cycle adapters
  ~/.mlx/adapters/merged/<n>/           adapter-arithmetic outputs
  ~/.mlx/datasets/                      every training data prep
  ~/.mlx/models/                        fused-model deployable artifacts
  <package>/mind.seed.db                bundled-when-compiled mind seed
"""


def _command_reference() -> str:
    lines = ["## Command reference", ""]
    for gname, color_fn, cmds in GROUPS:
        lines.append(f"### {gname}")
        lines.append("")
        width = max(len(c) for c, _ in cmds)
        for cmd, desc in cmds:
            lines.append(f"- `mlx train {cmd.ljust(width)}`  {desc}")
        lines.append("")
    return "\n".join(lines)


def _aliases_table() -> str:
    from mlxs.cli import _TRAIN_SUB_ALIASES
    lines = ["## Short aliases", ""]
    lines.append("Don't get stuck in parameter chaos. Use the short forms:")
    lines.append("")
    lines.append("| short | full |")
    lines.append("| --- | --- |")
    inv: dict[str, list[str]] = {}
    for short, full in _TRAIN_SUB_ALIASES.items():
        inv.setdefault(full, []).append(short)
    for full in sorted(inv.keys()):
        shorts = sorted(inv[full], key=len)
        lines.append(f"| `{', '.join(shorts)}` | `{full}` |")
    lines.append("")
    return "\n".join(lines)


def _schema_section() -> str:
    from . import db
    lines = ["## Mind schema", "", f"`{SCHEMA_VERSION}`", ""]
    try:
        with db.connect() as c:
            tables = c.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            for r in tables:
                t = r["name"]
                lines.append(f"### `{t}`")
                lines.append("")
                lines.append("| column | type | notes |")
                lines.append("| --- | --- | --- |")
                cols = c.execute(f"PRAGMA table_info({t})").fetchall()
                for col in cols:
                    notes = []
                    if col["pk"]: notes.append("pk")
                    if col["notnull"]: notes.append("not null")
                    if col["dflt_value"]:
                        notes.append(f"default {col['dflt_value']}")
                    lines.append(f"| `{col['name']}` | `{col['type']}` | "
                                 f"{', '.join(notes) or '–'} |")
                lines.append("")
    except Exception as e:
        lines.append(f"_(db unavailable: {e})_")
    return "\n".join(lines)


def render_docs() -> str:
    parts: list[str] = []
    parts.append("# mlxs.train — operator's manual")
    parts.append("")
    parts.append(f"_Schema: `{SCHEMA_VERSION}`_  ·  "
                 "_a fine-tuning suite that knows it is one_")
    parts.append("")
    parts.append("```")
    parts.append(BANNER.strip("\n"))
    parts.append("```")
    parts.append("")
    parts.append("## What this is")
    parts.append("")
    parts.append("`mlxs.train` is a per-turn fine-tuning system for Apple-Silicon "
                 "MLX models. The suite has 35+ subcommands grouped into Training, "
                 "Observation, Synthesis, Awareness, Meta, and Self.")
    parts.append("")
    parts.append("Three properties: it is **self-tuning** (a bandit picks methods "
                 "and hyperparameters), **self-aware** (heartbeats / hardware "
                 "introspection / surgical port + process knowledge), and "
                 "**self-describing** (the CLI's surface is the corpus an operator-LoRA "
                 "trains on to BE this CLI).")
    parts.append("")
    parts.append(_QUICKSTART)
    parts.append(_PLAYBOOK)
    parts.append(_ARCHITECTURE)
    parts.append(_DATA_FLOW)
    parts.append(_command_reference())
    parts.append(_aliases_table())
    parts.append(_schema_section())
    parts.append("## See also")
    parts.append("")
    parts.append("- `mlx train corpus`  → operator-LoRA training input "
                 "(every help screen, every example, every section header)")
    parts.append("- `mlx train tree --all`  → ASCII tree of commands + files + schema")
    parts.append("- `mlx train scan`  → laser scan of the running machine")
    parts.append("- `mlx train mind`  → the system's persistent memory")
    parts.append("")
    return "\n".join(parts)


def _cmd_train_docs(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train docs", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--output", default=None,
                    help="Write to file instead of stdout")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0
    out = render_docs()
    if args.output:
        path = Path(args.output).expanduser()
        path.write_text(out + "\n")
        print(f"docs → {path}", file=sys.stderr)
    else:
        print(out)
    return 0


def _print_help() -> None:
    print(_bold("mlx train docs") + " — readable manual (markdown)")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train docs                 markdown to stdout")
    print("  mlx train docs --output FILE   write to a file")
    print()
    print(_dim("  alias: `mlx train dx`"))
    print(_dim("  for the operator-LoRA training corpus, see `mlx train corpus`"))
