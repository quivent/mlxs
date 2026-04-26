"""mlx train tree — visualize the suite as an ASCII tree.

Three views, all colored:

  --commands   (default)  command tree by group
  --files                 file tree under mlxs/train/
  --schema                mind schema as a table tree
  --all                   commands + files + schema
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta, blue as _blue,
)
from ._banner import GROUPS, BANNER, SCHEMA_VERSION


def _commands_tree() -> str:
    lines: list[str] = []
    add = lines.append
    add(_bold(_yellow("commands")))
    for i, (gname, color, cmds) in enumerate(GROUPS):
        is_last_group = (i == len(GROUPS) - 1)
        head = "└──" if is_last_group else "├──"
        add(f"{head} " + _bold(color(gname)))
        for j, (cmd, desc) in enumerate(cmds):
            is_last_cmd = (j == len(cmds) - 1)
            stub = "    " if is_last_group else "│   "
            leaf = "└──" if is_last_cmd else "├──"
            add(f"{stub}{leaf} {color(cmd)}  {_dim(desc)}")
    return "\n".join(lines)


def _files_tree(root: Path | None = None) -> str:
    if root is None:
        root = Path(__file__).parent
    lines: list[str] = [_bold(_yellow(f"files  ·  {root.name}/"))]
    _walk_files(root, "", lines)
    return "\n".join(lines)


def _walk_files(d: Path, prefix: str, lines: list[str]) -> None:
    if not d.exists():
        return
    items = sorted(
        [p for p in d.iterdir() if not p.name.startswith("__pycache__")
         and not p.name.startswith(".") and p.suffix in ("", ".py", ".db", ".md")],
        key=lambda p: (p.is_file(), p.name),
    )
    for i, p in enumerate(items):
        is_last = (i == len(items) - 1)
        leaf = "└──" if is_last else "├──"
        next_prefix = prefix + ("    " if is_last else "│   ")
        if p.is_dir():
            lines.append(f"{prefix}{leaf} {_cyan(p.name)}/")
            _walk_files(p, next_prefix, lines)
        else:
            color = _green if p.suffix == ".py" else _dim
            lines.append(f"{prefix}{leaf} {color(p.name)}")


def _schema_tree() -> str:
    from . import db
    lines: list[str] = []
    lines.append(_bold(_yellow(f"mind schema  ·  {SCHEMA_VERSION}")))
    try:
        with db.connect() as c:
            tables = c.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "ORDER BY name"
            ).fetchall()
            table_names = [r["name"] for r in tables
                           if not r["name"].startswith("sqlite_")]
            for i, tname in enumerate(table_names):
                is_last = (i == len(table_names) - 1)
                leaf = "└──" if is_last else "├──"
                next_prefix = "    " if is_last else "│   "
                cols = c.execute(f"PRAGMA table_info({tname})").fetchall()
                count = c.execute(f"SELECT COUNT(*) AS n FROM {tname}").fetchone()["n"]
                marker = _green("●") if count > 0 else _dim("○")
                lines.append(f"{leaf} {marker} {_cyan(tname)}  "
                            f"{_dim(f'({count} rows)')}")
                for j, col in enumerate(cols):
                    is_last_col = (j == len(cols) - 1)
                    cleaf = "└──" if is_last_col else "├──"
                    nullable = "" if col["notnull"] else _dim(" null")
                    pk = _yellow(" pk") if col["pk"] else ""
                    lines.append(
                        f"{next_prefix}{cleaf} {col['name']}  "
                        f"{_dim(col['type'])}{nullable}{pk}"
                    )
    except Exception as e:
        lines.append(_dim(f"  (db unavailable: {e})"))
    return "\n".join(lines)


def _cmd_train_tree(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train tree", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--commands", action="store_true")
    ap.add_argument("--files", action="store_true")
    ap.add_argument("--schema", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    show = []
    if args.all or (not args.commands and not args.files and not args.schema):
        show = ["commands", "files", "schema"] if args.all else ["commands"]
    if args.commands and "commands" not in show: show.append("commands")
    if args.files and "files" not in show: show.append("files")
    if args.schema and "schema" not in show: show.append("schema")

    pieces: list[str] = []
    if "commands" in show:
        pieces.append(_commands_tree())
    if "files" in show:
        pieces.append(_files_tree())
    if "schema" in show:
        pieces.append(_schema_tree())
    print("\n\n".join(pieces))
    return 0


def _print_help() -> None:
    print(_bold("mlx train tree") + " — the suite as ASCII tree")
    print()
    print(_bold(_yellow("Views")))
    print("  mlx train tree                 commands tree (default)")
    print("  mlx train tree --files         file tree under mlxs/train/")
    print("  mlx train tree --schema        mind DB schema as a tree")
    print("  mlx train tree --all           all three")
    print()
    print(_dim("  alias: `mlx train ts`"))
