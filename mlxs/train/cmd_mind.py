"""mlx train mind — interrogate / manage the system's persistent mind.

  mlx train mind                       summary dashboard (default)
  mlx train mind --schema              show the DDL
  mlx train mind --query "SQL ..."     raw SQL
  mlx train mind --best <target>       best method for a target
  mlx train mind --history [target]    recent sessions
  mlx train mind --patterns            discovered patterns
  mlx train mind --reflect             scan turns; insert any new winner-patterns
  mlx train mind --import [path]       backfill from history.jsonl
  mlx train mind --bundle [out_path]   export the live DB as a seed for compile-time embedding
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)
from . import db, mind as M


def _human_age(ts: float | None) -> str:
    if not ts:
        return "?"
    age = time.time() - float(ts)
    if age < 60:
        return f"{int(age)}s"
    if age < 3600:
        return f"{int(age/60)}m"
    if age < 86400:
        return f"{age/3600:.1f}h"
    return f"{age/86400:.1f}d"


def _human_bytes(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _render_summary(s: dict) -> str:
    lines: list[str] = []
    add = lines.append
    rule = "═" * 72
    add(rule)
    add(f"  [mind]  the system's persistent memory  ·  schema: {s.get('schema_version', '?')}")
    add(rule)
    add("")
    add(_bold("  Substrate"))
    add(f"    path     {s.get('path')}")
    add(f"    bytes    {_human_bytes(s.get('bytes'))}")
    add(f"    born     {_human_age(s.get('db_birth'))} ago")
    mem = s.get("memory") or {}
    if mem:
        mmap_on = int(mem.get("mmap_size", 0)) > 0
        wal_on = str(mem.get("journal_mode", "")).lower() == "wal"
        marker = _green("✓") if (mmap_on and wal_on) else _yellow("·")
        residency = "resident" if (mmap_on and wal_on) else "partial-residency"
        add(f"    memory   {marker} {residency}  "
            + _dim(f"(mmap≤{mem.get('mmap_size_human', '?')}, journal={mem.get('journal_mode', '?')})"))
    add("")
    add(_bold("  Tables"))
    for t in ("sessions", "turns", "adapters", "patterns",
              "hardware_snapshots", "reports", "reflections"):
        n = s.get(t, 0)
        marker = _green("●") if n > 0 else _dim("○")
        add(f"    {marker} {t.ljust(22)}  {n:>8}")
    add("")
    if s.get("top_methods"):
        add(_bold("  Top methods (by mean reward)"))
        width = max((len(r["method"]) for r in s["top_methods"]), default=0)
        for r in s["top_methods"]:
            mu = r.get("mu") or 0
            arrow = _green("▲") if mu > 0.05 else (_red("▼") if mu < -0.05 else _dim("·"))
            add(f"    {arrow} {r['method'].ljust(width)}  μ={mu:+.4f}  n={r['n']}")
        add("")
    if s.get("top_targets"):
        add(_bold("  Top targets (by turns)"))
        for r in s["top_targets"]:
            add(f"    {_cyan(r['target'])}  ({r['n']} turns)")
        add("")
    if s.get("pattern_counts"):
        add(_bold("  Patterns discovered"))
        for r in s["pattern_counts"]:
            add(f"    {_magenta(r['kind']).ljust(30)}  {r['n']}")
        add("")
    if s.get("unfinished_sessions"):
        add(_bold(_yellow("  Heads-up")))
        add(f"    {s['unfinished_sessions']} session(s) with no ended_at — likely interrupted runs.")
        add("")
    add(rule)
    return "\n".join(lines)


def _cmd_train_mind(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train mind", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--schema", action="store_true",
                    help="Print the DDL and exit")
    ap.add_argument("--query", default=None,
                    help="Run a raw SQL query against the DB (READ-ONLY by default)")
    ap.add_argument("--unsafe", action="store_true",
                    help="Allow DROP/DELETE/UPDATE/INSERT/ALTER in --query")
    ap.add_argument("--search", default=None,
                    help="Substring search across patterns + reflections")
    ap.add_argument("--backup", action="store_true",
                    help="Force-create a backup snapshot of the mind DB")
    ap.add_argument("--best", default=None,
                    help="Show best method for the given target")
    ap.add_argument("--history", nargs="?", const="*",
                    help="Recent sessions (optionally filtered by target)")
    ap.add_argument("--patterns", action="store_true",
                    help="List discovered patterns")
    ap.add_argument("--reflect", action="store_true",
                    help="Scan turns; insert any newly-detectable patterns")
    ap.add_argument("--import-history", default=None, nargs="?", const="default",
                    help="Backfill from a history.jsonl (default: ~/.mlx/train/auto/history.jsonl)")
    ap.add_argument("--bundle", default=None, nargs="?", const="default",
                    help="Export the live DB as a seed (default: <package>/mind.seed.db)")
    ap.add_argument("--catalog", action="store_true",
                    help="Show the model catalog (auto-seeds from registry on first call)")
    ap.add_argument("--catalog-family", default=None,
                    help="With --catalog: filter by family (llama, qwen, ...)")
    ap.add_argument("--lookup", default=None,
                    help="Look up one model by alias")
    ap.add_argument("--json", action="store_true",
                    help="Emit summary as JSON")
    ap.add_argument("--memory", action="store_true",
                    help="Show the mind's memory layout (mmap, WAL, page cache)")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    if args.schema:
        print(db.schema_text())
        return 0

    if args.backup:
        path = db.maybe_backup(force=True)
        if path:
            print(_green(f"  backup → {path}"))
        else:
            print(_yellow("  no backup written (no DB yet?)"))
        return 0

    if args.memory:
        layout = db.memory_layout()
        print(_bold(_yellow("[mind memory layout]")))
        print()
        if not layout:
            print(_dim("  (db not initialized yet)"))
            return 0
        labels = {
            "mmap_size":         "mmap size (configured upper bound)",
            "mmap_size_human":   "mmap size (human)",
            "page_size":         "page size",
            "page_count":        "pages on disk",
            "cache_size":        "page cache (negative = KiB)",
            "journal_mode":      "journal mode",
            "synchronous":       "synchronous mode",
            "temp_store":        "temp store",
            "foreign_keys":      "FK enforcement",
            "bytes_in_db":       "bytes in db (page_size × page_count)",
            "disk_bytes":        "bytes on disk",
        }
        width = max(len(v) for v in labels.values())
        for k, lbl in labels.items():
            v = layout.get(k)
            if v is None:
                continue
            print(f"  {_cyan(lbl.ljust(width))}  {v}")
        print()
        wal = str(layout.get("journal_mode", "")).lower() == "wal"
        mmap_on = int(layout.get("mmap_size", 0)) > 0
        if mmap_on and wal:
            print(_green("  ✓ mind is RESIDENT — mmap'd into address space, WAL on, "
                         "concurrent readers safe"))
        else:
            print(_yellow("  ⚠ partial residency — pragmas may not have applied"))
        return 0

    if args.search is not None:
        like = f"%{args.search}%"
        with db.connect() as c:
            rows_p = c.execute(
                "SELECT 'pattern' AS kind, kind AS sub, target, method, description AS text, "
                "discovered_at AS ts FROM patterns WHERE description LIKE ?",
                (like,),
            ).fetchall()
            rows_r = c.execute(
                "SELECT 'reflection' AS kind, '' AS sub, '' AS target, '' AS method, "
                "text, ts FROM reflections WHERE text LIKE ?",
                (like,),
            ).fetchall()
        all_rows = list(rows_p) + list(rows_r)
        if not all_rows:
            print(_dim(f"  no matches for {args.search!r}"))
            return 0
        for r in sorted(all_rows, key=lambda r: r["ts"], reverse=True):
            head = (_magenta(f"[{r['kind']}/{r['sub']}]") if r['kind'] == 'pattern'
                    else _cyan(f"[{r['kind']}]"))
            text = r["text"]
            if len(text) > 200:
                text = text[:200] + "…"
            print(f"  {head}  {text}")
            if r['kind'] == 'pattern':
                print(_dim(f"    target={r['target']} method={r['method']}"))
        return 0

    if args.query:
        import re as _re
        DANGEROUS = _re.compile(
            r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE)\b",
            _re.IGNORECASE,
        )
        if DANGEROUS.search(args.query) and not args.unsafe:
            print(_red("dangerous SQL detected (DROP/DELETE/UPDATE/INSERT/ALTER/...)"),
                  file=sys.stderr)
            print(_dim("  pass --unsafe to opt in. read-only queries are unaffected."),
                  file=sys.stderr)
            return 1
        try:
            with db.connect() as c:
                rows = c.execute(args.query).fetchall()
            if not rows:
                print(_dim("(no rows)"))
                return 0
            keys = list(rows[0].keys())
            print("\t".join(keys))
            for r in rows:
                print("\t".join(str(r[k]) for k in keys))
            return 0
        except Exception as e:
            print(_red(f"query error: {e}"), file=sys.stderr)
            return 1

    if args.best is not None:
        rows = M.best_method_for(args.best)
        if not rows:
            print(_dim(f"no turns recorded for target='{args.best}'"))
            return 0
        print(_bold(_yellow(f"Best method for '{args.best}'")))
        width = max(len(r["method"]) for r in rows)
        for r in rows:
            mu = r.get("mean_reward") or 0
            arrow = _green("▲") if mu > 0.05 else (_red("▼") if mu < -0.05 else _dim("·"))
            print(f"  {arrow} {r['method'].ljust(width)}  μ={mu:+.4f}  n={r['n']}  "
                  f"last={_human_age(r.get('last_used'))} ago")
        return 0

    if args.history is not None:
        target = None if args.history == "*" else args.history
        rows = M.session_history(target=target, limit=20)
        if not rows:
            print(_dim("no sessions yet"))
            return 0
        for r in rows:
            print(f"  {r.get('id','?'):10s}  {r.get('role','?'):8s}  "
                  f"{(r.get('target') or '-'):24s}  "
                  f"turns={r.get('n_turns'):>3} kept={r.get('n_kept'):>3} "
                  f"undone={r.get('n_undone'):>3}  "
                  f"{_human_age(r.get('started_at'))} ago")
        return 0

    if args.patterns:
        rows = M.all_patterns(limit=30)
        if not rows:
            print(_dim("no patterns discovered yet — try `--reflect` or `mlx train auto …`"))
            return 0
        for r in rows:
            print(f"  [{_magenta(r['kind'])}]  {r['description']}")
            print(_dim(f"    target={r.get('target')} method={r.get('method')} "
                      f"confidence={r.get('confidence')}"))
        return 0

    if args.reflect:
        ids = M.reflect_method_winners()
        print(_green(f"  inserted {len(ids)} new pattern row(s)"))
        return 0

    if args.import_history is not None:
        if args.import_history == "default":
            path = Path.home() / ".mlx" / "train" / "auto" / "history.jsonl"
        else:
            path = Path(args.import_history).expanduser()
        if not path.exists():
            print(_red(f"history file not found: {path}"), file=sys.stderr)
            return 1
        n = db.import_jsonl_history(path)
        print(_green(f"  imported {n} turn(s) from {path}"))
        return 0

    if args.bundle is not None:
        out = None if args.bundle == "default" else Path(args.bundle).expanduser()
        path = db.export_seed(out)
        print(_green(f"  bundled mind → {path}"))
        print(_dim("  this seed will be picked up on first launch in the compiled binary"))
        return 0

    if args.lookup is not None:
        entry = M.catalog_lookup(args.lookup)
        if entry is None:
            print(_red(f"  no catalog entry for alias '{args.lookup}'"), file=sys.stderr)
            return 1
        print(_bold(_yellow(f"[{entry['alias']}]")) + f"  {entry.get('description', '')}")
        for k in ("family", "parameters_label", "n_layers", "hidden_dim",
                  "vocab_size", "default_lora_rank", "default_lora_scale",
                  "default_num_lora", "recommended_max_tokens",
                  "estimated_bytes", "good_as_draft", "backend", "repo"):
            v = entry.get(k)
            if k == "estimated_bytes" and v:
                v = _human_bytes(v)
            print(f"  {_cyan(k.ljust(22))}  {v}")
        return 0

    if args.catalog:
        rows = M.list_catalog(family=args.catalog_family)
        if not rows:
            print(_dim("  no catalog entries (registry empty?)"))
            return 0
        print(_bold(_yellow(f"[mind] model catalog  ({len(rows)} entries)")))
        print()
        width = max(len(r["alias"]) for r in rows)
        for r in rows:
            draft = _green("●draft") if r.get("good_as_draft") else _dim("·")
            print(f"  {_cyan(r['alias'].ljust(width))}  "
                  f"{(r.get('family') or '?'):8s}  "
                  f"{(r.get('parameters_label') or '?'):>5}  "
                  f"layers={(r.get('n_layers') or '?')}  "
                  f"~{_human_bytes(r.get('estimated_bytes')):>9s}  "
                  f"{draft}  "
                  f"{_dim((r.get('description') or '')[:48])}")
        print()
        print(_dim(f"  schema: {db.SCHEMA_VERSION}  ·  use --lookup <alias> for one row in detail"))
        return 0

    summary = M.summarize()
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
        return 0
    print(_render_summary(summary))
    return 0


def _print_help() -> None:
    print(_bold("mlx train mind") + " — the system's persistent memory")
    print()
    print(_bold(_yellow("Inspect")))
    print("  mlx train mind                       summary dashboard")
    print("  mlx train mind --catalog             list known models")
    print("  mlx train mind --lookup <alias>      one model in detail")
    print("  mlx train mind --best <target>       best method for a target")
    print("  mlx train mind --history [target]    recent sessions")
    print("  mlx train mind --patterns            discovered patterns")
    print("  mlx train mind --schema              show the DDL")
    print("  mlx train mind --query 'SQL ...'     raw query")
    print()
    print(_bold(_yellow("Mutate")))
    print("  mlx train mind --reflect             scan & detect new winners")
    print("  mlx train mind --import-history      backfill from history.jsonl")
    print("  mlx train mind --bundle              export seed for compile-time embedding")
    print()
    print(_dim("  database substrate at ~/.mlx/train/mind.db (or compile-time-embedded seed)"))
    print(_dim("  every session, turn, adapter, pattern, reflection lands here as structured rows"))
    print(_dim("  the model catalog auto-seeds from models_registry on first call"))
    print(_dim(f"  schema: {db.SCHEMA_VERSION}"))
