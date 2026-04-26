"""mlx train scan — the laser scanner.

One command, one output, one dashboard: WHAT IS OUT THERE on this
machine, right now? Reads:

  hardware            via awareness.hardware_state
  memory              via awareness.memory_state
  registry minds      ~/benchmarks/Work/brilliant_minds/minds/
  projects            ~/.claude/db/projects.db
  trained adapters    ~/.mlx/adapters/{minds,operators,cycles,merged,heads}/
  datasets            ~/.mlx/datasets/
  fused models        ~/.mlx/models/
  HF cache            ~/.cache/huggingface/hub/
  recent runs         ~/.mlx/train/{auto,minds,operators,cycles,heads}/
  reports             ~/.mlx/train/{evaluate,choir,shuffle,converse,observatory}/
  active sessions     awareness.list_active
  listening ports     awareness.listening_ports (filtered to mlx-related)
  mlx processes       awareness.mlx_processes

Anomalies (low disk, unmanaged listeners, stale heartbeats, etc.) get
called out at the bottom under "WORTH NOTICING".
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta, blue as _blue,
)
from ._banner import SCHEMA_VERSION


_HOME = Path.home()
_REGISTRY_MINDS = _HOME / "benchmarks" / "Work" / "brilliant_minds" / "minds"
_PROJECTS_DB = _HOME / ".claude" / "db" / "projects.db"
_ADAPTERS = _HOME / ".mlx" / "adapters"
_DATASETS = _HOME / ".mlx" / "datasets"
_MODELS = _HOME / ".mlx" / "models"
_TRAIN_ROOT = _HOME / ".mlx" / "train"
_HF_CACHE = _HOME / ".cache" / "huggingface" / "hub"


# ─── Helpers ──────────────────────────────────────────────────────────────

def _human_bytes(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _count_with_files(path: Path, name_filter: str | None = None) -> tuple[int, int]:
    """Return (n_subdirs_with_at_least_one_match, total_bytes)."""
    if not path.exists():
        return 0, 0
    n = 0
    total = 0
    for sub in path.iterdir():
        if not sub.is_dir():
            continue
        if name_filter:
            has = any(p.name == name_filter for p in sub.iterdir())
        else:
            has = any(sub.iterdir())
        if has:
            n += 1
            total += _dir_size(sub)
    return n, total


# ─── Scanners ─────────────────────────────────────────────────────────────

def scan_minds_registry() -> dict:
    if not _REGISTRY_MINDS.exists():
        return {"present": False, "n": 0}
    n = 0
    has_extras = 0
    for d in _REGISTRY_MINDS.iterdir():
        if d.is_dir() and (d / "IDENTITY.md").exists():
            n += 1
            extras = [p for p in d.iterdir()
                      if p.is_file() and p.suffix == ".md" and p.name != "IDENTITY.md"]
            if extras:
                has_extras += 1
    return {"present": True, "n": n, "with_extras": has_extras,
            "path": str(_REGISTRY_MINDS)}


def scan_projects_db() -> dict:
    if not _PROJECTS_DB.exists():
        return {"present": False, "n": 0}
    try:
        con = sqlite3.connect(str(_PROJECTS_DB))
        cur = con.cursor()
        rows = cur.execute(
            "SELECT name, domain, sensitivity FROM projects ORDER BY name"
        ).fetchall()
        sens_counter = Counter(r[2] for r in rows)
        domains = Counter(r[1] for r in rows)
        con.close()
        return {"present": True, "n": len(rows),
                "by_sensitivity": dict(sens_counter),
                "top_domains": dict(domains.most_common(3)),
                "path": str(_PROJECTS_DB)}
    except Exception as e:
        return {"present": True, "n": 0, "error": str(e)}


def scan_adapters() -> dict:
    out: dict = {"path": str(_ADAPTERS), "kinds": {}}
    if not _ADAPTERS.exists():
        return out
    for kind in ("minds", "operators", "cycles", "merged", "heads"):
        d = _ADAPTERS / kind
        if not d.exists():
            out["kinds"][kind] = {"n": 0, "size": 0}
            continue
        sf_name = "heads.safetensors" if kind == "heads" else "adapter.safetensors"
        n = 0
        size = 0
        names: list[str] = []
        for sub in d.iterdir():
            if sub.is_dir() and not sub.name.startswith("_"):
                sf = sub / sf_name
                if sf.exists():
                    n += 1
                    try:
                        size += sf.stat().st_size
                    except OSError:
                        pass
                    names.append(sub.name)
        out["kinds"][kind] = {
            "n": n, "size": size,
            "names": sorted(names)[:10],
        }
    return out


def scan_datasets() -> dict:
    if not _DATASETS.exists():
        return {"present": False, "n": 0, "size": 0}
    n, size = _count_with_files(_DATASETS)
    return {"present": True, "n": n, "size": size, "path": str(_DATASETS)}


def scan_models_local() -> dict:
    if not _MODELS.exists():
        return {"present": False, "n": 0, "size": 0}
    n, size = 0, 0
    for sub in _MODELS.iterdir():
        if sub.is_dir():
            sub_size = _dir_size(sub)
            if sub_size > 0:
                n += 1
                size += sub_size
    return {"present": True, "n": n, "size": size, "path": str(_MODELS)}


def scan_hf_cache() -> dict:
    if not _HF_CACHE.exists():
        return {"present": False, "n": 0, "size": 0}
    n, size = 0, 0
    for sub in _HF_CACHE.iterdir():
        if sub.is_dir() and sub.name.startswith("models--"):
            n += 1
            size += _dir_size(sub)
    return {"present": True, "n": n, "size": size, "path": str(_HF_CACHE)}


def scan_recent_runs() -> dict:
    out: dict = {"by_kind": {}}
    if not _TRAIN_ROOT.exists():
        return out
    for kind in ("auto", "minds", "operators", "cycles", "heads"):
        d = _TRAIN_ROOT / kind
        if not d.exists():
            out["by_kind"][kind] = {"n": 0, "latest": None}
            continue
        runs = []
        for sub in d.rglob("adapter.safetensors"):
            runs.append((sub.parent, sub.parent.stat().st_mtime))
        runs.sort(key=lambda t: -t[1])
        out["by_kind"][kind] = {
            "n": len(runs),
            "latest_path": str(runs[0][0]) if runs else None,
            "latest_ts": runs[0][1] if runs else None,
        }
    return out


def scan_reports() -> dict:
    out: dict = {}
    for label, sub in [
        ("evaluate", "evaluate"),
        ("choir", "choir"),
        ("shuffle", "shuffle"),
        ("converse", "converse"),
    ]:
        d = _TRAIN_ROOT / sub
        if not d.exists():
            out[label] = 0
        else:
            out[label] = sum(1 for p in d.rglob("*") if p.is_file())
    return out


# ─── Render ───────────────────────────────────────────────────────────────

def render_scan(*, brief: bool = False) -> str:
    from . import awareness as A

    hw = A.hardware_state()
    mem = A.memory_state()
    minds = scan_minds_registry()
    projects = scan_projects_db()
    adapters = scan_adapters()
    datasets = scan_datasets()
    local_models = scan_models_local()
    hf = scan_hf_cache()
    runs = scan_recent_runs()
    reports = scan_reports()
    active = A.list_active()
    ports = A.listening_ports()
    procs = A.mlx_processes()
    active_pids = {int(r.get("pid", 0)) for r in active}

    lines: list[str] = []
    add = lines.append
    rule = "═" * 78
    sub = "─" * 78
    add(rule)
    add(f"  [scan]  what's out there  ·  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    add(rule)
    add("")

    # Hardware one-liner
    cpu = hw.get("cpu_brand", "?")
    mem_str = _human_bytes(hw.get("memsize")) if "memsize" in hw else "?"
    gpu = hw.get("gpu_name", "?")
    gpu_cores = hw.get("gpu_cores")
    disk = _human_bytes(hw.get("disk_free")) + " free" if "disk_free" in hw else ""
    add(_bold(_green("  HARDWARE")) + f"     {cpu} · {mem_str} unified"
        + (f" · {gpu_cores} GPU cores" if gpu_cores else "")
        + (f" · {disk}" if disk else ""))
    add("")

    # Registry
    add(_bold(_cyan("  REGISTRY")))
    extras_n = minds.get("with_extras", 0)
    add(f"    minds      {_yellow(str(minds.get('n', 0)))} discoverable  "
        + _dim(f"(with extras: {extras_n})"))
    top_domains = projects.get("top_domains", {})
    add(f"    projects   {_yellow(str(projects.get('n', 0)))} in projects.db  "
        + _dim(f"(top domains: {top_domains})"))
    add("")

    # Trained
    add(_bold(_magenta("  TRAINED")))
    width = max((len(k) for k in adapters.get("kinds", {})), default=0)
    for kind, info in adapters.get("kinds", {}).items():
        n = info["n"]
        size = info["size"]
        names = info.get("names", [])
        marker = _green("●") if n > 0 else _dim("○")
        sample = (", ".join(names[:5]) + ("…" if len(names) > 5 else "")) if names else ""
        add(f"    {marker} {kind.ljust(width)}   {_yellow(str(n).rjust(3))}  "
            f"{_dim(_human_bytes(size).rjust(10))}  {_dim(sample)}")
    add("")

    # Datasets / Models
    add(_bold(_blue("  STORAGE")))
    add(f"    datasets         {datasets.get('n', 0):>3}  "
        f"{_dim(_human_bytes(datasets.get('size', 0)).rjust(10))}  "
        f"{_dim(str(_DATASETS))}")
    add(f"    fused models     {local_models.get('n', 0):>3}  "
        f"{_dim(_human_bytes(local_models.get('size', 0)).rjust(10))}  "
        f"{_dim(str(_MODELS))}")
    add(f"    HF cache repos   {hf.get('n', 0):>3}  "
        f"{_dim(_human_bytes(hf.get('size', 0)).rjust(10))}  "
        f"{_dim(str(_HF_CACHE))}")
    add("")

    # Recent runs
    add(_bold(_yellow("  RECENT RUNS")))
    for kind, info in runs.get("by_kind", {}).items():
        n = info["n"]
        marker = _green("●") if n > 0 else _dim("○")
        latest = info.get("latest_ts")
        latest_s = ""
        if latest:
            age = time.time() - latest
            if age < 3600:
                latest_s = f"latest {int(age/60)}m ago"
            elif age < 86400:
                latest_s = f"latest {age/3600:.1f}h ago"
            else:
                latest_s = f"latest {age/86400:.1f}d ago"
        add(f"    {marker} {kind.ljust(8)}   runs={n:>3}   {_dim(latest_s)}")
    add("")

    # Reports
    rep_total = sum(reports.values())
    add(_bold(_yellow("  REPORTS")) + f"      {rep_total} files  " +
        _dim(" · ".join(f"{k}={v}" for k, v in reports.items() if v)))
    add("")

    # Live ops
    add(_bold(_green("  LIVE")))
    add(f"    sessions         {len(active)} active heartbeat(s)")
    mlx_listeners = [p for p in ports if "Python" in p.get("command", "") or
                     p.get("port", 0) >= 8080]
    add(f"    LISTEN ports     {len(ports)} total  "
        f"{_dim(f'(mlx-ish: {len(mlx_listeners)})')}")
    add(f"    mlx processes    {len(procs)}")
    add("")

    # Anomalies
    add(_bold(_red("  WORTH NOTICING")))
    anomalies: list[str] = []
    if "disk_free" in hw and "disk_total" in hw:
        free_pct = 100 * hw["disk_free"] / max(1, hw["disk_total"])
        if free_pct < 5:
            anomalies.append(f"disk free is below 5%  ({_human_bytes(hw['disk_free'])})")
        elif free_pct < 15:
            anomalies.append(f"disk free is low  ({free_pct:.0f}% remaining)")
    unmanaged_listeners = [p for p in ports if p["pid"] not in active_pids
                           and p["port"] >= 8080]
    if unmanaged_listeners:
        anomalies.append(
            f"{len(unmanaged_listeners)} LISTEN port(s) on >=8080 not in our heartbeat registry — "
            "investigate before any blind kill"
        )
    stale = [r for r in A.list_all() if not r.get("_is_alive") and
             r.get("status") == "running"]
    if stale:
        anomalies.append(f"{len(stale)} stale heartbeat(s) — `mlx train aware --cleanup` to remove")
    if not anomalies:
        anomalies.append(_dim("(nothing — system is consistent)"))
    for a in anomalies:
        add(f"    {a}")

    add("")
    add(rule)
    add(_dim(f"  # {SCHEMA_VERSION}"))
    return "\n".join(lines)


def _cmd_train_scan(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0
    ap = argparse.ArgumentParser(prog="mlx train scan", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--brief", action="store_true",
                    help="One-line summary instead of full dashboard")
    ap.add_argument("--json", action="store_true",
                    help="Emit raw scan data as JSON instead of rendered text")
    ap.add_argument("--folder", default=None,
                    help="Precision mode: deep-walk one folder")
    ap.add_argument("--depth", type=int, default=4,
                    help="Max recursion depth for --folder (default 4)")
    ap.add_argument("--filter", default=None,
                    help="Only files with this extension (e.g. .safetensors)")
    ap.add_argument("--by-size", action="store_true",
                    help="With --folder: sort listing by size (else by recency)")
    ap.add_argument("--top", type=int, default=40,
                    help="With --folder: cap to first N files (default 40)")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    if args.folder:
        print(_render_folder_scan(
            Path(args.folder).expanduser(),
            depth=args.depth, ext_filter=args.filter,
            by_size=args.by_size, top=args.top,
        ))
        return 0

    if args.json:
        from . import awareness as A
        snap = {
            "ts": time.time(),
            "schema": SCHEMA_VERSION,
            "hardware": A.hardware_state(),
            "memory": A.memory_state(),
            "registry_minds": scan_minds_registry(),
            "projects": scan_projects_db(),
            "adapters": scan_adapters(),
            "datasets": scan_datasets(),
            "models_local": scan_models_local(),
            "hf_cache": scan_hf_cache(),
            "recent_runs": scan_recent_runs(),
            "reports": scan_reports(),
            "sessions_active": A.list_active(),
            "listening_ports": A.listening_ports(),
            "mlx_processes": A.mlx_processes(),
        }
        print(json.dumps(snap, indent=2, default=str))
        return 0

    print(render_scan(brief=args.brief))
    return 0


def _print_help() -> None:
    print(_bold("mlx train scan") + " — laser scan of everything on this machine")
    print()
    print(_bold(_yellow("Modes")))
    print("  mlx train scan                            full dashboard")
    print("  mlx train scan --json                     raw JSON for piping/scripting")
    print("  mlx train scan --folder PATH              precision: deep-walk one folder")
    print("  mlx train scan --folder PATH --depth N    cap recursion depth (default 4)")
    print("  mlx train scan --folder PATH --filter .safetensors")
    print("  mlx train scan --folder PATH --by-size    sort by file size, not recency")
    print("  mlx train scan --folder PATH --top 20     show first 20 files")
    print()
    print(_bold(_yellow("Dashboard covers")))
    print("  hardware · memory · registry minds · projects.db · trained adapters")
    print("  datasets · fused models · HF cache · recent runs · reports")
    print("  active sessions · LISTEN ports · mlx processes · anomalies")
    print()
    print(_bold(_yellow("Folder mode emits")))
    print("  total file count + bytes")
    print("  per-extension breakdown (with friendly labels — safetensors / gguf / jsonl …)")
    print("  per-directory breakdown (top by size)")
    print("  per-file listing (top by size or recency)")
    print()
    print(_dim(f"  read-only. Schema: {SCHEMA_VERSION}"))


# ─── Folder / precision scan ──────────────────────────────────────────────

_KNOWN_EXTS = {
    ".safetensors": "safetensors",
    ".gguf":        "gguf model",
    ".bin":         "binary weights",
    ".pt":          "torch pickle",
    ".jsonl":       "jsonl record stream",
    ".json":        "json document",
    ".md":          "markdown",
    ".yaml":        "yaml config",
    ".yml":         "yaml config",
    ".txt":         "plain text",
    ".py":          "python source",
    ".db":          "sqlite database",
    ".log":         "log file",
}


def _walk_with_depth(root: Path, max_depth: int):
    """Yield (path, depth_from_root). Skips dot-dirs (except .mlx)."""
    if not root.exists():
        return
    root = root.resolve()
    yield root, 0
    if max_depth < 1:
        return
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        cur, d = stack.pop()
        if d >= max_depth:
            continue
        try:
            for child in sorted(cur.iterdir()):
                if child.name.startswith(".") and child.name not in (".mlx",):
                    continue
                yield child, d + 1
                if child.is_dir():
                    stack.append((child, d + 1))
        except (PermissionError, OSError):
            continue


def _render_folder_scan(root: Path, *, depth: int, ext_filter: str | None,
                       by_size: bool, top: int) -> str:
    if not root.exists():
        return _red(f"  not found: {root}")
    rule = "═" * 78
    lines = [rule,
             f"  [scan]  precision  ·  {root}  ·  depth={depth}"
             + (f"  filter={ext_filter}" if ext_filter else ""),
             rule, ""]

    files: list[tuple[Path, int, float]] = []
    by_ext: Counter = Counter()
    by_ext_size: Counter = Counter()
    by_dir_count: Counter = Counter()
    by_dir_size: Counter = Counter()
    n_dirs = 0

    for p, d in _walk_with_depth(root, depth):
        if p.is_dir():
            n_dirs += 1
            continue
        try:
            ext = p.suffix.lower()
            if ext_filter and ext != ext_filter:
                continue
            size = p.stat().st_size
            mtime = p.stat().st_mtime
        except OSError:
            continue
        files.append((p, size, mtime))
        by_ext[ext] += 1
        by_ext_size[ext] += size
        try:
            rel = p.parent.relative_to(root)
            by_dir_count[str(rel)] += 1
            by_dir_size[str(rel)] += size
        except ValueError:
            by_dir_count["."] += 1
            by_dir_size["."] += size

    total = sum(by_ext_size.values())
    lines.append(_bold("  totals"))
    lines.append(f"    {len(files):>6} files in {n_dirs} folders   "
                 f"{_dim(_human_bytes(total))}")
    lines.append("")

    if by_ext:
        lines.append(_bold("  by extension"))
        for ext, n in by_ext.most_common(20):
            label = _KNOWN_EXTS.get(ext, "")
            lines.append(f"    {(ext or '<no-ext>'):14s}  {n:>6}  "
                         f"{_dim(_human_bytes(by_ext_size[ext]).rjust(10))}  {_dim(label)}")
        lines.append("")

    if by_dir_size:
        lines.append(_bold("  by directory  (top 12 by size)"))
        for dpath, sz in by_dir_size.most_common(12):
            n = by_dir_count[dpath]
            lines.append(f"    {(dpath or '.')[:50]:50s}  {n:>5} files  "
                         f"{_dim(_human_bytes(sz).rjust(10))}")
        lines.append("")

    if files:
        title = "by size" if by_size else "most recent"
        lines.append(_bold(f"  files  ({title}, top {top})"))
        if by_size:
            files.sort(key=lambda t: -t[1])
        else:
            files.sort(key=lambda t: -t[2])
        for p, size, mtime in files[:top]:
            try:
                rel = p.relative_to(root)
            except ValueError:
                rel = p
            age = time.time() - mtime
            if age < 3600:
                age_s = f"{int(age/60)}m"
            elif age < 86400:
                age_s = f"{age/3600:.1f}h"
            else:
                age_s = f"{age/86400:.1f}d"
            lines.append(f"    {_human_bytes(size).rjust(10)}  "
                         f"{age_s.rjust(6)} ago  "
                         f"{_dim(str(rel))}")
        lines.append("")

    lines.append(rule)
    return "\n".join(lines)
