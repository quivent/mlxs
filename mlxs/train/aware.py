"""mlx train aware — operational status of the training subsystem.

Surfaces what `awareness.py` knows: live sessions, memory state,
recent crashes, dead-PID heartbeats. Optional --cleanup removes the
stale ones. Optional --can-load X tells you whether loading model X
would be safe right now.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


def _human_bytes(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _human_age(ts: float) -> str:
    age = time.time() - ts
    if age < 60:
        return f"{int(age)}s"
    if age < 3600:
        return f"{int(age/60)}m"
    if age < 86400:
        return f"{age/3600:.1f}h"
    return f"{age/86400:.1f}d"


def _cmd_train_aware(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train aware", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--all", action="store_true", help="Show stale and completed heartbeats too")
    ap.add_argument("--cleanup", action="store_true", help="Remove stale heartbeats")
    ap.add_argument("--can-load", default=None,
                    help="Check whether the named model would safely load")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    from . import awareness as A

    if args.cleanup:
        n, removed = A.cleanup_stale()
        print(_green(f"  removed {n} stale heartbeats"))
        for p in removed:
            print(_dim(f"    - {Path(p).name}"))
        if n == 0:
            return 0
        # fall through to print remaining state

    if args.can_load:
        ok, reason = A.can_load_safely(args.can_load)
        marker = _green("✓") if ok else _red("✗")
        print(f"  {marker} {args.can_load}  {_dim(reason)}")
        if not ok:
            return 1
        return 0

    # ─── State report ────────────────────────────────────────────────────
    state = A.memory_state()
    print(_bold(_yellow("[mlx train aware]")))
    print()
    print(_bold("  Memory"))
    if "hw_memsize" in state:
        print(f"    system        {_human_bytes(state['hw_memsize'])}")
    if "metal_active" in state:
        print(f"    metal active  {_human_bytes(state['metal_active'])}")
    if "metal_cache" in state:
        print(f"    metal cache   {_human_bytes(state['metal_cache'])}")
    if "metal_peak" in state:
        print(f"    metal peak    {_human_bytes(state['metal_peak'])}")
    if "maxrss_raw" in state:
        print(f"    proc maxrss   {state['maxrss_raw']:,}  {_dim('(units differ across OS)')}")
    print()

    # Pre-flight checks for the registry models
    print(_bold("  Pre-flight: would these models load safely?"))
    for alias in ("llama-tiny", "llama-small", "llama"):
        ok, reason = A.can_load_safely(alias)
        marker = _green("✓") if ok else _red("✗")
        print(f"    {marker} {alias:12s}  {_dim(reason)}")
    print()

    # Active sessions
    items = A.list_all() if args.all else A.list_active()
    if not items:
        print(_dim("  (no training sessions on this machine)"))
        return 0

    print(_bold("  Sessions" + (" (all)" if args.all else " (active)")))
    width = max(len(r.get("role", "")) for r in items) if items else 4
    for r in items:
        alive = r.get("_is_alive", True)
        status = r.get("status", "running")
        marker = _green("●") if alive else (_yellow("○") if status == "completed" else _red("×"))
        target = (r.get("current") or {}).get("target") or "-"
        method = (r.get("current") or {}).get("method") or "-"
        turn = (r.get("current") or {}).get("turn")
        turn_s = f"t{turn}" if turn is not None else ""
        age = _human_age(r.get("started_at") or time.time())
        last = _human_age(r.get("last_heartbeat") or time.time())
        pid = r.get("pid", "?")
        print(f"  {marker} {r.get('role', '?').ljust(width)}  "
              f"pid={pid:>6}  {target:<24}  {method:<16}  {turn_s:<6}  "
              f"started {age} ago, beat {last} ago  [{status}]")

    return 0


def _print_help() -> None:
    print(_bold("mlx train aware") + " — operational status of the training subsystem")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train aware                 active sessions + memory + pre-flight checks")
    print("  mlx train aware --all           include stale and completed heartbeats")
    print("  mlx train aware --cleanup       remove stale heartbeats")
    print("  mlx train aware --can-load X    pre-flight check for model X")
    print()
    print(_dim("  reads ~/.mlx/train/awareness/*.json — heartbeats from auto/live/etc."))
