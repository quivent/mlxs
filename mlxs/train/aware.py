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
    ap.add_argument("--hardware", action="store_true",
                    help="Show detailed hardware breakdown")
    ap.add_argument("--ports", action="store_true",
                    help="List TCP LISTEN ports + owning PIDs")
    ap.add_argument("--processes", action="store_true",
                    help="List mlx-related processes (ps scan)")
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

    if args.hardware:
        _render_hardware(A)
        return 0

    if args.ports:
        _render_ports(A)
        return 0

    if args.processes:
        _render_processes(A)
        return 0

    # ─── State report ────────────────────────────────────────────────────
    state = A.memory_state()
    hw = A.hardware_state()
    print(_bold(_yellow("[mlx train aware]")))
    print()
    print(_bold("  Hardware"))
    if "cpu_brand" in hw:
        cores = []
        if "perf_cores" in hw:
            cores.append(f"{hw['perf_cores']}P")
        if "eff_cores" in hw:
            cores.append(f"{hw['eff_cores']}E")
        if "cpu_count_total" in hw:
            cores.append(f"{hw['cpu_count_total']} total")
        cores_s = " / ".join(cores) if cores else ""
        print(f"    cpu           {hw['cpu_brand']}  {_dim(cores_s)}")
    if "gpu_name" in hw:
        gpu_extra = ""
        if "gpu_cores" in hw:
            gpu_extra = f"{hw['gpu_cores']} cores"
        elif "gpu_metal_family" in hw:
            gpu_extra = str(hw["gpu_metal_family"])
        print(f"    gpu           {hw['gpu_name']}  {_dim(gpu_extra)}")
    if "memsize" in hw:
        print(f"    memory        {_human_bytes(hw['memsize'])}  {_dim('unified')}")
    if "disk_free" in hw and "disk_total" in hw:
        used_pct = 100 * (1 - hw["disk_free"] / max(1, hw["disk_total"]))
        print(f"    disk (~)      {_human_bytes(hw['disk_free'])} free of "
              f"{_human_bytes(hw['disk_total'])}  {_dim(f'({used_pct:.0f}% used)')}")
    if "mlx_device" in hw:
        print(f"    mlx device    {hw['mlx_device']}")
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


def _render_hardware(A) -> None:
    hw = A.hardware_state()
    print(_bold(_yellow("[hardware]")))
    print()
    if not hw:
        print(_dim("  (couldn't read hardware state)"))
        return
    width = max(len(k) for k in hw)
    for k in sorted(hw):
        v = hw[k]
        if k in ("memsize", "disk_free", "disk_total"):
            v = _human_bytes(v)
        print(f"  {_cyan(k.ljust(width))}  {v}")


def _render_ports(A) -> None:
    """Every TCP LISTEN port. Mark which are owned by managed sessions."""
    ports = A.listening_ports()
    if not ports:
        print(_dim("  (no TCP LISTEN sockets, or lsof unavailable)"))
        return
    actives = {int(r.get("pid", 0)) for r in A.list_active()}
    print(_bold(_yellow(f"[ports]  ({len(ports)} listening)")))
    print()
    for p in sorted(ports, key=lambda r: r["port"]):
        managed = p["pid"] in actives
        marker = _green("◉") if managed else _dim("○")
        managed_s = _green("  managed") if managed else ""
        print(f"  {marker} :{p['port']:<6d}  pid={p['pid']:<6}  {p['command']:<14}  "
              f"{_dim(p['addr'])}{managed_s}")
    print()
    print(_dim("  ◉ = pid is an active training heartbeat (safe to act on)"))
    print(_dim("  ○ = unknown owner — investigate before any kill"))


def _render_processes(A) -> None:
    procs = A.mlx_processes()
    if not procs:
        print(_dim("  (no mlx-related processes found)"))
        return
    actives = {int(r.get("pid", 0)) for r in A.list_active()}
    print(_bold(_yellow(f"[processes]  ({len(procs)} mlx-related)")))
    print()
    for p in procs:
        managed = p["pid"] in actives
        marker = _green("◉") if managed else _dim("○")
        truncated = p["args"][:96] + ("…" if len(p["args"]) > 96 else "")
        print(f"  {marker} pid={p['pid']:<6}  {_dim(truncated)}")
    print()
    print(_dim("  ◉ = managed (active heartbeat)   ○ = present but not in our heartbeat registry"))


def _print_help() -> None:
    print(_bold("mlx train aware") + " — operational status of the training subsystem")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train aware                 sessions + memory + pre-flight + hardware summary")
    print("  mlx train aware --hardware      detailed hardware breakdown")
    print("  mlx train aware --ports         TCP LISTEN ports + owners (◉ managed / ○ unknown)")
    print("  mlx train aware --processes     mlx-related processes (ps scan)")
    print("  mlx train aware --all           include stale and completed heartbeats")
    print("  mlx train aware --cleanup       remove stale heartbeats")
    print("  mlx train aware --can-load X    pre-flight check for model X")
    print()
    print(_dim("  reads ~/.mlx/train/awareness/*.json plus live system state."))
    print(_dim("  marks managed PIDs (those with active heartbeats) so callers can act"))
    print(_dim("  surgically rather than blindly."))
