#!/usr/bin/env python3
"""mem_guardian — watch MLX servers and system VM, intervene before a WS hang.

Background: a bloated unified-memory footprint (e.g. a pool/KV-cache allocation
path leaking) starves WindowServer's heartbeat and trips the launchd watchdog
(bug_type 409). This guardian watches the live mlx_lm servers and the
system-wide compressor, logs growth spikes with timestamps, and — when asked
to enforce — interrupts a runaway server before it takes the UI down with it.

Defaults are observe-only. Pass --enforce to allow intervention.

  python -m mlxs.scripts.mem_guardian                      # monitor
  python -m mlxs.scripts.mem_guardian --enforce            # monitor + kill
  python -m mlxs.scripts.mem_guardian --pid 1272 --enforce # single pid

Thresholds are per-process RSS (GB) and tuned for a 128 GB unified-memory box:
  warn   30 GB  log WARN
  relief 42 GB  POST /v1/cache/evict on the server (one-shot per crossing)
  kill   55 GB  SIGTERM, then SIGKILL after --grace seconds

System-wide: logs when kernel compressor pages > --sys-compressor-gb, and flags
per-interval RSS deltas larger than --spike-gb as SPIKE (candidate leak moment).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PAGE_BYTES = 16384  # Apple Silicon


@dataclass
class ServerProc:
    pid: int
    cmd: str
    port: int | None
    last_rss: int = 0
    peak_rss: int = 0
    relief_sent_at: float = 0.0
    term_sent_at: float = 0.0
    history: list[tuple[float, int]] = field(default_factory=list)
    # MLX probe state — populated from /v1/memory. None until first probe succeeds.
    mlx_active_gb: float | None = None
    mlx_cache_gb: float | None = None
    mlx_peak_gb: float | None = None
    mlx_probe_failed: bool = False


def _ps_snapshot() -> list[tuple[int, int, str]]:
    out = subprocess.run(
        ["ps", "-Ao", "pid=,rss=,command="],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0]); rss_kb = int(parts[1])
        except ValueError:
            continue
        rows.append((pid, rss_kb * 1024, parts[2]))
    return rows


def _discover(pattern: re.Pattern[str], pids: list[int] | None) -> list[tuple[int, str]]:
    hits = []
    for pid, _rss, cmd in _ps_snapshot():
        if pids and pid not in pids:
            continue
        if pattern.search(cmd):
            hits.append((pid, cmd))
    return hits


def _port_of(cmd: str) -> int | None:
    m = re.search(r"--port\s+(\d+)", cmd)
    return int(m.group(1)) if m else None


def _rss_of(pid: int) -> int | None:
    for p, rss, _c in _ps_snapshot():
        if p == pid:
            return rss
    return None


def _vm_stat() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    stats: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r'"?([A-Za-z0-9_ -]+)"?:\s+([0-9]+)', line)
        if m:
            stats[m.group(1).strip().lower().replace(" ", "_").replace("-", "_")] = int(m.group(2))
    return stats


def _gb(b: int) -> float:
    return b / (1024 ** 3)


def _probe_mlx_memory(port: int, timeout: float = 1.0) -> dict | None:
    """GET /v1/memory. Returns the decoded dict on success, None on any failure.
    Server must expose the /v1/memory endpoint (present in the forked mlx_lm)."""
    url = f"http://127.0.0.1:{port}/v1/memory"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read(4096).decode("utf-8", "replace")
            return json.loads(body)
    except Exception:  # noqa: BLE001 — probe is best-effort
        return None


def _post_evict(port: int, timeout: float = 2.0) -> tuple[bool, str]:
    url = f"http://127.0.0.1:{port}/v1/cache/evict"
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(4096).decode("utf-8", "replace")
            return True, f"http {r.status} {body[:200]}"
    except urllib.error.HTTPError as e:
        try:
            body = e.read(2048).decode("utf-8", "replace")
        except Exception:
            body = ""
        return False, f"http {e.code} {body[:200]}"
    except Exception as e:  # noqa: BLE001
        return False, f"err {type(e).__name__}: {e}"


def _signal(pid: int, sig: int) -> tuple[bool, str]:
    try:
        os.kill(pid, sig)
        return True, ""
    except ProcessLookupError:
        return False, "no-such-pid"
    except PermissionError as e:
        return False, f"perm: {e}"


class Logger:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = path.open("a", buffering=1)
        else:
            self.fh = None

    def log(self, kind: str, **fields) -> None:
        rec = {"ts": time.time(), "iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": kind, **fields}
        line = json.dumps(rec, default=str)
        sys.stderr.write(line + "\n"); sys.stderr.flush()
        if self.fh:
            self.fh.write(line + "\n")

    def close(self) -> None:
        if self.fh:
            self.fh.close()


def main() -> int:
    ap = argparse.ArgumentParser(prog="mem_guardian", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", action="append", type=int, default=None, help="Watch specific PID (repeatable)")
    ap.add_argument("--pattern", default=r"(mlx_lm|mlxs\.server|mlx-lm).*server", help="Command-line regex for discovery")
    ap.add_argument("--interval", type=float, default=2.0, help="Poll interval in seconds (default 2.0)")
    ap.add_argument("--warn-gb", type=float, default=30.0, help="WARN log threshold per server (default 30)")
    ap.add_argument("--relief-gb", type=float, default=42.0, help="Attempt /v1/cache/evict at this RSS (default 42)")
    ap.add_argument("--kill-gb", type=float, default=55.0, help="Hard kill threshold (default 55)")
    ap.add_argument("--spike-gb", type=float, default=2.0, help="Flag RSS delta > this as SPIKE (default 2.0)")
    ap.add_argument("--sys-compressor-gb", type=float, default=20.0, help="Log system compressor ≥ this (default 20)")
    ap.add_argument("--heavy-gb", type=float, default=5.0, help="Memory threshold to count a process as Metal-heavy (default 5). Uses /v1/memory active+cache when available, else RSS.")
    ap.add_argument("--max-metal-heavy", type=int, default=1, help="Max concurrent Metal-heavy MLX processes; >max logs cohabit + (with --enforce) SIGTERMs the youngest (default 1)")
    ap.add_argument("--grace", type=float, default=10.0, help="Seconds between SIGTERM and SIGKILL (default 10)")
    ap.add_argument("--no-mlx-probe", action="store_true", help="Skip /v1/memory probing; use RSS only. Default: probe when port is known.")
    ap.add_argument("--mlx-probe-timeout", type=float, default=1.0, help="Seconds to wait for /v1/memory response (default 1.0)")
    ap.add_argument("--log-file", default=str(Path.home() / ".mlx" / "guardian.log"), help="JSONL log (default ~/.mlx/guardian.log)")
    ap.add_argument("--enforce", action="store_true", help="Allow intervention (evict/kill). Default: observe only")
    ap.add_argument("--once", action="store_true", help="Run a single pass and exit")
    args = ap.parse_args()

    pattern = re.compile(args.pattern)
    log = Logger(Path(args.log_file) if args.log_file else None)
    stop = False

    def _sig(_signum, _frame):
        nonlocal stop; stop = True
    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)

    log.log("start", enforce=args.enforce, pattern=args.pattern, pid=args.pid,
            thresholds={"warn_gb": args.warn_gb, "relief_gb": args.relief_gb, "kill_gb": args.kill_gb,
                        "spike_gb": args.spike_gb, "heavy_gb": args.heavy_gb, "max_metal_heavy": args.max_metal_heavy},
            log_file=args.log_file)

    tracked: dict[int, ServerProc] = {}

    while not stop:
        # Discover and reconcile
        hits = _discover(pattern, args.pid)
        seen = set()
        for pid, cmd in hits:
            seen.add(pid)
            if pid not in tracked:
                tracked[pid] = ServerProc(pid=pid, cmd=cmd, port=_port_of(cmd))
                log.log("discovered", pid=pid, port=tracked[pid].port, cmd=cmd)
        # Drop gone pids
        for pid in list(tracked):
            if pid not in seen:
                log.log("gone", pid=pid, peak_gb=round(_gb(tracked[pid].peak_rss), 2))
                del tracked[pid]

        # System VM
        try:
            vm = _vm_stat()
            comp_pages = vm.get("pages_occupied_by_compressor") or vm.get("pages_stored_in_compressor") or 0
            free_pages = vm.get("pages_free", 0)
            comp_gb = comp_pages * PAGE_BYTES / (1024 ** 3)
            free_gb = free_pages * PAGE_BYTES / (1024 ** 3)
            if comp_gb >= args.sys_compressor_gb:
                log.log("sys_pressure", compressor_gb=round(comp_gb, 2), free_gb=round(free_gb, 2))
        except Exception as e:  # noqa: BLE001
            log.log("vm_stat_err", err=str(e))

        # Per-process
        for sp in tracked.values():
            rss = _rss_of(sp.pid)
            if rss is None:
                continue
            prev = sp.last_rss
            sp.last_rss = rss
            sp.peak_rss = max(sp.peak_rss, rss)
            sp.history.append((time.time(), rss))
            # Keep 60 samples (~2 min at 2s)
            if len(sp.history) > 60:
                sp.history.pop(0)

            rss_gb = _gb(rss)
            delta_gb = _gb(rss - prev) if prev else 0.0

            # MLX probe — ground truth for unified-memory usage. RSS undercounts
            # Metal-wired pages, so prefer /v1/memory when the endpoint answers.
            mlx_total_gb: float | None = None
            if not args.no_mlx_probe and sp.port:
                mx_info = _probe_mlx_memory(sp.port, timeout=args.mlx_probe_timeout)
                if mx_info and "active_gb" in mx_info:
                    sp.mlx_active_gb = mx_info.get("active_gb")
                    sp.mlx_cache_gb = mx_info.get("cache_gb")
                    sp.mlx_peak_gb = mx_info.get("peak_gb")
                    if sp.mlx_active_gb is not None:
                        mlx_total_gb = (sp.mlx_active_gb or 0) + (sp.mlx_cache_gb or 0)
                    if sp.mlx_probe_failed:
                        log.log("mlx_probe_recovered", pid=sp.pid, port=sp.port)
                        sp.mlx_probe_failed = False
                else:
                    if not sp.mlx_probe_failed:
                        log.log("mlx_probe_failed", pid=sp.pid, port=sp.port,
                                note="falling back to RSS for this pid")
                        sp.mlx_probe_failed = True

            # Decision signal: prefer MLX total when we have it, else RSS.
            effective_gb = max(rss_gb, mlx_total_gb) if mlx_total_gb is not None else rss_gb

            # Common fields emitted on every threshold event so the log line
            # tells the full story without cross-referencing.
            def _mem_fields():
                f = {"rss_gb": round(rss_gb, 2), "effective_gb": round(effective_gb, 2)}
                if mlx_total_gb is not None:
                    f["mlx_active_gb"] = round(sp.mlx_active_gb or 0, 2)
                    f["mlx_cache_gb"] = round(sp.mlx_cache_gb or 0, 2)
                    f["mlx_total_gb"] = round(mlx_total_gb, 2)
                return f

            if delta_gb >= args.spike_gb:
                log.log("spike", pid=sp.pid, port=sp.port,
                        delta_gb=round(delta_gb, 2), prev_gb=round(_gb(prev), 2),
                        **_mem_fields())

            if effective_gb >= args.kill_gb:
                log.log("kill_threshold", pid=sp.pid, port=sp.port, limit_gb=args.kill_gb,
                        enforce=args.enforce, **_mem_fields())
                if args.enforce:
                    now = time.time()
                    if not sp.term_sent_at:
                        ok, err = _signal(sp.pid, signal.SIGTERM)
                        log.log("sigterm", pid=sp.pid, ok=ok, err=err)
                        sp.term_sent_at = now
                    elif now - sp.term_sent_at >= args.grace:
                        ok, err = _signal(sp.pid, signal.SIGKILL)
                        log.log("sigkill", pid=sp.pid, ok=ok, err=err)
                        sp.term_sent_at = 0.0  # allow retry if it respawns same pid (unlikely)
            elif effective_gb >= args.relief_gb:
                now = time.time()
                # One relief attempt per 60s crossing
                if sp.port and (now - sp.relief_sent_at >= 60.0):
                    log.log("relief_threshold", pid=sp.pid, port=sp.port,
                            enforce=args.enforce, **_mem_fields())
                    if args.enforce:
                        ok, info = _post_evict(sp.port)
                        log.log("relief_evict", pid=sp.pid, port=sp.port, ok=ok, info=info)
                        sp.relief_sent_at = now
            elif effective_gb >= args.warn_gb:
                # Only log every ~10s for warn to avoid spam
                if int(time.time()) % 10 < args.interval:
                    log.log("warn", pid=sp.pid, port=sp.port,
                            peak_gb=round(_gb(sp.peak_rss), 2), **_mem_fields())

        # Metal co-residence check: use effective memory (MLX total when known,
        # else RSS) so processes that undercount in RSS still register as heavy.
        def _effective(sp: ServerProc) -> float:
            if sp.mlx_active_gb is not None:
                return max(_gb(sp.last_rss), (sp.mlx_active_gb or 0) + (sp.mlx_cache_gb or 0))
            return _gb(sp.last_rss)

        heavy = [sp for sp in tracked.values() if _effective(sp) >= args.heavy_gb]
        if len(heavy) > 1:
            by_age = sorted(heavy, key=lambda sp: sp.history[0][0] if sp.history else time.time())
            now_t = time.time()
            log.log("cohabit",
                    count=len(heavy),
                    max=args.max_metal_heavy,
                    pids=[sp.pid for sp in by_age],
                    ports=[sp.port for sp in by_age],
                    rss_gb=[round(_gb(sp.last_rss), 2) for sp in by_age],
                    mlx_total_gb=[round((sp.mlx_active_gb or 0) + (sp.mlx_cache_gb or 0), 2)
                                  if sp.mlx_active_gb is not None else None
                                  for sp in by_age],
                    effective_gb=[round(_effective(sp), 2) for sp in by_age],
                    ages_s=[round(now_t - (sp.history[0][0] if sp.history else now_t), 1) for sp in by_age])
            if len(heavy) > args.max_metal_heavy and args.enforce:
                youngest = by_age[-1]
                if not youngest.term_sent_at:
                    ok, err = _signal(youngest.pid, signal.SIGTERM)
                    log.log("cohabit_sigterm", pid=youngest.pid, port=youngest.port, ok=ok, err=err)
                    youngest.term_sent_at = now_t
                elif now_t - youngest.term_sent_at >= args.grace:
                    ok, err = _signal(youngest.pid, signal.SIGKILL)
                    log.log("cohabit_sigkill", pid=youngest.pid, port=youngest.port, ok=ok, err=err)
                    youngest.term_sent_at = 0.0

        if args.once:
            break
        # Sleep but responsive to signals
        slept = 0.0
        while not stop and slept < args.interval:
            time.sleep(min(0.25, args.interval - slept))
            slept += 0.25

    log.log("stop", tracked=list(tracked.keys()))
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
