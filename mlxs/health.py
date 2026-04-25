"""Unified health surface — ghost processes, memory pressure, silent crashes.

Three scanners, one report:
  * scan_ghosts()         — pidfiles / lsof / ps / shutdown.jsonl cross-check
  * scan_pressure()       — unified memory / wired / swap / per-server RSS
  * scan_recent_crashes() — shutdown.jsonl + stderr log evidence

Every scanner is side-effect-free and returns JSON-serializable data. A
separate `health_report()` synthesizes the three into an overall severity
for CLI / menubar consumption. `fix()` actions (killing ghosts, clearing
stale pidfiles) live in cli._cmd_health — this module only observes.

Severity ladder:
  ok    — nothing to see
  warn  — user should know but nothing is actively on fire
  crit  — metal-oom distance is small, or an unexplained disappearance
          just happened, or a tracked process is gone without a
          terminal event in shutdown.jsonl
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from mlxs.shutdown_log import LOG_PATH as SHUTDOWN_LOG, recent as _recent_events


LOG_DIR = Path.home() / ".mlx" / "logs"
HEALTH_LOG = LOG_DIR / "health.jsonl"
PROXY_PIDFILE = Path.home() / ".mlx" / "proxy.pid"
STATE_DIR = Path.home() / ".mlx" / "state"
CLEARED_UNTIL = STATE_DIR / "crashes_cleared_until"

SEV_OK = "ok"
SEV_WARN = "warn"
SEV_CRIT = "crit"
_SEV_ORDER = {SEV_OK: 0, SEV_WARN: 1, SEV_CRIT: 2}


def _max_sev(*sevs: str) -> str:
    return max(sevs, key=lambda s: _SEV_ORDER.get(s, 0))


# ─── helpers ─────────────────────────────────────────────────────────────

def _pid_alive(pid: int) -> bool:
    """True if the pid currently refers to a running process we can signal."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        # PermissionError means the process exists but isn't ours — still alive.
        return isinstance(_last_exc(), PermissionError)
    except OSError:
        return False


def _last_exc():
    import sys
    return sys.exc_info()[1]


def _ps_args(pid: int) -> str:
    """Return the `ps -o args=` line for pid, or '' if the pid is gone."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "args=", "-p", str(pid)],
            text=True, stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _lsof_port(port: int) -> list[dict]:
    """Processes listening on TCP port. Returns [] on any lsof error."""
    try:
        out = subprocess.check_output(
            ["lsof", f"-iTCP:{port}", "-sTCP:LISTEN", "-n", "-P"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            rows.append({"command": parts[0], "pid": int(parts[1])})
        except ValueError:
            continue
    return rows


_MENUBAR_MARKERS = ("mlx-menubar", "menubar/mlx")


def _ps_all_mlx() -> list[dict]:
    """Processes matching the canonical MLX server pattern.

    We deliberately reuse cli._SERVER_PATTERN instead of a broader regex:
    anything looser picks up the menubar binary itself (path contains
    'mlxs/menubar/') and shells sourcing snapshot files under a
    directory named 'mlxs'.
    """
    try:
        from mlxs.cli import _SERVER_PATTERN
    except ImportError:
        return []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,args"], text=True, stderr=subprocess.DEVNULL,
        ).splitlines()[1:]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    rows: list[dict] = []
    for line in out:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, args = parts
        if not _SERVER_PATTERN.search(args):
            continue
        if "grep" in args:
            continue
        if any(m in args for m in _MENUBAR_MARKERS):
            continue
        try:
            rows.append({"pid": int(pid_s), "args": args})
        except ValueError:
            continue
    return rows


def _read_proxy_pidfile() -> dict | None:
    if not PROXY_PIDFILE.exists():
        return None
    try:
        return json.loads(PROXY_PIDFILE.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _tail_bytes(path: Path, n: int = 4096) -> str:
    """Last n bytes of a file as decoded text, best-effort."""
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    offset = max(0, size - n)
    try:
        with path.open("rb") as f:
            f.seek(offset)
            blob = f.read()
    except OSError:
        return ""
    return blob.decode("utf-8", errors="replace")


# ─── crash log scanning ──────────────────────────────────────────────────

_OOM_PATTERNS = [
    re.compile(r"metal:\s*(out of memory|command buffer.*failed)", re.IGNORECASE),
    re.compile(r"runtimeerror.*(out of memory|metal)", re.IGNORECASE),
    re.compile(r"libc\+\+abi.*terminating", re.IGNORECASE),
    re.compile(r"abort trap", re.IGNORECASE),
    re.compile(r"killed: 9", re.IGNORECASE),
    re.compile(r"malloc.*can't allocate", re.IGNORECASE),
    re.compile(r"segmentation fault", re.IGNORECASE),
]


def _classify_tail(text: str) -> str | None:
    """Return a short diagnostic string if the log tail matches a known
    death pattern, else None."""
    for pat in _OOM_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0).strip()
    return None


def _log_path_for_alias(alias: str) -> Path:
    return LOG_DIR / f"serve-{alias}.log"


def _latest_archive(base: Path) -> Path | None:
    """Most-recent timestamped rotation of `base` (shape: base.YYYYMMDD-HHMMSS)."""
    try:
        archives = sorted(
            base.parent.glob(f"{base.name}.20*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    return archives[0] if archives else None


def _evidence_for_port(port: int, alias_hint: str | None = None,
                       tail_bytes: int = 8192) -> dict:
    """Look for stderr-log evidence of a crash on this port.

    Resolution order:
      1. log_path recorded on the most-recent `started` event for this port
      2. serve-<alias>.log (current session)
      3. latest rotated archive of (2) — catches the case where the server
         crashed and a new one was already launched, rotating the old log

    Returns {log_path, log_tail, diagnostic} with empties/None on misses.
    """
    # Walk started events backward for this port.
    recorded_log: str | None = None
    alias: str | None = alias_hint
    for ev in reversed(_recent_events(limit=0)):
        if ev.get("event") != "started":
            continue
        if ev.get("port") != port:
            continue
        recorded_log = ev.get("log_path") or None
        alias = alias or (ev.get("alias") or "")
        break

    candidates: list[Path] = []
    if recorded_log:
        candidates.append(Path(recorded_log))
    if alias:
        p = _log_path_for_alias(alias)
        if p not in candidates:
            candidates.append(p)
    # Archive fallback for each candidate.
    archive_candidates: list[Path] = []
    for c in candidates:
        a = _latest_archive(c)
        if a is not None:
            archive_candidates.append(a)
    candidates.extend(archive_candidates)

    for path in candidates:
        if not path.exists():
            continue
        tail = _tail_bytes(path, tail_bytes)
        if not tail.strip():
            continue
        return {
            "log_path": str(path),
            "log_tail": tail[-tail_bytes:],
            "diagnostic": _classify_tail(tail),
        }
    # Fall through: report the best-known path even when we couldn't read it.
    best = candidates[0] if candidates else None
    return {
        "log_path": str(best) if best else None,
        "log_tail": "",
        "diagnostic": None,
    }


# ─── scan_ghosts ─────────────────────────────────────────────────────────

def scan_ghosts() -> dict:
    """Cross-reference live sources to find tracking gaps.

    Returns {severity, items: [...]}. Each item has a `kind` discriminator:
      stale_pidfile        — pidfile pid is dead
      missing_after_start  — shutdown.jsonl has 'started' but pid is gone,
                             and no terminal event was recorded
      unknown_port_owner   — lsof reports an mlx-looking listener on a known
                             port that _find_servers() didn't return
      orphan_mlx_process   — mlx-matching ps entry not associated with any
                             port / alias we know about
    """
    items: list[dict] = []

    # 1) Proxy pidfile staleness.
    info = _read_proxy_pidfile()
    if info and isinstance(info, dict):
        try:
            pid = int(info.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid and not _pid_alive(pid):
            items.append({
                "kind": "stale_pidfile",
                "severity": SEV_WARN,
                "path": str(PROXY_PIDFILE),
                "pid": pid,
                "port": info.get("port"),
                "alias": info.get("alias"),
                "hint": "remove file or run `mlx health fix`",
            })

    # 2) started-without-terminal: a server we armed with shutdown hooks is
    #    gone without leaving an exited/signal/crash/disappeared row.
    events = _recent_events(limit=0)
    terminal = {"exited", "signal", "crash", "disappeared"}
    by_port_started: dict[int, dict] = {}
    by_port_terminal_ts: dict[int, float] = {}
    by_port_pid: dict[int, int] = {}
    for ev in events:
        try:
            port = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        kind = ev.get("event")
        if kind == "started":
            by_port_started[port] = ev
            try:
                by_port_pid[port] = int(ev.get("pid") or 0)
            except (TypeError, ValueError):
                by_port_pid[port] = 0
        elif kind in terminal:
            ts = float(ev.get("ts") or 0.0)
            prev = by_port_terminal_ts.get(port, 0.0)
            if ts > prev:
                by_port_terminal_ts[port] = ts

    for port, start_ev in by_port_started.items():
        start_ts = float(start_ev.get("ts") or 0.0)
        term_ts = by_port_terminal_ts.get(port, 0.0)
        if term_ts >= start_ts:
            continue  # terminal event already recorded after this start
        pid = by_port_pid.get(port, 0)
        if pid and _pid_alive(pid):
            # Legitimately still running — check it matches _find_servers.
            live_args = _ps_args(pid)
            if "mlx" in live_args or "llama-server" in live_args:
                continue
            # Weird — pid is alive but doesn't look like ours.
            items.append({
                "kind": "missing_after_start",
                "severity": SEV_WARN,
                "port": port,
                "pid": pid,
                "alias": start_ev.get("alias"),
                "note": "pid alive but argv no longer matches mlx",
                "evidence": _evidence_for_port(port, start_ev.get("alias")),
            })
            continue
        # pid is gone, no terminal event — silent disappearance.
        items.append({
            "kind": "missing_after_start",
            "severity": SEV_CRIT,
            "port": port,
            "pid": pid,
            "alias": start_ev.get("alias"),
            "model": start_ev.get("model"),
            "started_at": start_ts,
            "age_s": time.time() - start_ts,
            "evidence": _evidence_for_port(port, start_ev.get("alias")),
        })

    # 3) lsof-based port sweep: any mlx port that's bound by a pid the cli
    #    doesn't know about. Ports to scan = every distinct port seen in
    #    started events (recent sessions) ∪ the proxy default.
    try:
        from mlxs.cli import _find_servers as _live_servers
        # Unfiltered — we want EVERY ps-match (mid-start, mid-stop,
        # zombie) because those are exactly the pids we'll compare
        # against lsof/pidfile evidence to detect divergence.
        live = _live_servers(verify_listening=False)
    except Exception:
        live = []
    live_pids = {int(s.get("pid", 0) or 0) for s in live}
    live_ports = {
        int(s["port"]) for s in live
        if str(s.get("port", "")).isdigit()
    }

    candidate_ports: set[int] = set(by_port_started.keys())
    candidate_ports.add(8888)  # proxy default
    candidate_ports.update(live_ports)

    try:
        from mlxs.cli import _SERVER_PATTERN
    except ImportError:
        _SERVER_PATTERN = None
    for port in sorted(candidate_ports):
        listeners = _lsof_port(port)
        for ln in listeners:
            if ln["pid"] in live_pids:
                continue
            args = _ps_args(ln["pid"])
            if _SERVER_PATTERN is None or not _SERVER_PATTERN.search(args):
                continue
            if any(m in args for m in _MENUBAR_MARKERS):
                continue
            items.append({
                "kind": "unknown_port_owner",
                "severity": SEV_WARN,
                "port": port,
                "pid": ln["pid"],
                "command": ln["command"],
                "args": args[:500],
                "hint": f"not tracked by `mlx status` — kill {ln['pid']} or register it",
            })

    # 4) ps-matching entries that _find_servers missed. `_ps_all_mlx` uses
    #    the same canonical pattern as _find_servers, so in practice this
    #    fires only for race-condition cases (mid-spawn / mid-exit). Still
    #    worth surfacing because it indicates we're losing coverage.
    tracked_pids = live_pids | {int(e.get("pid") or 0) for e in events
                                 if e.get("event") == "started"
                                 and _pid_alive(int(e.get("pid") or 0))}
    seen_ghost_pids = {it["pid"] for it in items if "pid" in it}
    for row in _ps_all_mlx():
        pid = row["pid"]
        if pid in tracked_pids or pid in seen_ghost_pids:
            continue
        if os.getpid() == pid:
            continue
        items.append({
            "kind": "orphan_mlx_process",
            "severity": SEV_WARN,
            "pid": pid,
            "args": row["args"][:500],
            "hint": "process matches server pattern but isn't tracked — check `mlx status`",
        })

    severity = SEV_OK
    for it in items:
        severity = _max_sev(severity, it.get("severity", SEV_OK))
    return {"severity": severity, "count": len(items), "items": items}


# ─── scan_pressure ───────────────────────────────────────────────────────

def _vm_stat() -> dict[str, int]:
    """Parse `vm_stat` into a dict of page counters."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    rec: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r"([^:]+):\s+(\d+)", line.strip())
        if not m:
            continue
        rec[m.group(1).strip().lower().replace(" ", "_")] = int(m.group(2))
    return rec


def _page_size() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 16384  # apple silicon default


def _total_mem_gb() -> float:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1e9
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0.0


def _swap_usage() -> dict[str, float]:
    """macOS swap: returns {'used_gb', 'total_gb'} via sysctl vm.swapusage."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"used_gb": 0.0, "total_gb": 0.0}
    total_m = re.search(r"total\s*=\s*([\d.]+)M", out)
    used_m = re.search(r"used\s*=\s*([\d.]+)M", out)
    return {
        "used_gb": float(used_m.group(1)) / 1024 if used_m else 0.0,
        "total_gb": float(total_m.group(1)) / 1024 if total_m else 0.0,
    }


def _mem_pressure_percent() -> float | None:
    """macOS memory_pressure percentage — 0..100. None if tool missing."""
    try:
        out = subprocess.check_output(
            ["memory_pressure", "-Q"], text=True,
            stderr=subprocess.DEVNULL, timeout=3,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    # Output line: "System-wide memory free percentage: 34%"
    m = re.search(r"free percentage:\s*(\d+)%", out)
    if m:
        return 100.0 - float(m.group(1))
    return None


def _rss_gb(pid: int) -> float:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return int(out) / 1024 / 1024 if out else 0.0
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0.0


def scan_pressure() -> dict:
    """Unified-memory pressure snapshot. Apple Silicon-flavored."""
    vm = _vm_stat()
    pg = _page_size()
    total_gb = _total_mem_gb()
    swap = _swap_usage()
    pressure = _mem_pressure_percent()

    def _pages_to_gb(key: str) -> float:
        return vm.get(key, 0) * pg / 1e9

    free_gb = (
        _pages_to_gb("pages_free")
        + _pages_to_gb("pages_speculative")
        + _pages_to_gb("pages_purgeable")
        + _pages_to_gb("pages_inactive")  # reclaimable
    )
    wired_gb = _pages_to_gb("pages_wired_down")
    compressed_gb = _pages_to_gb("pages_occupied_by_compressor")
    active_gb = _pages_to_gb("pages_active")
    # File-backed vs anonymous split. File-backed pages are mmap'd from
    # disk (safetensors, dylibs, text) and are reclaimable under pressure
    # — macOS counts them toward "free" for allocation purposes but they
    # still show up in `ps rss`. Anonymous pages are heap / stack / Metal
    # and are NOT reclaimable without swap. Surfacing both helps the user
    # see "49 GB file cache" as a distinct thing from "37 GB llama heap".
    file_backed_gb = _pages_to_gb("file-backed_pages")
    anon_gb = _pages_to_gb("anonymous_pages")

    # Per-server RSS. Unfiltered so mid-startup memory footprint is shown.
    try:
        from mlxs.cli import _find_servers as _live_servers
        live = _live_servers(verify_listening=False)
    except Exception:
        live = []
    per_server = []
    total_server_rss_gb = 0.0
    for s in live:
        pid = int(s.get("pid", 0) or 0)
        if pid <= 0:
            continue
        rss = _rss_gb(pid)
        total_server_rss_gb += rss
        per_server.append({
            "alias": s.get("alias") or s.get("model") or "?",
            "port": s.get("port"),
            "pid": pid,
            "rss_gb": round(rss, 2),
        })

    # Severity model:
    # crit — free < 4 GB OR wired > 85% of total OR pressure > 80
    # warn — free < 12 GB OR wired > 70% of total OR pressure > 50 OR swap used > 2 GB
    # ok   — otherwise
    wired_frac = (wired_gb / total_gb) if total_gb else 0.0
    sev = SEV_OK
    alerts: list[str] = []
    if free_gb < 4.0:
        sev = _max_sev(sev, SEV_CRIT)
        alerts.append(f"free memory critical: {free_gb:.1f} GB")
    elif free_gb < 12.0:
        sev = _max_sev(sev, SEV_WARN)
        alerts.append(f"free memory low: {free_gb:.1f} GB")
    if wired_frac >= 0.85:
        sev = _max_sev(sev, SEV_CRIT)
        alerts.append(f"wired memory critical: {wired_gb:.1f} / {total_gb:.1f} GB ({wired_frac*100:.0f}%)")
    elif wired_frac >= 0.70:
        sev = _max_sev(sev, SEV_WARN)
        alerts.append(f"wired memory high: {wired_gb:.1f} / {total_gb:.1f} GB ({wired_frac*100:.0f}%)")
    if pressure is not None:
        if pressure >= 80.0:
            sev = _max_sev(sev, SEV_CRIT)
            alerts.append(f"system memory pressure critical: {pressure:.0f}%")
        elif pressure >= 50.0:
            sev = _max_sev(sev, SEV_WARN)
            alerts.append(f"system memory pressure elevated: {pressure:.0f}%")
    if swap["used_gb"] >= 2.0:
        sev = _max_sev(sev, SEV_WARN)
        alerts.append(f"swap in use: {swap['used_gb']:.1f} / {swap['total_gb']:.1f} GB")

    return {
        "severity": sev,
        "total_gb": round(total_gb, 2),
        "free_gb": round(free_gb, 2),
        "wired_gb": round(wired_gb, 2),
        "wired_frac": round(wired_frac, 3),
        "active_gb": round(active_gb, 2),
        "compressed_gb": round(compressed_gb, 2),
        "file_cache_gb": round(file_backed_gb, 2),
        "anon_gb": round(anon_gb, 2),
        "swap_used_gb": round(swap["used_gb"], 2),
        "swap_total_gb": round(swap["total_gb"], 2),
        "pressure_pct": pressure,
        "per_server": per_server,
        "total_server_rss_gb": round(total_server_rss_gb, 2),
        "alerts": alerts,
    }


# ─── scan_recent_crashes ─────────────────────────────────────────────────

def cleared_until() -> float:
    """Timestamp before which crash events are suppressed from scans.
    `mlx health clear` writes the current time here; anything older is
    hidden from the banner and the menubar. Events after this time show up
    again, so new crashes are never hidden automatically."""
    try:
        return float(CLEARED_UNTIL.read_text().strip())
    except (OSError, ValueError):
        return 0.0


def mark_cleared() -> float:
    """Hide every current crash event. Returns the timestamp written."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    CLEARED_UNTIL.write_text(f"{now}\n")
    append_health_event({"action": "clear_crashes", "cleared_until": now})
    return now


def scan_recent_crashes(window_s: float = 3600.0) -> dict:
    """Return {severity, items} for shutdown events inside window_s seconds.
    Items include crashes, SIGKILL/SIGABRT signals, and any synthetic
    disappeared rows written by detect_missing_shutdowns(). Events with
    ts <= cleared_until() are filtered out — that's how `mlx health clear`
    silences a batch of alerts without losing the underlying records in
    shutdown.jsonl."""
    cutoff = time.time() - window_s
    ack = cleared_until()
    items: list[dict] = []

    # Port→alias lookup from any started event.
    alias_by_port: dict[int, str] = {}
    for ev in _recent_events(limit=0):
        if ev.get("event") != "started":
            continue
        try:
            p = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        alias_by_port[p] = ev.get("alias") or ""

    for ev in _recent_events(limit=0):
        ts = float(ev.get("ts") or 0.0)
        if ts < cutoff:
            continue
        if ts <= ack:
            continue
        kind = ev.get("event")
        if kind == "crash":
            items.append({
                "kind": "crash",
                "severity": SEV_CRIT,
                "ts": ts,
                "age_s": time.time() - ts,
                "port": ev.get("port"),
                "alias": alias_by_port.get(ev.get("port") or -1, ""),
                "exc_type": ev.get("exc_type"),
                "exc_msg": ev.get("exc_msg"),
                "uptime_s": ev.get("uptime_s"),
                "evidence": _evidence_for_port(
                    ev.get("port") or -1, alias_by_port.get(ev.get("port") or -1)
                ) if ev.get("port") else None,
            })
        elif kind == "disappeared":
            # `ts` is the detection time, not the death time. The actual death
            # sits somewhere in [started_at, ts]. Both are reported so the
            # display can say "ran for Ys, detected Xs ago".
            started_at = ev.get("started_at")
            ran_for_s = (float(ts) - float(started_at)) if started_at else None
            items.append({
                "kind": "disappeared",
                "severity": SEV_CRIT,
                "ts": ts,
                "age_s": time.time() - ts,  # since detection
                "started_at": started_at,
                "ran_for_s": ran_for_s,
                "port": ev.get("port"),
                "alias": ev.get("alias") or alias_by_port.get(ev.get("port") or -1, ""),
                "diagnostic": ev.get("diagnostic"),
                "evidence_tail": ev.get("evidence_tail", ""),
            })
        elif kind == "signal":
            sig = ev.get("signal") or ""
            if sig in ("SIGKILL", "SIGABRT", "SIGSEGV", "SIGBUS"):
                items.append({
                    "kind": "hard_signal",
                    "severity": SEV_CRIT if sig != "SIGABRT" else SEV_WARN,
                    "ts": ts,
                    "age_s": time.time() - ts,
                    "port": ev.get("port"),
                    "alias": alias_by_port.get(ev.get("port") or -1, ""),
                    "signal": sig,
                    "uptime_s": ev.get("uptime_s"),
                    "evidence": _evidence_for_port(
                        ev.get("port") or -1, alias_by_port.get(ev.get("port") or -1)
                    ) if ev.get("port") else None,
                })

    sev = SEV_OK
    for it in items:
        sev = _max_sev(sev, it["severity"])
    return {"severity": sev, "count": len(items), "window_s": window_s, "items": items}


# ─── scan_backends ───────────────────────────────────────────────────────

def _port_has_listener(port: int) -> bool:
    """Thin wrapper so scan_backends doesn't need the full lsof row shape."""
    return bool(_lsof_port(port))


def scan_backends(
    expectation_window_s: float = 86400.0,
    min_uptime_s: float = 300.0,
) -> dict:
    """Compare expected backends (recently-`started` aliases) against live
    listeners. Emits `backend_down` items for anything the user was
    running recently that has no listener right now.

    An alias is "expected" when its most-recent `started` event:
      * falls inside `expectation_window_s` (24 h default), AND
      * either carried a `--profile` (deliberate production launch) OR
        ran for at least `min_uptime_s` before going down (5 min
        default — enough that we can distinguish a real service from a
        30-second one-shot `mlx serve` that the user Ctrl-C'd).

    Intentional stops (requested/signal/exited after the start) never
    count as expected — those are the user taking the backend down on
    purpose.
    """
    cutoff = time.time() - expectation_window_s
    events = _recent_events(limit=0)

    # Most-recent started per (alias, port).
    latest_by_key: dict[tuple[str, int], dict] = {}
    for ev in events:
        if ev.get("event") != "started":
            continue
        try:
            port = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        alias = (ev.get("alias") or "").strip()
        if not alias:
            continue
        ts = float(ev.get("ts") or 0.0)
        if ts < cutoff:
            continue
        key = (alias, port)
        prev = latest_by_key.get(key)
        if prev is None or ts >= float(prev.get("ts") or 0.0):
            latest_by_key[key] = ev

    # Recent terminal events per port — so we know whether the expected
    # start was later taken down on purpose.
    terminal_by_port: dict[int, dict] = {}
    for ev in events:
        if ev.get("event") not in ("requested", "signal", "exited"):
            continue
        try:
            port = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        ts = float(ev.get("ts") or 0.0)
        prev = terminal_by_port.get(port)
        if prev is None or ts >= float(prev.get("ts") or 0.0):
            terminal_by_port[port] = ev

    # Death time per port (so we can compute uptime-before-death for the
    # "did this thing run long enough to count as production" heuristic).
    crash_ts_by_port: dict[int, float] = {}
    for ev in events:
        if ev.get("event") not in ("crash", "disappeared", "signal"):
            continue
        try:
            port = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        ts = float(ev.get("ts") or 0.0)
        prev = crash_ts_by_port.get(port, 0.0)
        if ts > prev:
            crash_ts_by_port[port] = ts

    items: list[dict] = []
    for (alias, port), start_ev in latest_by_key.items():
        start_ts = float(start_ev.get("ts") or 0.0)
        # If there's a requested/signal/exited AFTER this start, the user
        # intentionally stopped it — don't flag as down. (crash/disappeared
        # aren't in terminal_by_port; reaching this branch means the
        # termination was deliberate.)
        term = terminal_by_port.get(port)
        if term and float(term.get("ts") or 0.0) >= start_ts:
            continue
        if _port_has_listener(port):
            continue  # healthy
        # Down — but was it "expected" to stay up? Profile-launched
        # backends always count. Ad-hoc ones count only if they ran long
        # enough before dying that they were clearly in-use.
        profile = (start_ev.get("profile") or "").strip()
        crash_ts = crash_ts_by_port.get(port, 0.0)
        uptime_s = (crash_ts - start_ts) if crash_ts > start_ts else (time.time() - start_ts)
        if not profile and uptime_s < min_uptime_s:
            continue  # brief one-shot; don't count as down production
        if profile:
            hint = f"restart with `mlx serve --profile {profile}`"
        else:
            hint = f"restart with `mlx serve {alias}`"
        items.append({
            "kind": "backend_down",
            "severity": SEV_CRIT,
            "alias": alias,
            "port": port,
            "profile": profile,
            "model": start_ev.get("model") or "",
            "last_started_at": start_ts,
            "last_started_age_s": time.time() - start_ts,
            "last_uptime_s": uptime_s,
            "hint": hint,
        })

    severity = SEV_OK
    for it in items:
        severity = _max_sev(severity, it.get("severity", SEV_OK))
    return {"severity": severity, "count": len(items), "items": items}


# ─── scan_watchdog_state ─────────────────────────────────────────────────

def scan_watchdog_state(recent_crashes: dict) -> dict:
    """Is the self-healing daemon running? If recent crashes exist and it's
    not, flag that — production backends need the watchdog to auto-restart.

    Returns {severity, running, pid, items}. The `items` list stays empty
    when the state is fine (running, or no crashes to heal).
    """
    try:
        from mlxs.watchdog import running_pid as _wd_pid
    except ImportError:
        return {"severity": SEV_OK, "running": False, "pid": None, "items": []}

    pid = _wd_pid()
    running = pid is not None
    items: list[dict] = []

    # If crashes are pending and no daemon is there to react, that's warn
    # (not crit — the backend might still be up; this is about future
    # resilience, not current outage).
    crash_count = int(recent_crashes.get("count", 0) or 0)
    if not running and crash_count > 0:
        items.append({
            "kind": "watchdog_absent",
            "severity": SEV_WARN,
            "crash_count": crash_count,
            "hint": "start self-healing daemon: `mlx watchdog start`",
        })

    severity = items[0]["severity"] if items else SEV_OK
    return {"severity": severity, "running": running, "pid": pid, "items": items}


# ─── scan_platform_tuning ────────────────────────────────────────────────

def _iogpu_wired_limit_mb() -> int | None:
    """Current macOS Metal wired-memory cap. None when sysctl is absent."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    try:
        return int(out)
    except ValueError:
        return None


def _profile_metal_memory_gb(profile_name: str) -> float | None:
    """Look up --metal-memory-gb on a given profile, if defined."""
    if not profile_name:
        return None
    try:
        from mlxs.profiles import by_name as _pbn
    except ImportError:
        return None
    p = _pbn(profile_name)
    if p is None:
        return None
    v = p.args.get("--metal-memory-gb")
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def scan_platform_tuning(backends: dict, crashes: dict) -> dict:
    """Flag platform-level tuning misses that keep surfacing as crashes.

    Current check: when the macOS `iogpu.wired_limit_mb` is at its default
    (0 ≈ ~96 GB on M4 Max 128 GB) AND a recently-used profile asks for a
    Metal heap larger than fits under that cap, mark it. This is the
    default-iogpu-cap-vs-70-GB-profile silent-OOM pattern that gave us 14
    disappearances on port 8081 with no stderr and no kernel-log evidence.
    """
    items: list[dict] = []
    limit_mb = _iogpu_wired_limit_mb()
    if limit_mb is None:
        return {"severity": SEV_OK, "items": items, "limit_mb": None}

    # Silent-crash fingerprint: any recent `disappeared` row with no
    # diagnostic AND no kernel/system evidence = Metal-cap-OOM shape.
    silent_crashes = [
        it for it in (crashes.get("items", []) or [])
        if it.get("kind") == "disappeared" and not it.get("diagnostic")
    ]
    silent_fingerprint = bool(silent_crashes)

    # Find the largest Metal heap anything we know about is asking for.
    # Source (a): profiles referenced by backends/crashes.
    candidate_profiles: set[str] = set()
    for it in backends.get("items", []) or []:
        pn = (it.get("profile") or "").strip()
        if pn:
            candidate_profiles.add(pn)
    events = _recent_events(limit=0)
    for ev in events:
        if ev.get("event") != "started":
            continue
        prof = (ev.get("profile") or "").strip()
        if prof:
            candidate_profiles.add(prof)
    max_gb = 0.0
    blaming_profile = ""
    for pn in candidate_profiles:
        gb = _profile_metal_memory_gb(pn)
        if gb is not None and gb > max_gb:
            max_gb = gb
            blaming_profile = pn

    # Source (b): if no profile makes a demand but a large-model alias is
    # actively running or recently died silently, use a conservative
    # estimate based on the model name. This covers ad-hoc launches
    # (`mlx serve llama`) that never touched the profile system.
    if not max_gb:
        big_model_aliases = set()
        for ev in events:
            if ev.get("event") != "started":
                continue
            model = (ev.get("model") or "").lower()
            alias = (ev.get("alias") or "").strip()
            if not alias:
                continue
            # Rough: 70B 4bit ~ 35 GB weights, needs ~ 60 GB Metal heap
            # with cache; 27B ~ 14 GB, 20 GB heap. Anything "70b" qualifies.
            if "70b" in model or "70-b" in model:
                big_model_aliases.add((alias, 60.0))
            elif "27b" in model or "27-b" in model:
                big_model_aliases.add((alias, 20.0))
        for _alias, gb in big_model_aliases:
            if gb > max_gb:
                max_gb = gb
                blaming_profile = f"(ad-hoc {_alias})"

    # No big heap demand + no silent crashes → platform tuning is a non-issue.
    if not max_gb and not silent_fingerprint:
        return {"severity": SEV_OK, "items": items, "limit_mb": limit_mb}
    # Silent crashes with no size hint at all → still worth surfacing as
    # "investigate wired cap" even without a concrete target number.
    if not max_gb:
        max_gb = 60.0  # conservative default when we have a silent-OOM fingerprint

    # Default is 0 ≈ Apple-picked effective cap (varies by SKU/OS, often
    # lower than you'd expect). Recommended 87040 MB = 85 GiB is tuned
    # for the single-backend case (llama-70B or hive-qwen alone): enough
    # to fit the 70B weights + KV cache + system overhead with ~15 GB
    # headroom, while staying conservative enough to leave RAM for
    # non-Metal work. For co-residency (llama + qwen at once) bump this
    # to 112640 (110 GiB) to fit both weight sets.
    suggested_mb = 87040
    if limit_mb == 0 or limit_mb < int(max_gb * 1024 * 1.05):
        sev = SEV_CRIT if silent_fingerprint else SEV_WARN
        items.append({
            "kind": "metal_cap_default" if limit_mb == 0 else "metal_cap_low",
            "severity": sev,
            "limit_mb": limit_mb,
            "suggested_mb": suggested_mb,
            "profile": blaming_profile,
            "profile_metal_gb": max_gb,
            "silent_crash_fingerprint": silent_fingerprint,
            "silent_crash_count": len(silent_crashes),
            "hint": (
                (f"{len(silent_crashes)} silent disappearance(s) match the Metal-cap-OOM "
                 f"fingerprint — " if silent_fingerprint else "")
                + f"profile/model `{blaming_profile}` needs ~{max_gb:.0f} GB Metal heap. "
                + f"Raise the cap: `sudo sysctl iogpu.wired_limit_mb={suggested_mb}`"
            ),
        })

    severity = SEV_OK
    for it in items:
        severity = _max_sev(severity, it["severity"])
    return {"severity": severity, "items": items, "limit_mb": limit_mb}


# ─── suggest_actions ─────────────────────────────────────────────────────

def suggest_actions(report: dict[str, Any]) -> list[dict]:
    """Walk a health_report() result and produce a prioritized remediation
    list. Each action is a dict:
      {
        kind:       short machine label ('restart_backend', ...)
        severity:   ok|warn|crit (carried from the finding)
        title:      one-line human summary
        command:    shell invocation the user could run
        auto_safe:  True → `mlx heal` (no flag) runs it non-interactively
        needs_sudo: True → requires root; `mlx heal --all` prompts
      }

    Order: backend_down first (production down is the top priority),
    then watchdog_absent (enable self-healing), then ghosts (stale state),
    then platform tuning (prevent future crashes), then informational
    crash-loop / pressure advisories. `mlx heal` runs auto_safe items in
    this order, so the fleet comes back up before we touch anything else.
    """
    actions: list[dict] = []

    # 1) Dead production backends → restart. Prefer the profile when we
    # have one (reproduces the full flag bundle); fall back to the alias
    # form `mlx serve <alias>` so ad-hoc backends that were clearly in
    # production use still self-heal.
    for it in report.get("backends", {}).get("items", []) or []:
        profile = it.get("profile") or ""
        alias = it.get("alias") or ""
        if not alias:
            continue
        if profile:
            cmd = f"mlx serve --profile {profile}"
            title = f"{alias} backend down — restart with profile `{profile}`"
        else:
            cmd = f"mlx serve {alias}"
            title = f"{alias} backend down — restart (no profile recorded)"
        actions.append({
            "kind": "restart_backend",
            "severity": it.get("severity", SEV_CRIT),
            "title": title,
            "command": cmd,
            "auto_safe": True,
            "needs_sudo": False,
            "context": {"alias": alias, "port": it.get("port"), "profile": profile},
        })

    # 2) Watchdog isn't running but we have recent crashes → start it.
    for it in report.get("watchdog", {}).get("items", []) or []:
        if it.get("kind") != "watchdog_absent":
            continue
        actions.append({
            "kind": "start_watchdog",
            "severity": it.get("severity", SEV_WARN),
            "title": (
                f"watchdog not running despite {it.get('crash_count', 0)} recent crash(es) "
                "— self-healing is off"
            ),
            "command": "mlx watchdog start",
            "auto_safe": True,
            "needs_sudo": False,
            "context": {},
        })

    # 3) Stale pidfiles and orphans → delegate to existing `mlx health fix`.
    ghosts = report.get("ghosts", {}).get("items", []) or []
    stale_n = sum(1 for it in ghosts if it.get("kind") == "stale_pidfile")
    orphan_n = sum(1 for it in ghosts
                    if it.get("kind") in ("orphan_mlx_process", "unknown_port_owner"))
    if stale_n:
        actions.append({
            "kind": "clean_stale_pidfiles",
            "severity": SEV_WARN,
            "title": f"{stale_n} stale pidfile(s)",
            "command": "mlx health fix --yes",
            "auto_safe": True,
            "needs_sudo": False,
            "context": {"count": stale_n},
        })
    if orphan_n:
        actions.append({
            "kind": "kill_orphans",
            "severity": SEV_WARN,
            "title": f"{orphan_n} untracked mlx process(es)",
            "command": "mlx health fix",
            "auto_safe": False,  # interactive — the user should SEE what gets killed
            "needs_sudo": False,
            "context": {"count": orphan_n},
        })

    # 4) Platform tuning — Metal wired cap advisory.
    for it in report.get("platform", {}).get("items", []) or []:
        if it.get("kind") not in ("metal_cap_default", "metal_cap_low"):
            continue
        actions.append({
            "kind": "raise_metal_cap",
            "severity": it.get("severity", SEV_WARN),
            "title": (
                f"Metal wired cap = {it.get('limit_mb', 0)} MB, profile "
                f"`{it.get('profile','')}` wants ~{it.get('profile_metal_gb', 0):.0f} GB"
                + (" — silent-OOM fingerprint matches"
                   if it.get("silent_crash_fingerprint") else "")
            ),
            "command": f"sudo sysctl iogpu.wired_limit_mb={it.get('suggested_mb', 112640)}",
            "auto_safe": False,   # requires sudo + survives reboot only via /etc/sysctl
            "needs_sudo": True,
            "context": {
                "current_mb": it.get("limit_mb"),
                "suggested_mb": it.get("suggested_mb"),
                "profile": it.get("profile"),
            },
        })

    # 5) Memory pressure advisory — don't auto-purge (disruptive to live
    # sessions), just surface the command.
    p = report.get("pressure", {}) or {}
    if p.get("severity") == SEV_CRIT:
        actions.append({
            "kind": "relieve_pressure",
            "severity": SEV_CRIT,
            "title": "memory pressure critical — consider freeing caches",
            "command": "mlx memory purge --dry",
            "auto_safe": False,
            "needs_sudo": False,
            "context": {"free_gb": p.get("free_gb"), "wired_gb": p.get("wired_gb")},
        })

    return actions


# ─── health_report ───────────────────────────────────────────────────────

def health_report(crash_window_s: float = 3600.0) -> dict[str, Any]:
    """Run every scanner and return the unified view.

    Side effect: invokes shutdown_log.detect_missing_shutdowns() first, so
    any server whose pid has vanished without a terminal event gets
    retroactively logged as `disappeared` with log-tail evidence before
    the scanners run. This is what moves silent native aborts out of the
    ghost list and into the crash list.
    """
    try:
        from mlxs.shutdown_log import detect_missing_shutdowns
        detect_missing_shutdowns()
    except Exception:
        pass  # never let telemetry crash the report

    ghosts = scan_ghosts()
    pressure = scan_pressure()
    crashes = scan_recent_crashes(window_s=crash_window_s)
    backends = scan_backends()
    watchdog = scan_watchdog_state(crashes)
    platform = scan_platform_tuning(backends, crashes)
    overall = _max_sev(
        ghosts["severity"], pressure["severity"], crashes["severity"],
        backends["severity"], watchdog["severity"], platform["severity"],
    )

    banner_bits: list[str] = []
    if backends["count"]:
        aliases = ", ".join(sorted({it.get("alias", "?") for it in backends["items"]}))
        banner_bits.append(f"{aliases} DOWN")
    if ghosts["count"]:
        banner_bits.append(f"{ghosts['count']} ghost")
    if pressure["alerts"]:
        banner_bits.append(pressure["alerts"][0])
    if crashes["count"]:
        latest = max(crashes["items"], key=lambda i: i["ts"])
        age = latest["age_s"]
        age_s = f"{age:.0f}s" if age < 60 else f"{age/60:.0f}m" if age < 3600 else f"{age/3600:.1f}h"
        banner_bits.append(f"{crashes['count']} crash ({age_s} ago)")
    if watchdog["items"]:
        banner_bits.append("no watchdog")
    for pi in platform.get("items", []) or []:
        kind = pi.get("kind", "")
        if kind == "metal_cap_default":
            banner_bits.append("Metal cap default (silent-OOM risk)"
                               if pi.get("silent_crash_fingerprint")
                               else "Metal cap default")
        elif kind == "metal_cap_low":
            banner_bits.append(f"Metal cap low ({pi.get('limit_mb', 0)} MB)")

    report: dict[str, Any] = {
        "severity": overall,
        "ts": time.time(),
        "ghosts": ghosts,
        "pressure": pressure,
        "crashes": crashes,
        "backends": backends,
        "watchdog": watchdog,
        "platform": platform,
        "banner": " · ".join(banner_bits) if banner_bits else "ok",
    }
    report["actions"] = suggest_actions(report)
    return report


def append_health_event(rec: dict) -> None:
    """Write a single row to ~/.mlx/logs/health.jsonl. Used by the guardian
    and by `mlx health fix` so actions taken are auditable."""
    try:
        HEALTH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with HEALTH_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **rec}, default=str) + "\n")
    except OSError:
        pass
