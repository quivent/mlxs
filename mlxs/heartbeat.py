"""Continuous pre-mortem heartbeat for mlx serve processes.

The missing piece every silent death left us wanting: a record of what
the server looked like in the seconds leading up to its disappearance.

A heartbeat sampler runs alongside the server (spawned by the watchdog,
or standalone via `mlx heartbeat start`) and appends one JSON line per
sample to `~/.mlx/logs/heartbeat.jsonl`. Each line captures:

  * wall-clock ts
  * port / pid / alias (joined from the most-recent `started` event)
  * ps RSS for every tracked mlx pid
  * vm_stat-derived wired/free/pressure (system-wide)
  * iogpu wired cap (so we can see retroactively "cap was still 0 when
    it died")
  * per-server /health reachability — the early warning we were blind
    to before: an unreachable /health for >N consecutive samples is
    usually death approaching
  * per-server /v1/cache/status when available — KV growth trajectory

The file is trimmed to MAX_LINES on every write so it never grows
unboundedly. That gives us a rolling ~hour at 5s cadence (~720 lines)
for free.

Two callers use this:

  1. `mlx heartbeat start` — standalone daemon mode. Writes until
     stopped. Useful when the user wants to tail it manually or keep
     a constant log running without the full watchdog.
  2. `shutdown_log.detect_missing_shutdowns` — reads the last N samples
     before the disappearance timestamp and attaches them to the
     `disappeared` record as `premortem`. That's the post-hoc forensic
     picture the user asked for: when Llama dies, we know exactly what
     was happening in the last ~minute before it went quiet.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


LOG_DIR = Path.home() / ".mlx" / "logs"
HEARTBEAT_LOG = LOG_DIR / "heartbeat.jsonl"
PIDFILE = Path.home() / ".mlx" / "heartbeat.pid"

# ~hour of data at 5s cadence. Dropped lines are the oldest — a ring
# buffer by eager trim, not a literal ring. Simpler than mmap + offsets.
MAX_LINES = 720

DEFAULT_INTERVAL_S = 5.0

# How many of the most-recent samples to attach as pre-mortem when a
# disappearance is detected. 12 samples at 5s = last minute of life.
PREMORTEM_SAMPLES = 12


# ─── sampler ─────────────────────────────────────────────────────────────

def _ps_rss_kb(pid: int) -> int | None:
    """RSS in KB for `pid`, or None if gone."""
    if pid <= 0:
        return None
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return int(out) if out else None
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def _iogpu_limit_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
        return int(out)
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired, ValueError):
        return None


def _vm_snapshot() -> dict[str, Any]:
    """Light vm_stat capture — only the fields we need at sample rate."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return {}
    rec: dict[str, int] = {}
    page_size = 16384
    for line in out.splitlines():
        m = re.match(r"([^:]+):\s+(\d+)", line.strip())
        if not m:
            if "page size of" in line:
                pm = re.search(r"(\d+)", line)
                if pm:
                    page_size = int(pm.group(1))
            continue
        rec[m.group(1).strip().lower().replace(" ", "_")] = int(m.group(2))

    def gb(key: str) -> float:
        return round(rec.get(key, 0) * page_size / 1e9, 2)

    free = (gb("pages_free") + gb("pages_speculative")
            + gb("pages_purgeable") + gb("pages_inactive"))
    return {
        "free_gb": round(free, 2),
        "wired_gb": gb("pages_wired_down"),
        "active_gb": gb("pages_active"),
        "compressed_gb": gb("pages_occupied_by_compressor"),
        "file_cache_gb": gb("file-backed_pages"),
        "anon_gb": gb("anonymous_pages"),
    }


def _pressure_pct() -> float | None:
    try:
        out = subprocess.check_output(
            ["memory_pressure", "-Q"], text=True,
            stderr=subprocess.DEVNULL, timeout=3,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"free percentage:\s*(\d+)%", out)
    return 100.0 - float(m.group(1)) if m else None


def _probe_health(port: int) -> dict[str, Any]:
    """Tiny /health + /v1/cache/status probe. Returns
    {health_ok, health_ms, cache_tokens} — cache_tokens is None on
    pre-eviction-patch servers or any error.
    """
    import urllib.error as _ue
    import urllib.request as _ur
    out: dict[str, Any] = {"health_ok": False, "health_ms": None, "cache_tokens": None}
    t0 = time.time()
    try:
        with _ur.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
            _ = r.read()
            out["health_ok"] = True
            out["health_ms"] = int((time.time() - t0) * 1000)
    except (_ue.URLError, OSError, TimeoutError):
        return out
    try:
        with _ur.urlopen(f"http://127.0.0.1:{port}/v1/cache/status", timeout=1.0) as r:
            body = json.loads(r.read())
            if isinstance(body, dict):
                out["cache_tokens"] = body.get("tokens") or body.get("total_tokens")
    except (_ue.URLError, OSError, TimeoutError, ValueError):
        pass
    return out


def _servers_from_started_events() -> list[dict]:
    """Produce (port, pid, alias, model) tuples for every `started`
    event whose pid is still alive. We sample live data for these only —
    dead pids are the domain of shutdown.jsonl, not heartbeat.
    """
    try:
        from mlxs.shutdown_log import recent as _recent
    except ImportError:
        return []
    latest: dict[int, dict] = {}
    for ev in _recent(limit=0):
        if ev.get("event") != "started":
            continue
        try:
            port = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        prev = latest.get(port)
        if prev is None or float(ev.get("ts") or 0.0) >= float(prev.get("ts") or 0.0):
            latest[port] = ev

    out: list[dict] = []
    for port, ev in latest.items():
        try:
            pid = int(ev.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0:
            continue
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError, OSError):
            continue
        out.append({
            "port": port,
            "pid": pid,
            "alias": (ev.get("alias") or "").strip(),
            "model": ev.get("model") or "",
        })
    return out


def sample_once() -> dict[str, Any]:
    """One heartbeat record. No side effects — just measurement."""
    vm = _vm_snapshot()
    rec: dict[str, Any] = {
        "ts": time.time(),
        "iogpu_limit_mb": _iogpu_limit_mb(),
        "pressure_pct": _pressure_pct(),
        **vm,
        "servers": [],
    }
    for s in _servers_from_started_events():
        rss_kb = _ps_rss_kb(s["pid"])
        probe = _probe_health(s["port"])
        rec["servers"].append({
            "port":   s["port"],
            "pid":    s["pid"],
            "alias":  s["alias"],
            "rss_gb": round((rss_kb or 0) / 1024 / 1024, 2) if rss_kb else None,
            **probe,
        })
    return rec


def _append_and_trim(rec: dict) -> None:
    HEARTBEAT_LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        with HEARTBEAT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        return
    # Trim to MAX_LINES on every ~100th write (cheap amortization).
    if rec.get("ts", 0) and int(rec["ts"] * 10) % 100 == 0:
        _trim_log()


def _trim_log() -> None:
    """Keep only the last MAX_LINES lines. Best-effort; silent on error."""
    try:
        lines = HEARTBEAT_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    if len(lines) <= MAX_LINES:
        return
    keep = lines[-MAX_LINES:]
    try:
        HEARTBEAT_LOG.write_text("\n".join(keep) + "\n", encoding="utf-8")
    except OSError:
        pass


def read_recent(n: int = PREMORTEM_SAMPLES,
                before_ts: float | None = None) -> list[dict]:
    """Return the last `n` samples, optionally only those before `before_ts`.

    Used by shutdown_log.detect_missing_shutdowns to build the pre-mortem:
    "these are the heartbeats leading up to the moment we noticed the pid
    was gone". `before_ts` filters to samples strictly older than the
    detection time so we don't include heartbeats taken AFTER death.
    """
    if not HEARTBEAT_LOG.exists():
        return []
    try:
        lines = HEARTBEAT_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict] = []
    for line in reversed(lines):
        if len(out) >= n:
            break
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if before_ts is not None and float(rec.get("ts") or 0.0) > before_ts:
            continue
        out.append(rec)
    out.reverse()
    return out


# ─── daemon ──────────────────────────────────────────────────────────────

def running_pid() -> int | None:
    if not PIDFILE.exists():
        return None
    try:
        pid = int(PIDFILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError, ProcessLookupError):
        return None


def run_daemon(interval_s: float = DEFAULT_INTERVAL_S) -> int:
    """Main loop. Writes pidfile, samples at `interval_s`, exits cleanly on
    SIGTERM/SIGINT.
    """
    PIDFILE.parent.mkdir(parents=True, exist_ok=True)
    # Second instance check.
    if PIDFILE.exists():
        try:
            other = int(PIDFILE.read_text().strip())
            if other != os.getpid():
                os.kill(other, 0)  # raises if dead
                print(f"[heartbeat] already running (pid {other})", file=sys.stderr)
                return 2
        except (OSError, ValueError, ProcessLookupError):
            pass
    PIDFILE.write_text(f"{os.getpid()}\n")

    stopping = {"flag": False}
    def _on_term(signum, _frame):
        stopping["flag"] = True
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    try:
        from mlxs.cell import emit_beat as _cell_beat
    except Exception:  # noqa: BLE001
        _cell_beat = lambda *_a, **_k: None  # type: ignore[assignment]
    _cell_beat("heartbeat-sampler", event="start", interval_s=interval_s)
    try:
        while not stopping["flag"]:
            try:
                rec = sample_once()
                _append_and_trim(rec)
                _cell_beat("heartbeat-sampler",
                           pressure=rec.get("pressure_pct"),
                           rss_kb=rec.get("rss_kb"))
            except Exception as e:
                # Don't let a bad sample kill the daemon; record the
                # failure inline so we can see it in the tail.
                _append_and_trim({"ts": time.time(), "error": str(e)[:200]})
                _cell_beat("heartbeat-sampler", error=str(e)[:120])
            # Sleep in small slices for fast SIGTERM response.
            slept = 0.0
            while slept < interval_s and not stopping["flag"]:
                time.sleep(0.25)
                slept += 0.25
    finally:
        try:
            if PIDFILE.exists() and PIDFILE.read_text().strip() == str(os.getpid()):
                PIDFILE.unlink()
        except OSError:
            pass
    return 0
