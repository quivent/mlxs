"""Shared shutdown-reason log.

Writers:
  - Server (mlxs.server.serve): start marker, signal handlers, atexit, excepthook.
  - CLI (mlxs.cli): `requested` markers when `mlx stop` / `mlx server restart`
    initiate the signal that will kill the server.

Reader:
  - `mlx shutdowns` command and the macOS menubar (direct JSONL read).

Format: one JSON object per line at ~/.mlx/logs/shutdown.jsonl. Events are
append-only; correlation is by `port` (stable across the lifetime of a
serve process) and, within that, monotonic `ts`.

Event kinds:
  started   — server finished loading, about to accept requests
  requested — someone asked the process to die, with a named reason
  signal    — signal handler fired (SIGTERM/SIGINT/…) with uptime
  exited    — atexit ran (normal Python exit path)
  crash     — uncaught exception reached sys.excepthook
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import time
from pathlib import Path

LOG_PATH = Path(os.path.expanduser("~/.mlx/logs/shutdown.jsonl"))


def _write(rec: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def record_start(port: int, pid: int, model: str, alias: str = "",
                 log_path: str = "", profile: str = "") -> None:
    """Mark a server as up.

    `log_path` (optional) points at the stderr-tee file so ghost
    detection can scrape evidence directly. `profile` (optional) records
    which `mlx serve --profile <name>` this was launched under — the
    watchdog reads it to know how to restart a crashed server with the
    same configuration.
    """
    _write({
        "ts": time.time(),
        "event": "started",
        "port": int(port),
        "pid": int(pid),
        "model": model,
        "alias": alias,
        "log_path": log_path,
        "profile": profile,
    })


def record_request(port: int, pid: int, reason: str, signal_name: str = "SIGTERM") -> None:
    """CLI-side: announce intent to kill a server before sending the signal."""
    _write({
        "ts": time.time(),
        "event": "requested",
        "port": int(port) if port is not None else None,
        "pid": int(pid) if pid is not None else None,
        "reason": reason,
        "signal": signal_name,
    })


def install_hooks(port: int, pid: int, model: str, alias: str = "") -> None:
    """Arm signal/atexit/excepthook so the server records why it died.

    Idempotent enough: calling twice will double-log, so only call once per
    process (from serve.main() after argv is resolved).
    """
    start_t = time.time()
    state = {"signal": None, "crashed": False}

    def _on_signal(signum, _frame):
        name = signal.Signals(signum).name if signum in signal.Signals.__members__.values() else str(signum)
        state["signal"] = name
        _write({
            "ts": time.time(),
            "event": "signal",
            "port": int(port),
            "pid": int(pid),
            "signal": name,
            "uptime_s": round(time.time() - start_t, 3),
        })
        # Restore default disposition + re-send so the process actually dies,
        # and atexit still fires for SIGINT (Python converts to KeyboardInterrupt).
        try:
            signal.signal(signum, signal.SIG_DFL)
        except (OSError, ValueError):
            pass
        os.kill(os.getpid(), signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            # Some signals aren't settable in threaded contexts — harmless to skip.
            pass

    def _on_atexit():
        _write({
            "ts": time.time(),
            "event": "exited",
            "port": int(port),
            "pid": int(pid),
            "via": state["signal"] or ("crash" if state["crashed"] else "normal"),
            "uptime_s": round(time.time() - start_t, 3),
        })

    atexit.register(_on_atexit)

    prev_hook = sys.excepthook

    def _on_exc(exc_type, exc, tb):
        state["crashed"] = True
        _write({
            "ts": time.time(),
            "event": "crash",
            "port": int(port),
            "pid": int(pid),
            "exc_type": getattr(exc_type, "__name__", str(exc_type)),
            "exc_msg": str(exc)[:500],
            "uptime_s": round(time.time() - start_t, 3),
        })
        return prev_hook(exc_type, exc, tb)

    sys.excepthook = _on_exc


def recent(port: int | None = None, limit: int = 50) -> list[dict]:
    """Return the most-recent events, optionally filtered to one port."""
    if not LOG_PATH.exists():
        return []
    events: list[dict] = []
    try:
        with LOG_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if port is not None and rec.get("port") != port:
                    continue
                events.append(rec)
    except OSError:
        return []
    if limit > 0:
        return events[-limit:]
    return events


def last_shutdown_per_port(limit_ports: int = 8) -> list[dict]:
    """Collapse the log to the most-recent shutdown-relevant event per port.

    A "shutdown-relevant" event is one of: requested, signal, exited, crash,
    disappeared. The menubar and `mlx shutdowns` summary both use this view.
    """
    SHUTDOWN_EVENTS = {"requested", "signal", "exited", "crash", "disappeared"}
    by_port: dict[int, dict] = {}
    for ev in recent(limit=0):
        if ev.get("event") not in SHUTDOWN_EVENTS:
            continue
        port = ev.get("port")
        if port is None:
            continue
        # Keep the latest row per port; "exited" outranks "signal" outranks
        # "requested" at the same timestamp (unlikely but possible).
        prev = by_port.get(port)
        if prev is None or ev["ts"] >= prev["ts"]:
            by_port[port] = ev
    ordered = sorted(by_port.values(), key=lambda r: r["ts"], reverse=True)
    return ordered[:limit_ports] if limit_ports > 0 else ordered


def detect_missing_shutdowns() -> list[dict]:
    """Find servers with a `started` event whose pid is gone and no terminal
    row followed. Emit a synthetic `disappeared` row for each — exactly once
    per port+pid+started_ts triple, so repeated calls are idempotent.

    This is the seam that catches the crashes that bypass Python's signal
    handler and excepthook: native aborts (Metal OOM), SIGKILL from the
    OOM killer, and power events. The log-tail evidence, when we have a
    recorded log_path, gives post-hoc insight into why.

    Returns the list of newly-emitted disappeared rows (empty on steady state).
    """
    import os as _os

    terminal = {"exited", "signal", "crash", "disappeared"}
    events = recent(limit=0)

    # Index every started event by a unique key; collect latest terminal ts
    # per port. The uniqueness key is (port, pid, ts_started), so back-to-back
    # sessions on the same port each get their own disappearance check.
    starteds: list[dict] = []
    terminal_rows: list[dict] = []
    for ev in events:
        if ev.get("event") == "started":
            starteds.append(ev)
        elif ev.get("event") in terminal:
            terminal_rows.append(ev)

    # For each started, is there a terminal row whose ts >= started_ts and
    # port matches? Idempotency: a prior `disappeared` row itself is in
    # terminal_rows, so once emitted it won't be re-emitted.
    new_rows: list[dict] = []
    for st in starteds:
        try:
            port = int(st.get("port"))
            pid = int(st.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        start_ts = float(st.get("ts") or 0.0)
        has_terminal = any(
            t.get("port") == port and float(t.get("ts") or 0.0) >= start_ts
            for t in terminal_rows
        )
        if has_terminal:
            continue
        # Pid still alive → the server is genuinely still running (happy path).
        if pid > 0:
            try:
                _os.kill(pid, 0)
                continue  # alive
            except (ProcessLookupError, PermissionError):
                # ProcessLookupError = gone. PermissionError = alive but not ours
                # — treat as alive since we can't prove the opposite.
                import sys as _sys
                if isinstance(_sys.exc_info()[1], PermissionError):
                    continue
            except OSError:
                continue

        # Log-tail evidence, if we know where to look.
        log_path = st.get("log_path") or ""
        diagnostic = None
        evidence_tail = ""
        if log_path:
            try:
                from pathlib import Path as _Path
                p = _Path(log_path)
                if p.exists():
                    from mlxs.health import _tail_bytes, _classify_tail  # lazy to avoid cycles
                    evidence_tail = _tail_bytes(p, 4096)
                    diagnostic = _classify_tail(evidence_tail)
            except (ImportError, OSError):
                pass

        # Kernel-side evidence: ask macOS's unified log what *it* saw
        # happen to this pid. This is where SIGKILL-from-OS leaves a
        # trace even when stderr was empty. Bounded time (~8s timeout)
        # and best-effort — failures leave kernel_evidence empty.
        kernel_evidence: dict = {}
        system_evidence: dict = {}
        try:
            from mlxs.crash_diag import correlate_kernel_log, correlate_system_log
            kernel_evidence = correlate_kernel_log(pid, start_ts, window_s=120)
            # Fallback: when the pid-filtered pass finds nothing, ask the
            # whole log for Metal/GPU/pressure complaints in the window.
            # The common silent-Metal-OOM case leaves no pid-attributed
            # row but does fingerprint system-wide.
            if not kernel_evidence.get("summary"):
                system_evidence = correlate_system_log(window_s=120)
        except Exception:
            kernel_evidence = {}
            system_evidence = {}

        # Promote kernel summary into the top-level diagnostic when we
        # have nothing better — it's often the only honest answer.
        if not diagnostic and kernel_evidence.get("summary"):
            diagnostic = kernel_evidence["summary"]
        if not diagnostic and system_evidence.get("summary"):
            diagnostic = system_evidence["summary"]

        # Pre-mortem: the last handful of heartbeat samples taken BEFORE
        # we detected the disappearance. This is what "full diagnosis"
        # means for a silent death — we can see whether /health was
        # already slowing down, whether RSS/Metal was spiking, whether
        # pressure was climbing, in the minute before the process
        # stopped responding. Empty list when the heartbeat daemon wasn't
        # running during the death window.
        premortem: list[dict] = []
        try:
            from mlxs.heartbeat import read_recent as _hb_recent, PREMORTEM_SAMPLES
            premortem = _hb_recent(n=PREMORTEM_SAMPLES, before_ts=time.time())
        except Exception:
            premortem = []

        rec = {
            "ts": time.time(),
            "event": "disappeared",
            "port": port,
            "pid": pid,
            "alias": st.get("alias") or "",
            "model": st.get("model") or "",
            "started_at": start_ts,
            "age_s": round(time.time() - start_ts, 1),
            "log_path": log_path,
            "diagnostic": diagnostic,
            "evidence_tail": evidence_tail[-2048:] if evidence_tail else "",
            "kernel_evidence": kernel_evidence,
            "system_evidence": system_evidence,
            "premortem": premortem,
        }
        _write(rec)
        new_rows.append(rec)
        # Add the just-written row to terminal_rows in memory so if the
        # loop sees another started event on the same port later in this
        # call, we don't double-log.
        terminal_rows.append(rec)
        # Fire a macOS notification with the diagnosis. Best-effort —
        # the notify module dedupes by (port, pid, started_at) so
        # overlapping scans don't spam, and an absent osascript (e.g.
        # headless CI) is silently swallowed.
        try:
            from mlxs.notify import notify_disappearance
            notify_disappearance(rec)
        except Exception:
            pass

    return new_rows
