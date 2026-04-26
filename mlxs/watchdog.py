"""Self-healing watchdog for mlx serve processes.

Polls `shutdown_log.detect_missing_shutdowns()` every few seconds. When a
new `disappeared` event surfaces (a tracked server's pid is gone without
a terminal event), the watchdog:

  1. Identifies the alias that died and the profile it was launched with
     (recorded on the `started` event).
  2. Checks its crash-loop counter for that alias. If under the limit
     (3 restarts in 300 s by default), launches `mlx serve --profile <name>`
     detached. Otherwise quarantines the alias and logs a CRIT row.
  3. Appends every decision — RESTART / SKIP / QUARANTINE / ERROR — to
     ~/.mlx/logs/watchdog.jsonl so `mlx watchdog tail` tells the full
     story of what the daemon saw and did.

The daemon is a plain Python loop managed via pidfile, not launchd. Start
it with `mlx watchdog start`; stop with `mlx watchdog stop`. Safe to run
in parallel with the menubar and other tools — it never touches a server
that already has a terminal event logged.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from mlxs.shutdown_log import detect_missing_shutdowns, recent as _recent_events


LOG_DIR = Path.home() / ".mlx" / "logs"
WATCHDOG_LOG = LOG_DIR / "watchdog.jsonl"
PIDFILE = Path.home() / ".mlx" / "watchdog.pid"

# Restart governance.
MAX_RESTARTS_PER_ALIAS = 3
RESTART_WINDOW_S = 300.0          # rolling window for crash-loop detection
QUARANTINE_COOLDOWN_S = 1800.0    # 30 min lockout after tripping the limit


def _write_event(rec: dict) -> None:
    try:
        WATCHDOG_LOG.parent.mkdir(parents=True, exist_ok=True)
        with WATCHDOG_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **rec}, default=str) + "\n")
    except OSError:
        pass


def _lookup_last_profile(alias: str, port: int | None = None) -> str | None:
    """Scan shutdown.jsonl backward for the most-recent `started` event
    that named this alias (or port) and has a non-empty `profile`. Returns
    None when the server was launched ad-hoc (no profile)."""
    for ev in reversed(_recent_events(limit=0)):
        if ev.get("event") != "started":
            continue
        ok_alias = alias and ev.get("alias") == alias
        ok_port = port is not None and ev.get("port") == port
        if not (ok_alias or ok_port):
            continue
        prof = (ev.get("profile") or "").strip()
        if prof:
            return prof
    return None


def _mlx_bin() -> str:
    """Prefer /opt/homebrew/bin/mlxs (the installed shim) so the spawned
    server reads the same Python package the daemon reads from."""
    for path in ("/opt/homebrew/bin/mlxs", "/usr/local/bin/mlxs"):
        if os.access(path, os.X_OK):
            return path
    # Fallback: invoke via python -m mlxs
    return ""


def _restart(alias: str, profile: str | None) -> tuple[bool, str]:
    """Spawn a replacement server detached. Prefer `mlx serve --profile`
    when we recorded one, otherwise fall back to `mlx serve <alias>` so
    preset launches (llama, qwen, etc.) still self-heal even when the
    original launcher didn't pass through our profile env hook.

    Returns (ok, detail). setsid detaches so stopping the watchdog
    doesn't drop the child."""
    mlx = _mlx_bin()
    base = [mlx] if mlx else [sys.executable, "-m", "mlxs"]
    if profile:
        cmd = base + ["serve", "--profile", profile]
    else:
        cmd = base + ["serve", alias]
    try:
        log_path = LOG_DIR / f"serve-{alias}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as lf:
            subprocess.Popen(
                cmd,
                stdout=lf, stderr=lf,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env={**os.environ, "_MLX_WATCHDOG_RESTART": "1"},
            )
        return True, f"spawned {' '.join(cmd)}"
    except OSError as e:
        return False, f"spawn failed: {e}"


# Back-compat alias — some tests / call-sites reference the old name.
_restart_via_profile = _restart


class RestartBudget:
    """Per-alias rolling window of restart timestamps.

    alias → deque of ts values within the last RESTART_WINDOW_S. When the
    deque reaches MAX_RESTARTS_PER_ALIAS, the alias is quarantined for
    QUARANTINE_COOLDOWN_S. Quarantine times out automatically when the
    oldest entry ages out.
    """
    def __init__(self) -> None:
        self._history: dict[str, deque[float]] = {}
        self._quarantine_until: dict[str, float] = {}

    def _trim(self, alias: str, now: float) -> None:
        dq = self._history.get(alias)
        if not dq:
            return
        cutoff = now - RESTART_WINDOW_S
        while dq and dq[0] < cutoff:
            dq.popleft()

    def can_restart(self, alias: str, now: float | None = None) -> tuple[bool, str]:
        now = now if now is not None else time.time()
        q_until = self._quarantine_until.get(alias, 0.0)
        if now < q_until:
            return False, f"quarantined for {q_until - now:.0f}s more"
        self._trim(alias, now)
        dq = self._history.get(alias)
        if dq and len(dq) >= MAX_RESTARTS_PER_ALIAS:
            self._quarantine_until[alias] = now + QUARANTINE_COOLDOWN_S
            return False, (
                f"crash-loop: {len(dq)} restarts within {RESTART_WINDOW_S:.0f}s — "
                f"quarantining for {QUARANTINE_COOLDOWN_S:.0f}s"
            )
        return True, "under budget"

    def record(self, alias: str, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        self._history.setdefault(alias, deque()).append(now)


def poll_once(budget: RestartBudget, seen_keys: set[tuple[int, int, float]],
              restart_enabled: bool = True) -> list[dict]:
    """One cycle: seal silent deaths, decide on each new disappeared event.

    seen_keys de-dupes across poll ticks so we don't react to the same
    `disappeared` row twice (detect_missing_shutdowns is idempotent at
    the write level, but reading all events each tick means we'd see the
    same row repeatedly until it scrolls off the log).
    """
    detect_missing_shutdowns()  # side-effect: new disappeared rows in shutdown.jsonl

    actions: list[dict] = []
    for ev in _recent_events(limit=0):
        if ev.get("event") != "disappeared":
            continue
        try:
            port = int(ev.get("port"))
            pid = int(ev.get("pid") or 0)
            started_at = float(ev.get("started_at") or 0.0)
        except (TypeError, ValueError):
            continue
        key = (port, pid, started_at)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        alias = (ev.get("alias") or "").strip()
        if not alias:
            _write_event({
                "action": "SKIP", "reason": "no alias recorded",
                "port": port, "pid": pid,
            })
            actions.append({"action": "SKIP", "alias": "", "port": port})
            continue

        profile = _lookup_last_profile(alias, port)
        # No profile recorded is OK: we fall back to `mlx serve <alias>`.
        # The alias itself is required — without it we don't know what to spawn.
        if not restart_enabled:
            _write_event({
                "action": "OBSERVE", "alias": alias, "profile": profile,
                "port": port, "reason": "restart disabled",
            })
            actions.append({"action": "OBSERVE", "alias": alias})
            continue

        ok, reason = budget.can_restart(alias)
        if not ok:
            _write_event({
                "action": "QUARANTINE", "alias": alias, "profile": profile,
                "port": port, "reason": reason,
            })
            actions.append({"action": "QUARANTINE", "alias": alias, "reason": reason})
            continue

        spawned, detail = _restart(alias, profile)
        budget.record(alias)
        _write_event({
            "action": "RESTART" if spawned else "ERROR",
            "alias": alias, "profile": profile,
            "port": port, "detail": detail,
            "diagnostic": ev.get("diagnostic"),
            "kernel_summary": (ev.get("kernel_evidence") or {}).get("summary"),
        })
        actions.append({
            "action": "RESTART" if spawned else "ERROR",
            "alias": alias, "profile": profile, "detail": detail,
        })
    return actions


def run_daemon(interval_s: float = 5.0, restart_enabled: bool = True) -> int:
    """Main loop. Writes pidfile, polls, handles SIGTERM cleanly."""
    PIDFILE.parent.mkdir(parents=True, exist_ok=True)
    # Reject a second instance.
    if PIDFILE.exists():
        try:
            other = int(PIDFILE.read_text().strip())
            if other != os.getpid():
                os.kill(other, 0)  # raises if dead
                print(f"[watchdog] already running (pid {other})", file=sys.stderr)
                return 2
        except (OSError, ValueError, ProcessLookupError):
            pass
    PIDFILE.write_text(f"{os.getpid()}\n")
    _write_event({"action": "START", "pid": os.getpid(),
                   "interval_s": interval_s, "restart_enabled": restart_enabled})

    stopping = {"flag": False}
    def _on_term(signum, _frame):
        stopping["flag"] = True
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    budget = RestartBudget()
    seen: set[tuple[int, int, float]] = set()

    # Seed `seen` only with historic disappearances whose port has since
    # come back up (listener present) OR that have been superseded by a
    # newer `started` event. Disappearances whose port is STILL vacant
    # are fresh wounds — the whole point of starting the watchdog is to
    # heal them, so they must NOT be pre-marked as seen.
    try:
        from mlxs.cli import _port_listening
    except Exception:
        _port_listening = lambda _p: False  # noqa: E731
    events = _recent_events(limit=0)
    latest_started_ts_per_port: dict[int, float] = {}
    for ev in events:
        if ev.get("event") == "started":
            try:
                p = int(ev.get("port"))
                t = float(ev.get("ts") or 0.0)
                if t > latest_started_ts_per_port.get(p, 0.0):
                    latest_started_ts_per_port[p] = t
            except (TypeError, ValueError):
                continue
    for ev in events:
        if ev.get("event") != "disappeared":
            continue
        try:
            port = int(ev.get("port"))
            pid = int(ev.get("pid") or 0)
            started_at = float(ev.get("started_at") or 0.0)
        except (TypeError, ValueError):
            continue
        superseded = latest_started_ts_per_port.get(port, 0.0) > float(ev.get("ts") or 0.0)
        if superseded or _port_listening(port):
            seen.add((port, pid, started_at))
        else:
            _write_event({
                "action": "OBSERVE",
                "reason": "fresh disappearance discovered at watchdog startup",
                "alias": ev.get("alias"), "port": port, "pid": pid,
                "started_at": started_at,
            })

    try:
        from mlxs.cell import emit_beat as _cell_beat
    except Exception:  # noqa: BLE001 — keep watchdog robust against import drift
        _cell_beat = lambda *_a, **_k: None  # type: ignore[assignment]
    _cell_beat("watchdog", event="start", interval_s=interval_s)
    try:
        while not stopping["flag"]:
            try:
                poll_once(budget, seen, restart_enabled=restart_enabled)
            except Exception as e:
                _write_event({"action": "ERROR", "reason": f"poll raised: {e}"})
            _cell_beat("watchdog", restarts=budget.total_restarts
                        if hasattr(budget, "total_restarts") else None)
            # Sleep in small slices so SIGTERM is responsive.
            slept = 0.0
            while slept < interval_s and not stopping["flag"]:
                time.sleep(0.25)
                slept += 0.25
    finally:
        _write_event({"action": "STOP", "pid": os.getpid()})
        try:
            if PIDFILE.exists() and PIDFILE.read_text().strip() == str(os.getpid()):
                PIDFILE.unlink()
        except OSError:
            pass
    return 0


def running_pid() -> int | None:
    """Return pidfile pid if it points at a live process, else None."""
    if not PIDFILE.exists():
        return None
    try:
        pid = int(PIDFILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError, ProcessLookupError):
        return None


def recent_events(n: int = 30) -> list[dict]:
    if not WATCHDOG_LOG.exists():
        return []
    try:
        lines = WATCHDOG_LOG.read_text().splitlines()
    except OSError:
        return []
    out: list[dict] = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
