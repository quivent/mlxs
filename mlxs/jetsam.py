"""jetsam — work WITH macOS's jetsam, not against it.

Jetsam is the OS subsystem that watches memory pressure and, at
escalating stages, asks/forces processes to shed memory. Without
cooperation, mlxs gets SIGSTOP'd or SIGKILL'd unexpectedly. With
cooperation, mlxs voluntarily reduces its own footprint *before*
jetsam acts — turning "ship sinks" into "captain throws ballast."

Stages keyed off `kern.memorystatus_level` (0-100; lower = more pressure):

  NORMAL   level > 70   nothing to do
  WARN     30 < level   surface the pressure; emit a cytokine signal
  URGENT   15 < level   evict the LRU KV cache via /v1/cache/evict
  CRITICAL level <= 15  graceful SIGTERM the largest mlx server

This is a Cell, so it joins the mesh and shows up in `mlx cells` and
`mlx surface`. Start it with `mlx jetsam start` (or `mlx body start`
will include it once we wire it).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from mlxs.cell import Cell, emit_signal, emit_beat


PRESSURE_LOG = Path.home() / ".mlx" / "logs" / "jetsam.jsonl"

# Thresholds — slightly conservative vs. Apple's so we act before they do.
_THRESHOLD_WARN = 70
_THRESHOLD_URGENT = 30
_THRESHOLD_CRITICAL = 15

# Cooldown between same-level actions (don't thrash)
_ACTION_COOLDOWN_S = 30.0


# ─── Pressure source ──────────────────────────────────────────────────────

def memorystatus_level() -> int | None:
    """macOS jetsam pressure level (0-100). Returns None on non-Darwin
    or if sysctl fails."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_level"],
            text=True, stderr=subprocess.DEVNULL).strip()
        return int(out)
    except (subprocess.CalledProcessError, ValueError, OSError):
        return None


def memory_pressure_summary() -> dict[str, Any]:
    """Best-effort snapshot — level + macOS' own classification."""
    level = memorystatus_level()
    out: dict[str, Any] = {"level": level}
    try:
        # `memory_pressure` is the macOS CLI; -Q prints quick state
        r = subprocess.run(["memory_pressure", "-Q"],
                            capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            for line in (r.stdout or "").splitlines():
                line = line.strip()
                if line.startswith("System-wide memory free percentage:"):
                    try:
                        out["free_pct"] = int(line.split(":")[-1].strip().rstrip("%"))
                    except ValueError:
                        pass
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        pass
    return out


def classify(level: int | None) -> str:
    if level is None:
        return "unknown"
    if level > _THRESHOLD_WARN:
        return "normal"
    if level > _THRESHOLD_URGENT:
        return "warn"
    if level > _THRESHOLD_CRITICAL:
        return "urgent"
    return "critical"


# ─── Actions ──────────────────────────────────────────────────────────────

def _log_event(record: dict) -> None:
    PRESSURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), **record}
    try:
        with PRESSURE_LOG.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


def _largest_mlx_server() -> dict | None:
    """Return the mlx serve process with the largest RSS (the most expensive
    cargo to throw overboard)."""
    try:
        from mlxs.cli import _find_servers, _rss_gb
    except Exception:
        return None
    try:
        servers = _find_servers()
    except Exception:
        return None
    if not servers:
        return None
    by_size: list[tuple[float, dict]] = []
    for s in servers:
        try:
            pid = int(s.get("pid", 0))
        except (TypeError, ValueError):
            continue
        if not pid:
            continue
        try:
            rss = _rss_gb(pid)
        except Exception:
            rss = 0.0
        by_size.append((rss, s))
    if not by_size:
        return None
    by_size.sort(reverse=True)
    return by_size[0][1]


def evict_kv(port: int, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Ask the server to evict its LRU KV cache. Reduces RSS without
    killing the model — ballast over the side."""
    url = f"http://127.0.0.1:{port}/v1/cache/evict"
    try:
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return (200 <= resp.status < 300,
                    f"http {resp.status}")
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def graceful_sacrifice(srv: dict) -> tuple[bool, str]:
    """SIGTERM the server. Lets the process flush state cleanly. Better
    than letting jetsam SIGKILL it cold."""
    try:
        pid = int(srv.get("pid", 0))
    except (TypeError, ValueError):
        return False, "no pid"
    if not pid:
        return False, "no pid"
    try:
        os.kill(pid, signal.SIGTERM)
        return True, f"SIGTERM sent to pid {pid}"
    except (OSError, ProcessLookupError) as e:
        return False, f"kill failed: {e}"


# ─── Watcher cell ─────────────────────────────────────────────────────────

class PressureWatcher(Cell):
    name = "jetsam-watch"
    heartbeat_interval = 5.0
    apoptosis_after_failures = 5

    def __init__(self) -> None:
        super().__init__()
        self._last_state = "normal"
        self._last_action_at: dict[str, float] = {}

    def heal_self(self) -> bool:
        # On non-Darwin or if sysctl breaks, this cell can't do its job.
        return memorystatus_level() is not None

    def work(self) -> None:
        level = memorystatus_level()
        state = classify(level)

        # Heartbeat carries the level so `mlx surface` and `mlx cells`
        # can read it without re-polling sysctl.
        if level is not None:
            self.heartbeat(event="tick", level=level, state=state)

        # Only act on transitions or after cooldown.
        same_state = (state == self._last_state)
        cooldown_ok = (time.time() - self._last_action_at.get(state, 0)
                       > _ACTION_COOLDOWN_S)

        if state == "normal":
            if not same_state:
                _log_event({"event": "pressure_clear", "level": level})
                emit_signal("pressure_clear", level=level)
            self._last_state = state
            return

        if same_state and not cooldown_ok:
            return

        # We have a non-normal state worth acting on.
        emit_signal("pressure", state=state, level=level)
        _log_event({"event": "pressure_state", "state": state, "level": level})

        if state == "warn":
            # Just surface the warning; let surface/mend pick it up.
            print(f"[jetsam] WARN level={level} — pressure rising",
                  file=sys.stderr)

        elif state == "urgent":
            # Evict KV on every running server. KV is recoverable on
            # next request; weights and warmup are not.
            try:
                from mlxs.cli import _find_servers
                servers = _find_servers()
            except Exception:
                servers = []
            for s in servers:
                try:
                    port = int(s.get("port", 0))
                except (TypeError, ValueError):
                    continue
                if not port:
                    continue
                ok, why = evict_kv(port)
                _log_event({"event": "evict_kv", "port": port,
                            "ok": ok, "reason": why})
            print(f"[jetsam] URGENT level={level} — evicted KV caches",
                  file=sys.stderr)

        elif state == "critical":
            # Sacrifice the largest server gracefully. Without this,
            # jetsam SIGKILLs it without warning.
            srv = _largest_mlx_server()
            if srv is not None:
                ok, why = graceful_sacrifice(srv)
                _log_event({"event": "graceful_sacrifice",
                            "pid": srv.get("pid"),
                            "model": srv.get("model"),
                            "ok": ok, "reason": why})
                print(f"[jetsam] CRITICAL level={level} — "
                       f"SIGTERM pid {srv.get('pid')} "
                       f"({srv.get('model', '?')[:40]}) to save the rest",
                       file=sys.stderr)
            else:
                print(f"[jetsam] CRITICAL level={level} — "
                      "no mlx servers to sacrifice (nothing we can do)",
                      file=sys.stderr)

        self._last_state = state
        self._last_action_at[state] = time.time()


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx jetsam",
                                  description="Cooperate with macOS jetsam: "
                                              "shed memory voluntarily before "
                                              "the OS forces the issue.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Current pressure level + classification")
    sub.add_parser("level",  help="Just the number (0-100; lower = worse)")
    sub.add_parser("watch",  help="Run as a Cell daemon (foreground)")
    p_log = sub.add_parser("log", help="Tail recent pressure events")
    p_log.add_argument("--n", type=int, default=20)

    args = ap.parse_args(argv)

    if args.cmd == "status":
        level = memorystatus_level()
        state = classify(level)
        print(f"  level: {level if level is not None else '?'}")
        print(f"  state: {state}")
        print(f"  thresholds: warn≤{_THRESHOLD_WARN}  urgent≤{_THRESHOLD_URGENT}  "
              f"critical≤{_THRESHOLD_CRITICAL}")
        try:
            extra = memory_pressure_summary()
            if "free_pct" in extra:
                print(f"  macOS reports free_pct={extra['free_pct']}")
        except Exception:
            pass
        return 0

    if args.cmd == "level":
        level = memorystatus_level()
        print(level if level is not None else "?")
        return 0

    if args.cmd == "watch":
        cell = PressureWatcher()
        try:
            cell.run()
        except KeyboardInterrupt:
            return 0
        return 0

    if args.cmd == "log":
        if not PRESSURE_LOG.exists():
            print("(no pressure events logged yet)")
            return 0
        try:
            with PRESSURE_LOG.open() as f:
                lines = f.readlines()
        except OSError:
            return 1
        for line in lines[-args.n:]:
            print(line.rstrip())
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
