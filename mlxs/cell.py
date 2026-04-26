"""Cell — the body model.

Every long-running daemon in mlxs is a Cell. Each Cell:
  • carries its own repair logic via heal_self()
  • emits a heartbeat to ~/.mlx/cells/<name>.jsonl
  • watches sibling cells via peers() / silent_peers()
  • apoptoses (sys.exit(2)) when damage exceeds the repair budget — the
    watchdog or a peer restarts a fresh instance

There is no central healer. The mesh watches itself. New components
become cells by inheriting; the body grows by adding cells.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CELL_DIR = Path.home() / ".mlx" / "cells"
DEFAULT_HEARTBEAT_INTERVAL = 5.0
DEFAULT_TTL = 30.0
APOPTOSIS_EXIT_CODE = 2


def _ensure_dir() -> None:
    CELL_DIR.mkdir(parents=True, exist_ok=True)


def _now() -> float:
    return time.time()


def emit_beat(name: str, **extra: Any) -> None:
    """Append one heartbeat line for `name` into the cell mesh.

    Free function so non-Cell-class daemons (watchdog, heartbeat) can join
    the mesh by adding one call per loop iteration. Cell.heartbeat() is
    the OO entry point; this is the procedural one.
    """
    _ensure_dir()
    line = {
        "name": name,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "ts": _now(),
        **extra,
    }
    path = CELL_DIR / f"{name}.jsonl"
    try:
        with path.open("a") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        pass


class Cell:
    """Base class for self-healing daemons.

    Subclasses override:
      • name (class attribute)
      • heal_self() — return True if healthy/repaired, False to consume
        a failure budget. After `apoptosis_after_failures` consecutive
        Falses the cell exits(2), letting the watchdog restart it fresh.
      • work() — one tick of the daemon's actual job
    """

    name: str = "anonymous"
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL
    apoptosis_after_failures: int = 3

    def __init__(self) -> None:
        _ensure_dir()
        self._failures = 0
        self._started = _now()
        self._beats_emitted = 0

    # ─── Heartbeat ────────────────────────────────────────────────────────

    @property
    def heartbeat_path(self) -> Path:
        return CELL_DIR / f"{self.name}.jsonl"

    def heartbeat(self, **extra: Any) -> None:
        """Append one heartbeat line. Readers tail the last."""
        emit_beat(self.name,
                  uptime=_now() - self._started,
                  beats=self._beats_emitted,
                  **extra)
        self._beats_emitted += 1

    # ─── Self-repair (override) ───────────────────────────────────────────

    def heal_self(self) -> bool:
        """Override. Validate own state; repair what's repairable."""
        return True

    # ─── Work loop (override) ─────────────────────────────────────────────

    def work(self) -> None:
        """Override. One tick of the daemon's actual job."""
        return None

    # ─── Apoptosis ────────────────────────────────────────────────────────

    def apoptose(self, reason: str) -> None:
        """Self-terminate. The watchdog (or a peer) restarts a fresh instance."""
        self.heartbeat(event="apoptosis", reason=reason)
        emit_signal("apoptosis", name=self.name, reason=reason)
        sys.exit(APOPTOSIS_EXIT_CODE)

    # ─── Peer watch ───────────────────────────────────────────────────────

    @staticmethod
    def peers() -> list[dict]:
        """Last heartbeat from every cell in the mesh."""
        if not CELL_DIR.exists():
            return []
        out: list[dict] = []
        for p in CELL_DIR.glob("*.jsonl"):
            try:
                with p.open("rb") as f:
                    f.seek(0, 2)
                    size = f.tell()
                    if size == 0:
                        continue
                    f.seek(max(0, size - 4096))
                    tail = f.read().decode("utf-8", errors="replace")
                last = tail.strip().split("\n")[-1]
                out.append(json.loads(last))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return out

    @classmethod
    def silent_peers(cls, ttl: float = DEFAULT_TTL) -> list[dict]:
        """Peers whose last beat is older than `ttl` seconds — candidates for revival."""
        now = _now()
        return [p for p in cls.peers() if (now - float(p.get("ts", 0))) > ttl]

    # ─── Run loop ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """Main daemon loop. Override only if you need a different cadence."""
        self.heartbeat(event="cell_start")
        while True:
            healthy = True
            try:
                healthy = bool(self.heal_self())
            except Exception as e:
                self.heartbeat(event="heal_self_error",
                               err=f"{type(e).__name__}: {e}")
                healthy = False

            if healthy:
                self._failures = 0
            else:
                self._failures += 1
                if self._failures >= self.apoptosis_after_failures:
                    self.apoptose(
                        reason=f"{self._failures} consecutive heal_self failures")

            try:
                self.work()
            except Exception as e:
                self.heartbeat(event="work_error",
                               err=f"{type(e).__name__}: {e}")

            self.heartbeat()
            time.sleep(self.heartbeat_interval)


# ─── Apoptosis-aware launcher ─────────────────────────────────────────────

class CellRunner:
    """Run a Cell module as a child process; restart on apoptosis with
    cumulative-failure backoff. Without this, exit(2) would just be death.

    Usage:
        runner = CellRunner("mlxs.heal.mend", args=["--workspace", "."])
        sys.exit(runner.run())
    """

    BACKOFF_SCHEDULE = (1, 5, 30, 120)
    QUARANTINE_AFTER = 5
    QUARANTINE_WINDOW = 60.0

    def __init__(self, target: str, *, args: list[str] | None = None) -> None:
        self.target = target
        self.args = args or []
        _ensure_dir()
        safe = target.replace(".", "_").replace("-", "_")
        self.runner_log = CELL_DIR / f"_runner_{safe}.jsonl"
        self._failures: list[float] = []

    def _log(self, **fields: Any) -> None:
        line = {"ts": _now(), "target": self.target, **fields}
        try:
            with self.runner_log.open("a") as f:
                f.write(json.dumps(line) + "\n")
        except OSError:
            pass

    def run(self) -> int:
        attempt = 0
        while True:
            cmd = [sys.executable, "-m", self.target, *self.args]
            self._log(event="spawn", cmd=cmd, attempt=attempt)
            try:
                r = subprocess.run(cmd)
            except KeyboardInterrupt:
                self._log(event="keyboard_interrupt")
                return 130

            if r.returncode == 0:
                self._log(event="clean_exit")
                return 0
            if r.returncode != APOPTOSIS_EXIT_CODE:
                self._log(event="unexpected_exit", code=r.returncode)
                return r.returncode

            now = _now()
            self._failures = [t for t in self._failures
                              if (now - t) < self.QUARANTINE_WINDOW]
            self._failures.append(now)
            if len(self._failures) >= self.QUARANTINE_AFTER:
                self._log(event="quarantine",
                          reason=f"{len(self._failures)} apoptoses in "
                                 f"{self.QUARANTINE_WINDOW}s")
                emit_signal("quarantine", target=self.target,
                            count=len(self._failures))
                return APOPTOSIS_EXIT_CODE

            i = min(attempt, len(self.BACKOFF_SCHEDULE) - 1)
            sleep_s = self.BACKOFF_SCHEDULE[i]
            self._log(event="restart_backoff", sleep=sleep_s)
            time.sleep(sleep_s)
            attempt += 1


# ─── Cytokine signaling ───────────────────────────────────────────────────
# Cells push distress events on a shared channel; subscribers (e.g. mend)
# wake on patterns like "2 apoptoses in 60s." Push, not poll.

_SIGNAL_PATH = CELL_DIR / "_signals.jsonl"


def emit_signal(kind: str, **fields: Any) -> None:
    """Broadcast a cytokine event onto the cell mesh's shared channel."""
    _ensure_dir()
    line = {"ts": _now(), "kind": kind, "pid": os.getpid(), **fields}
    try:
        with _SIGNAL_PATH.open("a") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        pass


def read_signals(*, since: float | None = None,
                 kinds: tuple[str, ...] | None = None,
                 max_bytes: int = 65536) -> list[dict]:
    """Read recent signals. Tails the channel from the end."""
    if not _SIGNAL_PATH.exists():
        return []
    try:
        with _SIGNAL_PATH.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict] = []
    for line in text.strip().split("\n"):
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if since is not None and ev.get("ts", 0) < since:
            continue
        if kinds is not None and ev.get("kind") not in kinds:
            continue
        out.append(ev)
    return out
