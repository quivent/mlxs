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
        _ensure_dir()
        line = {
            "name": self.name,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "ts": _now(),
            "uptime": _now() - self._started,
            "beats": self._beats_emitted,
            **extra,
        }
        try:
            with self.heartbeat_path.open("a") as f:
                f.write(json.dumps(line) + "\n")
        except OSError:
            pass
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
