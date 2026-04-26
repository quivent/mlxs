"""Operational awareness for long-running training sessions.

Heartbeats, memory checks, peer detection, dead-session cleanup. The
training loop should know what it is, what it's doing, what else is
running, and whether it's safe to load the next thing.

Heartbeat layout — one JSON file per active session at
~/.mlx/train/awareness/<session_id>.json:

  {
    "session_id": "...",
    "role": "auto" | "live" | "minds" | ...,
    "pid": 12345,
    "started_at": 1714123456.7,
    "last_heartbeat": 1714123567.8,
    "current": {"turn": 17, "method": "wave", "target": "hofstadter"},
    "memory": {"resident": 4_300_000_000, "active_metal": 3_900_000_000},
    "model": "llama-tiny",
    "status": "running" | "completed" | "crashed_known"
  }

Liveness: a heartbeat is "live" if (a) status="running" AND (b) PID is
alive AND (c) last_heartbeat within HEARTBEAT_STALE_SECS. Anything else
is stale and a candidate for cleanup.
"""
from __future__ import annotations

import json
import os
import signal
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_AWARE_ROOT = Path.home() / ".mlx" / "train" / "awareness"
HEARTBEAT_STALE_SECS = 60.0           # absent for 1 min → stale
HEARTBEAT_INTERVAL_DEFAULT_SECS = 5.0  # write at most every 5s


def _ensure_root() -> Path:
    _AWARE_ROOT.mkdir(parents=True, exist_ok=True)
    return _AWARE_ROOT


# ─── Memory introspection ────────────────────────────────────────────────

def memory_state() -> dict:
    """Snapshot current memory: this process RSS + Metal active + system avail."""
    out: dict[str, Any] = {}
    try:
        import resource
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        # ru_maxrss is bytes on Linux, KB on macOS. We can't reliably
        # detect at runtime — record the raw number.
        out["maxrss_raw"] = int(rusage.ru_maxrss)
    except Exception:
        pass
    try:
        import mlx.core as mx
        # New mlx (≥0.21) moved these to the top level; fall back to mx.metal.*
        get_active = getattr(mx, "get_active_memory", None) or \
                     getattr(getattr(mx, "metal", None), "get_active_memory", None)
        get_cache = getattr(mx, "get_cache_memory", None) or \
                    getattr(getattr(mx, "metal", None), "get_cache_memory", None)
        get_peak = getattr(mx, "get_peak_memory", None) or \
                   getattr(getattr(mx, "metal", None), "get_peak_memory", None)
        if get_active:
            out["metal_active"] = int(get_active())
        if get_cache:
            out["metal_cache"] = int(get_cache())
        if get_peak:
            out["metal_peak"] = int(get_peak())
    except Exception:
        pass
    try:
        # Available system memory via sysctl (macOS) — best-effort.
        import subprocess
        r = subprocess.run(["sysctl", "-n", "hw.memsize"],
                           capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            out["hw_memsize"] = int(r.stdout.strip())
    except Exception:
        pass
    return out


def estimate_model_bytes(model_alias: str) -> int:
    """Rough estimate of how much memory each model needs (4-bit weights)."""
    return {
        "llama-tiny":  int(1.5 * (1024 ** 3)),    # 1.5 GB
        "llama-small": int(2.5 * (1024 ** 3)),    # 2.5 GB
        "llama":       int(42 * (1024 ** 3)),     # 42 GB (70B 4-bit)
        "qwen":        int(18 * (1024 ** 3)),
        "qwen-small":  int(2.0 * (1024 ** 3)),
        "qwen-tiny":   int(0.6 * (1024 ** 3)),
    }.get(model_alias, int(2 * (1024 ** 3)))


def can_load_safely(model_alias: str, *, headroom_factor: float = 1.2) -> tuple[bool, str]:
    """Conservative pre-flight check before loading a model.

    Compares estimated model size × headroom_factor to system memory and
    metal-available. Returns (ok, reason).
    """
    est = estimate_model_bytes(model_alias)
    state = memory_state()
    total = state.get("hw_memsize")
    if total is None:
        return True, "(can't read hw_memsize — proceeding optimistically)"
    metal_active = state.get("metal_active") or 0
    available = total - metal_active
    needed = int(est * headroom_factor)
    if needed > available:
        return False, (
            f"need ≈{needed/(1024**3):.1f} GB, have ≈{available/(1024**3):.1f} GB free "
            f"(active metal: {metal_active/(1024**3):.1f} GB)"
        )
    return True, f"available={available/(1024**3):.1f} GB, need={needed/(1024**3):.1f} GB"


# ─── Heartbeat ────────────────────────────────────────────────────────────

def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we don't own it — count as alive.
        return True


@dataclass
class Heartbeat:
    session_id: str
    role: str
    pid: int = field(default_factory=os.getpid)
    started_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    current: dict = field(default_factory=dict)
    memory: dict = field(default_factory=memory_state)
    model: str | None = None
    status: str = "running"
    extras: dict = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return _ensure_root() / f"{self.session_id}.json"

    def write(self) -> Path:
        self.last_heartbeat = time.time()
        self.memory = memory_state()
        rec = {
            "session_id": self.session_id, "role": self.role, "pid": self.pid,
            "started_at": self.started_at, "last_heartbeat": self.last_heartbeat,
            "current": self.current, "memory": self.memory, "model": self.model,
            "status": self.status, "extras": self.extras,
        }
        # Atomic-ish write (sufficient for crash recovery).
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, default=str) + "\n")
        tmp.replace(self.path)
        return self.path

    def update(self, **kwargs) -> None:
        if "current" in kwargs:
            self.current.update(kwargs.pop("current"))
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                self.extras[k] = v

    def complete(self, status: str = "completed") -> None:
        self.status = status
        self.write()


@contextmanager
def session_heartbeat(role: str, *, model: str | None = None,
                      session_id: str | None = None,
                      cleanup_on_exit: bool = False):
    """Context manager that writes a heartbeat at start and on exit.

    Use periodic .write() calls inside the body to keep it fresh.
    """
    sid = session_id or uuid.uuid4().hex[:10]
    hb = Heartbeat(session_id=sid, role=role, model=model)
    hb.write()
    try:
        yield hb
        hb.complete("completed")
    except KeyboardInterrupt:
        hb.complete("interrupted")
        raise
    except Exception:
        hb.complete("crashed_known")
        raise
    finally:
        if cleanup_on_exit and hb.path.exists():
            try:
                hb.path.unlink()
            except OSError:
                pass


# ─── Reading + cleanup ────────────────────────────────────────────────────

def list_active() -> list[dict]:
    """Active heartbeats (status=running AND PID alive AND fresh)."""
    if not _AWARE_ROOT.exists():
        return []
    out: list[dict] = []
    now = time.time()
    for p in sorted(_AWARE_ROOT.glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if r.get("status") != "running":
            continue
        pid = int(r.get("pid", 0))
        if not _is_pid_alive(pid):
            continue
        last = float(r.get("last_heartbeat") or 0)
        if now - last > HEARTBEAT_STALE_SECS:
            continue
        r["_path"] = str(p)
        out.append(r)
    return out


def list_all() -> list[dict]:
    """Every heartbeat on disk, alive or otherwise."""
    if not _AWARE_ROOT.exists():
        return []
    out: list[dict] = []
    for p in sorted(_AWARE_ROOT.glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        r["_path"] = str(p)
        r["_is_alive"] = (
            r.get("status") == "running" and
            _is_pid_alive(int(r.get("pid", 0))) and
            (time.time() - float(r.get("last_heartbeat") or 0)) <= HEARTBEAT_STALE_SECS
        )
        out.append(r)
    return out


def cleanup_stale() -> tuple[int, list[Path]]:
    """Remove heartbeats that are clearly defunct (PID dead, status=running, very old)."""
    if not _AWARE_ROOT.exists():
        return 0, []
    removed: list[Path] = []
    now = time.time()
    for p in sorted(_AWARE_ROOT.glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
            continue
        pid = int(r.get("pid", 0))
        last = float(r.get("last_heartbeat") or 0)
        if r.get("status") in ("running",) and not _is_pid_alive(pid) \
           and now - last > HEARTBEAT_STALE_SECS:
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
        # Old completed heartbeats older than a day → also remove
        elif now - last > 86400:
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
    return len(removed), removed


def conflict_check(role: str, target: str | None = None) -> list[dict]:
    """Return active heartbeats matching role + optional target.

    Caller can decide whether running another one is fine; this just
    surfaces what's already alive.
    """
    actives = list_active()
    out: list[dict] = []
    for a in actives:
        if a.get("role") != role:
            continue
        if target is not None:
            cur = a.get("current") or {}
            if cur.get("target") != target:
                continue
        out.append(a)
    return out
