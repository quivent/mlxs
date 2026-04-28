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

When CRITICAL fires we record the sacrificed server to
~/.mlx/jetsam-victims.jsonl. Once memory clears (state == normal AND
level >= 80), the watcher auto-respawns each unresumed victim via
`mlx serve <alias>` — the captain throws cargo overboard, then picks
it back up when the storm passes.

Every stderr message and every log entry carries an 'english' field
so a human reading `mlx jetsam log` sees plain sentences instead of
threshold arithmetic.

This is a Cell, so it joins the mesh and shows up in `mlx cells` and
`mlx surface`. Start it with `mlx jetsam start` (or `mlx body start`
will include it once we wire it).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from mlxs.cell import Cell, emit_signal, emit_beat


PRESSURE_LOG = Path.home() / ".mlx" / "logs" / "jetsam.jsonl"
VICTIMS_LOG = Path.home() / ".mlx" / "jetsam-victims.jsonl"

# Thresholds — slightly conservative vs. Apple's so we act before they do.
_THRESHOLD_WARN = 70
_THRESHOLD_URGENT = 30
_THRESHOLD_CRITICAL = 15

# Cooldown between same-level actions (don't thrash)
_ACTION_COOLDOWN_S = 30.0

# Heavy-model proactive eviction — kick in at WARN if a server is at least
# this big AND its alias matches the heavy-preset substring set. With the
# wired Metal cap raised to 95 GiB, 70B at 4-bit (≈37 GB resident) has the
# headroom it needs and proactive eviction would do more harm than good
# (kills the model when it's actually fine). 27B/33B presets sit lower
# but still get hit by KV regrowth, so the substring match is the real
# trigger and the RSS floor is just belt-and-braces.
_PROACTIVE_RSS_FLOOR_GB = 30.0
_HEAVY_NAME_SUBSTRINGS = ("33b", "34b", "27b")

# Cooldown between auto-resume attempts — give the just-respawned model
# time to actually load weights before another resume sweep fires.
_RESUME_COOLDOWN_S = 60.0

# Resume gate — only attempt resumes when memory is *clearly* clear, not
# just back over the warn threshold. 80 leaves headroom for the model to
# actually fit when it loads.
_RESUME_LEVEL_FLOOR = 80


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


# ─── Plain-English helpers ────────────────────────────────────────────────

def _english_for(record: dict) -> str:
    """Derive a plain-English description of an event from its structured
    fields. Kept deterministic so log entries and stderr stay in sync.

    Centralizing this is the whole point of Part A — every stderr print
    and every log line goes through here, so users reading
    `mlx jetsam log` see human sentences, not threshold arithmetic.
    """
    event = record.get("event", "")
    level = record.get("level")
    pct = f"{level}%" if isinstance(level, int) else "unknown"

    if event == "pressure_clear":
        return (f"Memory pressure has cleared ({pct} remaining). "
                "Back to normal — nothing to do.")

    if event == "pressure_state":
        state = record.get("state", "?")
        if state == "warn":
            return (f"Memory pressure rising — {pct} memory remaining. "
                    "Watching closely; will start freeing things if it "
                    "gets worse.")
        if state == "urgent":
            return (f"Memory tight ({pct} remaining). About to clear "
                    "conversation caches on running models to free space.")
        if state == "critical":
            return (f"Memory critically low ({pct} remaining). About to "
                    "shut down the largest model gracefully to save the "
                    "rest of the system.")
        return f"Memory state changed to {state} ({pct} remaining)."

    if event == "evict_kv":
        port = record.get("port", "?")
        if record.get("ok"):
            return (f"Cleared the conversation cache for the model on "
                    f"port {port}. The cache will rebuild as you chat — "
                    "only the in-memory state is gone.")
        reason = record.get("reason", "unknown reason")
        return (f"Tried to clear the conversation cache on port {port} "
                f"but it didn't take ({reason}).")

    if event == "evict_kv_summary":
        n = record.get("n", 0)
        ok_n = record.get("ok_n", 0)
        if ok_n == 0:
            return (f"Memory tight ({pct} remaining). No running models "
                    "responded to a cache clear, so nothing was freed.")
        return (f"Memory tight ({pct} remaining). Cleared the "
                f"conversation cache for {ok_n} running model"
                f"{'s' if ok_n != 1 else ''} to free space. "
                "The cache will rebuild as you chat — only the "
                "in-memory state is gone.")

    if event == "proactive_evict":
        alias = record.get("alias") or _shortname(record.get("model", "?"))
        rss = record.get("rss_gb")
        rss_s = f" (using {rss:.1f} GB)" if isinstance(rss, (int, float)) and rss > 0 else ""
        if record.get("ok"):
            return (f"Memory pressure rising ({pct}) and a heavy model "
                    f"is loaded ({alias}{rss_s}). Cleared its "
                    "conversation cache early to keep it alive.")
        reason = record.get("reason", "unknown reason")
        return (f"Memory pressure rising ({pct}) and a heavy model is "
                f"loaded ({alias}{rss_s}). Tried to clear its "
                f"conversation cache early but it didn't take ({reason}).")

    if event == "graceful_sacrifice":
        pid = record.get("pid", "?")
        alias = record.get("alias") or _shortname(record.get("model", "?"))
        rss = record.get("rss_gb")
        rss_s = f", was using {rss:.1f} GB" if isinstance(rss, (int, float)) and rss > 0 else ""
        if record.get("ok"):
            return (f"Memory critically low ({pct} remaining). To save "
                    f"the rest of the system, I shut down {alias} "
                    f"(pid {pid}{rss_s}) gracefully — this is better "
                    "than letting macOS kill it cold. I'll bring it "
                    "back automatically when there's room again.")
        reason = record.get("reason", "unknown reason")
        return (f"Memory critically low ({pct} remaining). Tried to "
                f"shut down {alias} (pid {pid}) gracefully but failed "
                f"({reason}); macOS may kill it instead.")

    if event == "no_sacrifice_target":
        return (f"Memory critically low ({pct} remaining), but no mlx "
                "servers are running to sacrifice — nothing I can do "
                "from here.")

    if event == "victim_recorded":
        alias = record.get("alias", "?")
        return (f"Recorded {alias} for auto-resume once memory clears.")

    if event == "victim_resume_attempt":
        alias = record.get("alias", "?")
        ago = _ago(record.get("sacrificed_at"))
        return (f"Memory has cleared ({pct} remaining). Bringing "
                f"{alias} back online — it was sacrificed {ago} when "
                "memory got tight.")

    if event == "victim_resume_ok":
        alias = record.get("alias", "?")
        new_pid = record.get("pid", "?")
        return (f"Successfully respawned {alias} (new pid {new_pid}). "
                "It will take a moment to reload weights.")

    if event == "victim_resume_failed":
        alias = record.get("alias", "?")
        reason = record.get("reason", "unknown reason")
        return (f"Tried to bring {alias} back online but the spawn "
                f"failed ({reason}). Will not retry automatically.")

    return f"jetsam event: {event} (level={pct})"


def _shortname(model: str) -> str:
    """Best-effort alias from a model repo or path. Falls back to the
    last path component so log output is always human-friendly."""
    if not model or model == "?":
        return "?"
    try:
        from mlxs.cli import _shortname_for as _sn
        s = _sn(model)
        # _shortname_for may return ANSI-dimmed "?" — strip noise.
        if s and "?" not in s:
            return s
    except Exception:
        pass
    return model.rstrip("/").split("/")[-1] or model


def _ago(ts: float | int | None) -> str:
    """Render a unix timestamp as 'Ns ago' / 'Nm ago' / 'Nh ago'."""
    if not isinstance(ts, (int, float)) or ts <= 0:
        return "earlier"
    delta = max(0, int(time.time() - ts))
    if delta < 60:
        return f"{delta}s ago"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


# ─── Actions ──────────────────────────────────────────────────────────────

def _log_event(record: dict) -> None:
    """Append a structured event to ~/.mlx/logs/jetsam.jsonl with a
    plain-English 'english' field derived from the structured data."""
    PRESSURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), **record}
    if "english" not in record:
        try:
            record["english"] = _english_for(record)
        except Exception:  # noqa: BLE001
            record["english"] = f"jetsam event: {record.get('event', '?')}"
    try:
        with PRESSURE_LOG.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


def _say(record: dict) -> None:
    """Log + print to stderr in plain English. Single point of truth so
    the human-facing message and the persisted log entry never drift."""
    _log_event(record)
    msg = record.get("english") or _english_for(record)
    try:
        print(f"[jetsam] {msg}", file=sys.stderr)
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
        # Stash the rss so the caller doesn't have to re-query it.
        s["_rss_gb"] = rss
        by_size.append((rss, s))
    if not by_size:
        return None
    by_size.sort(key=lambda t: t[0], reverse=True)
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


def _is_heavy_server(srv: dict) -> bool:
    """A server qualifies as 'heavy' if its RSS is >= the floor AND its
    alias or model id mentions one of the known-big presets. Both gates
    matter: RSS alone catches anything mid-load, and the substring match
    guards against false positives on smaller models that happen to be
    momentarily large."""
    rss = srv.get("_rss_gb")
    if not isinstance(rss, (int, float)) or rss < _PROACTIVE_RSS_FLOOR_GB:
        return False
    haystack = " ".join(
        str(srv.get(k, "") or "") for k in ("alias", "model")
    ).lower()
    return any(s in haystack for s in _HEAVY_NAME_SUBSTRINGS)


def _proactive_evict_for_heavy(level: int | None) -> dict | None:
    """At WARN, scan running servers for a heavy one and evict its KV
    cache once. Returns the structured event record so callers can log
    + announce, or None when nothing matched.

    Kept separate from `work()` so it's exercisable in unit-style probes
    without instantiating a Cell.
    """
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
    # Pick the largest heavy server — same shape as graceful_sacrifice's
    # target so cost and benefit line up: free the most KV with one shot.
    candidates: list[tuple[float, dict]] = []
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
        s["_rss_gb"] = rss
        if _is_heavy_server(s):
            candidates.append((rss, s))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    srv = candidates[0][1]
    try:
        port = int(srv.get("port", 0))
    except (TypeError, ValueError):
        port = 0
    if not port:
        return None
    ok, why = evict_kv(port)
    return {
        "event": "proactive_evict",
        "port": port,
        "pid": srv.get("pid"),
        "alias": srv.get("alias") or _shortname(srv.get("model", "?")),
        "model": srv.get("model"),
        "rss_gb": srv.get("_rss_gb"),
        "level": level,
        "ok": ok,
        "reason": why,
    }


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


# ─── Victim tracking + auto-resume ────────────────────────────────────────

def _read_victims() -> list[dict]:
    """Read all victim records. Bad lines are skipped, not fatal."""
    if not VICTIMS_LOG.exists():
        return []
    out: list[dict] = []
    try:
        with VICTIMS_LOG.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return out


def _write_victims(rows: list[dict]) -> None:
    """Rewrite the victims file from scratch — used when flipping the
    'resumed' flag. The file is small (one row per CRITICAL event)."""
    VICTIMS_LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = VICTIMS_LOG.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        tmp.replace(VICTIMS_LOG)
    except OSError:
        pass


def _record_victim(srv: dict, level: int | None) -> dict:
    """Append a sacrifice record to ~/.mlx/jetsam-victims.jsonl. The
    auto-resume sweep reads this file and respawns each row whose
    `resumed` flag is False once memory clears."""
    try:
        pid = int(srv.get("pid", 0))
    except (TypeError, ValueError):
        pid = 0
    try:
        port = int(srv.get("port", 0))
    except (TypeError, ValueError):
        port = 0
    model = srv.get("model", "?") or "?"
    alias = srv.get("alias") or _shortname(model)
    rss = srv.get("_rss_gb")
    if not isinstance(rss, (int, float)):
        try:
            from mlxs.cli import _rss_gb
            rss = _rss_gb(pid) if pid else 0.0
        except Exception:
            rss = 0.0
    row = {
        "ts": time.time(),
        "alias": alias,
        "model": model,
        "port": port,
        "pid": pid,
        "rss_gb": round(float(rss or 0.0), 2),
        "level_at_sacrifice": level,
        "resumed": False,
    }
    VICTIMS_LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        with VICTIMS_LOG.open("a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass
    _log_event({"event": "victim_recorded", "alias": alias,
                "model": model, "pid": pid, "level": level})
    return row


def _mlx_bin() -> str:
    """Locate the `mlx` CLI binary so we can re-spawn servers detached."""
    return shutil.which("mlx") or "mlx"


def _spawn_resume(alias: str) -> tuple[bool, str, int]:
    """Spawn `mlx serve <alias>` as a detached background process.

    Returns (ok, reason, pid). We don't import body._spawn_detached to
    keep this file self-contained — `start_new_session=True` is enough
    to detach from the watcher's process group so the resumed server
    survives the watcher's lifetime.
    """
    log_dir = Path.home() / ".mlx" / "cells"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"jetsam-resume-{alias}.out.log"
    try:
        log = open(log_path, "ab", buffering=0)
        proc = subprocess.Popen(
            [_mlx_bin(), "serve", alias],
            stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True, "spawned", proc.pid
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}", 0


def _resume_victims(level: int | None) -> int:
    """Walk the victims file. For every row with resumed=False, attempt
    `mlx serve <alias>`. Flip resumed=True on success. Returns the
    number of victims successfully respawned this sweep.

    Caller is responsible for the cooldown gate — this function
    unconditionally tries every unresumed row when called.
    """
    rows = _read_victims()
    if not rows:
        return 0

    changed = False
    resumed_count = 0
    for row in rows:
        if row.get("resumed"):
            continue
        alias = row.get("alias")
        if not alias:
            # Can't resume a model with no alias — mark it and move on
            # so we don't loop forever.
            row["resumed"] = True
            row["resume_skipped_reason"] = "no alias"
            changed = True
            continue
        _log_event({"event": "victim_resume_attempt",
                    "alias": alias,
                    "sacrificed_at": row.get("ts"),
                    "level": level})
        # Print the announcement ourselves so the caller's stderr is
        # populated even though the structured log is what _say wraps.
        try:
            print(f"[jetsam] {_english_for({'event': 'victim_resume_attempt', 'alias': alias, 'sacrificed_at': row.get('ts'), 'level': level})}",
                  file=sys.stderr)
        except OSError:
            pass

        ok, reason, new_pid = _spawn_resume(alias)
        if ok:
            row["resumed"] = True
            row["resumed_at"] = time.time()
            row["resumed_pid"] = new_pid
            changed = True
            resumed_count += 1
            _log_event({"event": "victim_resume_ok",
                        "alias": alias, "pid": new_pid})
        else:
            # One-shot policy — flip resumed=True so we don't keep
            # retrying a broken alias every minute. The user can
            # restart manually.
            row["resumed"] = True
            row["resume_failed_reason"] = reason
            changed = True
            _say({"event": "victim_resume_failed",
                  "alias": alias, "reason": reason})

    if changed:
        _write_victims(rows)
    return resumed_count


def victims_summary() -> str:
    """Render the victims file in plain English for `mlx jetsam victims`."""
    rows = _read_victims()
    if not rows:
        return "(no victims — jetsam hasn't sacrificed any models yet)"

    lines: list[str] = []
    for row in rows:
        ts = row.get("ts", 0)
        try:
            when = datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")
        except (TypeError, ValueError, OSError):
            when = "?"
        alias = row.get("alias") or "?"
        level = row.get("level_at_sacrifice")
        rss = row.get("rss_gb")
        rss_s = f", {rss:.1f} GB" if isinstance(rss, (int, float)) and rss > 0 else ""
        resumed = bool(row.get("resumed"))
        if resumed and row.get("resume_failed_reason"):
            tail = f"resume failed ({row['resume_failed_reason']})"
        elif resumed:
            tail = "resumed: yes"
        else:
            tail = "resumed: no"
        lines.append(
            f"  {when} — {alias}{rss_s} was sacrificed because memory "
            f"level dropped to {level if level is not None else '?'}; {tail}"
        )
    return "\n".join(lines)


# ─── Watcher cell ─────────────────────────────────────────────────────────

class PressureWatcher(Cell):
    name = "jetsam-watch"
    heartbeat_interval = 5.0
    apoptosis_after_failures = 5

    def __init__(self) -> None:
        super().__init__()
        self._last_state = "normal"
        self._last_action_at: dict[str, float] = {}
        self._last_resume_at: float = 0.0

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
                _say({"event": "pressure_clear", "level": level})
                emit_signal("pressure_clear", level=level)
            self._last_state = state
            # Auto-resume sweep — only when memory is *clearly* clear.
            self._maybe_resume_victims(level)
            return

        if same_state and not cooldown_ok:
            return

        # We have a non-normal state worth acting on.
        emit_signal("pressure", state=state, level=level)
        _log_event({"event": "pressure_state", "state": state, "level": level})

        if state == "warn":
            # Surface the warning; let surface/mend pick it up.
            _say({"event": "pressure_state", "state": "warn",
                  "level": level})
            # Then, if a heavy model is loaded, do a single-shot
            # proactive eviction now — buys the 70B headroom before
            # the slope steepens into URGENT. Same _ACTION_COOLDOWN_S
            # guard already gates this branch, so it can't thrash.
            try:
                rec = _proactive_evict_for_heavy(level)
            except Exception as e:  # noqa: BLE001
                _log_event({"event": "proactive_evict_failed",
                            "reason": f"{type(e).__name__}: {e}",
                            "level": level})
                rec = None
            if rec is not None:
                _say(rec)

        elif state == "urgent":
            # Evict KV on every running server. KV is recoverable on
            # next request; weights and warmup are not.
            try:
                from mlxs.cli import _find_servers
                servers = _find_servers()
            except Exception:
                servers = []
            ok_n = 0
            for s in servers:
                try:
                    port = int(s.get("port", 0))
                except (TypeError, ValueError):
                    continue
                if not port:
                    continue
                ok, why = evict_kv(port)
                _log_event({"event": "evict_kv", "port": port,
                            "ok": ok, "reason": why, "level": level})
                if ok:
                    ok_n += 1
            _say({"event": "evict_kv_summary", "level": level,
                  "n": len(servers), "ok_n": ok_n})

        elif state == "critical":
            # Sacrifice the largest server gracefully. Without this,
            # jetsam SIGKILLs it without warning.
            srv = _largest_mlx_server()
            if srv is not None:
                ok, why = graceful_sacrifice(srv)
                rss = srv.get("_rss_gb")
                alias = srv.get("alias") or _shortname(srv.get("model", "?"))
                _say({"event": "graceful_sacrifice",
                      "pid": srv.get("pid"),
                      "model": srv.get("model"),
                      "alias": alias,
                      "rss_gb": rss,
                      "level": level,
                      "ok": ok,
                      "reason": why})
                if ok:
                    # Captain noted what was thrown overboard. The
                    # auto-resume sweep below will pick it up once the
                    # storm passes.
                    _record_victim(srv, level)
            else:
                _say({"event": "no_sacrifice_target", "level": level})

        self._last_state = state
        self._last_action_at[state] = time.time()

    # ─── Auto-resume helper ──────────────────────────────────────────

    def _maybe_resume_victims(self, level: int | None) -> None:
        """Called only when state == 'normal'. Gates resume attempts on
        a 60s cooldown and a `level >= 80` floor — we want headroom for
        the model to actually load, not a knife-edge resume that
        immediately retriggers CRITICAL."""
        if level is None or level < _RESUME_LEVEL_FLOOR:
            return
        now = time.time()
        if now - self._last_resume_at < _RESUME_COOLDOWN_S:
            return
        # Skip the cheap path quickly when there's nothing to do —
        # avoids touching the resume timestamp on every normal tick.
        rows = _read_victims()
        if not any(not r.get("resumed") for r in rows):
            return
        self._last_resume_at = now
        try:
            _resume_victims(level)
        except Exception as e:  # noqa: BLE001
            _log_event({"event": "victim_resume_sweep_failed",
                        "reason": f"{type(e).__name__}: {e}",
                        "level": level})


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
    p_log.add_argument("--english", action="store_true",
                       help="Show only the plain-English description "
                            "of each event")
    sub.add_parser("victims",
                   help="List sacrificed servers and their resume status")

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
        # Surface unresumed victims here too — they're operationally
        # important state and worth seeing alongside `status`.
        victims = [v for v in _read_victims() if not v.get("resumed")]
        if victims:
            print(f"  pending resume: {len(victims)} "
                  f"(see `mlx jetsam victims`)")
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
            line = line.rstrip()
            if not line:
                continue
            if args.english:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    print(line)
                    continue
                msg = rec.get("english") or _english_for(rec)
                ts = rec.get("ts")
                try:
                    when = datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")
                except (TypeError, ValueError, OSError):
                    when = "?"
                print(f"  {when}  {msg}")
            else:
                print(line)
        return 0

    if args.cmd == "victims":
        print(victims_summary())
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
