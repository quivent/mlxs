"""macOS native notifications for mlx lifecycle events.

Uses `osascript` as the transport — no Swift, no extra dependencies.
The point is: when llama dies silently, the user sees a banner on their
screen with the diagnosis, not later when they glance at the menubar.

Gated on MLX_NOTIFY (default on). Set MLX_NOTIFY=0 to silence — useful
for CI, headless, or when running under a user who's not at the console.

Best-effort: a failed `osascript` never raises, never blocks the caller.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


# De-dup state: we might see the same disappearance row more than once
# as scanners run in quick succession. A small ring of (port, pid,
# started_at) triples keeps duplicates quiet.
_DEDUP_PATH = Path.home() / ".mlx" / "state" / "notify_dedup.jsonl"
_DEDUP_WINDOW_S = 600.0   # 10 min — long enough to cover multi-scanner storms
_DEDUP_MAX_LINES = 200


def _dedup_seen(key: tuple) -> bool:
    """Return True if we've already notified for this key recently."""
    if not _DEDUP_PATH.exists():
        return False
    try:
        lines = _DEDUP_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    cutoff = time.time() - _DEDUP_WINDOW_S
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if float(rec.get("ts") or 0.0) < cutoff:
            continue
        if tuple(rec.get("key") or ()) == key:
            return True
    return False


def _dedup_record(key: tuple) -> None:
    _DEDUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _DEDUP_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "key": list(key)}) + "\n")
    except OSError:
        return
    # Cheap trim: keep only the last _DEDUP_MAX_LINES lines.
    try:
        lines = _DEDUP_PATH.read_text(encoding="utf-8").splitlines()
        if len(lines) > _DEDUP_MAX_LINES:
            _DEDUP_PATH.write_text("\n".join(lines[-_DEDUP_MAX_LINES:]) + "\n",
                                   encoding="utf-8")
    except OSError:
        pass


def _enabled() -> bool:
    val = os.environ.get("MLX_NOTIFY", "1").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def _escape_for_osascript(s: str) -> str:
    """AppleScript string literal escaping — quotes and backslashes."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def display(title: str, subtitle: str = "", body: str = "") -> bool:
    """Fire a macOS notification. Best-effort; returns True on success."""
    if not _enabled():
        return False
    script_parts = [f'display notification "{_escape_for_osascript(body)}"']
    script_parts.append(f'with title "{_escape_for_osascript(title)}"')
    if subtitle:
        script_parts.append(f'subtitle "{_escape_for_osascript(subtitle)}"')
    script = " ".join(script_parts)
    try:
        subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, timeout=3,
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def notify_disappearance(rec: dict) -> bool:
    """Notify the user that a server just disappeared, with the best
    diagnostic we have. Dedup by (port, pid, started_at) so repeated
    scans don't spam.

    `rec` is a `disappeared` row as written by
    shutdown_log.detect_missing_shutdowns — carrying diagnostic,
    evidence_tail, kernel_evidence, system_evidence, and pre-mortem.
    """
    port = rec.get("port")
    pid = rec.get("pid")
    started = rec.get("started_at")
    key = (port, pid, started)
    if _dedup_seen(key):
        return False

    alias = (rec.get("alias") or "").strip() or "server"
    diag = rec.get("diagnostic") or ""
    kev = (rec.get("kernel_evidence") or {}).get("summary") or ""
    sev = (rec.get("system_evidence") or {}).get("summary") or ""
    # Priority: explicit diagnostic (pattern-matched from stderr) >
    # system-wide evidence (GPU / jetsam / wired cap) > pid-filtered
    # kernel evidence > generic "silent".
    reason = diag or sev or kev or "silent death — no stderr, no kernel trace"

    ran_s = None
    try:
        if started and isinstance(started, (int, float)) and rec.get("ts"):
            ran_s = float(rec["ts"]) - float(started)
    except (TypeError, ValueError):
        pass
    ran_bit = ""
    if ran_s is not None and ran_s > 0:
        if ran_s < 60:
            ran_bit = f"ran {ran_s:.0f}s"
        elif ran_s < 3600:
            ran_bit = f"ran {ran_s/60:.0f}m"
        else:
            ran_bit = f"ran {ran_s/3600:.1f}h"

    title = f"⚠ {alias} down"
    subtitle = f":{port}" + (f" · {ran_bit}" if ran_bit else "")
    body = reason + "   (mlx postmortem for detail)"

    ok = display(title=title, subtitle=subtitle, body=body)
    _dedup_record(key)
    return ok
