from __future__ import annotations

import json
from typing import Any

from ._shared import SESSION_PATH, _ensure_state_dir, _git, _git_out


def load_session() -> dict[str, Any]:
    _ensure_state_dir()
    if not SESSION_PATH.exists():
        return {}
    try:
        return json.loads(SESSION_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_session(data: dict[str, Any]) -> None:
    _ensure_state_dir()
    SESSION_PATH.write_text(json.dumps(data, indent=2))


def clear_session() -> None:
    if SESSION_PATH.exists():
        try:
            SESSION_PATH.unlink()
        except OSError:
            pass


def git_is_dirty() -> tuple[bool, str]:
    r = _git("status", "--porcelain")
    if r.returncode != 0:
        return False, r.stderr.strip()
    return bool(r.stdout.strip()), r.stdout


def git_current_branch() -> str:
    return _git_out("rev-parse", "--abbrev-ref", "HEAD")


def ensure_safety_branch() -> dict[str, Any]:
    """Create/resume a mlx-develop/<ts> branch. Returns session dict."""
    from datetime import datetime, timezone

    sess = load_session()
    branch_name = sess.get("branch")
    current = git_current_branch()

    if branch_name and current == branch_name:
        return sess

    if not branch_name:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        branch_name = f"mlx-develop/{ts}"
        r = _git("checkout", "-b", branch_name)
        if r.returncode != 0:
            return {"error": f"could not create safety branch: {r.stderr.strip()}"}
        sess = {"branch": branch_name, "original_branch": current}
        save_session(sess)
        return sess

    r = _git("checkout", branch_name)
    if r.returncode != 0:
        return {"error": f"could not switch to {branch_name}: {r.stderr.strip()}"}
    return sess
