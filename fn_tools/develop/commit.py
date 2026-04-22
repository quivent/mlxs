from __future__ import annotations

from typing import Any

from ._shared import PROJECT_ROOT, _git, _git_out, _resolve_in_project
from .session import git_current_branch


def tool_commit(message: str, paths: list[str] | None = None) -> dict[str, Any]:
    """git add + git commit on the safety branch. Never push, never amend, never --no-verify."""
    if not message or not message.strip():
        return {"error": "message required"}

    if paths:
        resolved: list[str] = []
        for p in paths:
            r = _resolve_in_project(p)
            if r is None:
                return {"error": f"path outside project root: {p}"}
            resolved.append(str(r.relative_to(PROJECT_ROOT)))
    else:
        resolved = []

    cur = git_current_branch()
    if not cur.startswith("mlx-develop/"):
        return {"error": f"refusing to commit from {cur!r}: not a mlx-develop/* safety branch"}

    r = _git("add", "--", *resolved) if resolved else _git("add", "-A")
    if r.returncode != 0:
        return {"error": f"git add failed: {r.stderr.strip()}"}

    r = _git("commit", "-m", message)
    if r.returncode != 0:
        return {"error": f"git commit failed: {r.stderr.strip() or r.stdout.strip()}"}

    sha = _git_out("rev-parse", "HEAD")
    short = _git_out("rev-parse", "--short", "HEAD")
    diffstat = _git("show", "--stat", "--oneline", "HEAD")
    return {
        "sha": sha,
        "short_sha": short,
        "branch": cur,
        "paths": resolved,
        "diffstat": diffstat.stdout if diffstat.returncode == 0 else "",
    }
