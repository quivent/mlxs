from __future__ import annotations

from typing import Any

from ._shared import PROJECT_ROOT, _git, _resolve_in_project


def tool_suggest(path: str, focus: str | None = None) -> dict[str, Any]:
    """Return file contents + a recent git blame summary for improvement hints."""
    p = _resolve_in_project(path)
    if p is None:
        return {"error": f"path outside project root: {path}"}
    if not p.is_file():
        return {"error": f"not a file: {path}"}
    try:
        content = p.open(encoding="utf-8", errors="replace").read()
    except OSError as e:
        return {"error": str(e)}

    rel = str(p.relative_to(PROJECT_ROOT))

    log = _git("log", "--oneline", "-n", "10", "--", rel)
    recent = [ln for ln in log.stdout.splitlines() if ln] if log.returncode == 0 else []

    blame = _git("blame", "--line-porcelain", rel)
    authors: dict[str, int] = {}
    if blame.returncode == 0:
        for ln in blame.stdout.splitlines():
            if ln.startswith("author "):
                a = ln[len("author "):]
                authors[a] = authors.get(a, 0) + 1

    return {
        "path": str(p),
        "bytes": len(content.encode("utf-8")),
        "focus": focus,
        "content": content,
        "recent_commits_for_file": recent,
        "blame_authors": dict(sorted(authors.items(), key=lambda kv: -kv[1])[:10]),
    }
