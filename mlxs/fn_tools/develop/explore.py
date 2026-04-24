from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._shared import PROJECT_ROOT, _git


def tool_explore() -> dict[str, Any]:
    """Return a concise structured summary of the project."""
    out: dict[str, Any] = {"root": str(PROJECT_ROOT)}

    try:
        out["top_level"] = [
            {"name": c.name, "type": "dir" if c.is_dir() else "file"}
            for c in sorted(PROJECT_ROOT.iterdir())
            if not c.name.startswith(".")
        ]
    except OSError as e:
        out["top_level_error"] = str(e)

    counts: dict[str, int] = {}
    walked = 0
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in ("node_modules", "__pycache__", "target")
        ]
        for f in filenames:
            ext = Path(f).suffix.lower() or "<none>"
            counts[ext] = counts.get(ext, 0) + 1
            walked += 1
            if walked >= 20000:
                break
        if walked >= 20000:
            break
    out["file_counts"] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:20])

    for fname in ("README.md", "CLAUDE.md"):
        fpath = PROJECT_ROOT / fname
        if fpath.exists():
            try:
                head = "".join(fpath.open(encoding="utf-8", errors="replace").readlines()[:40])
                out[fname.lower().replace(".", "_") + "_head"] = head
            except OSError:
                pass

    log = _git("log", "--oneline", "-n", "15")
    if log.returncode == 0:
        out["recent_commits"] = [ln for ln in log.stdout.splitlines() if ln]

    br = _git("rev-parse", "--abbrev-ref", "HEAD")
    if br.returncode == 0:
        out["branch"] = br.stdout.strip()

    return out
