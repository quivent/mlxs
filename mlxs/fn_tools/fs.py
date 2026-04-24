"""Filesystem tools — callable by LLMs via OpenAI-compatible tool use.

Each function returns a JSON-serializable dict so the tool runner can hand the
result straight back to the model as a tool message.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

_READ_MAX_BYTES = 1_000_000      # 1 MB per read
_WRITE_MAX_BYTES = 5_000_000     # 5 MB per write
_FIND_MAX_RESULTS = 500
_GREP_MAX_MATCHES = 200
_REFUSED_ROOTS = ("/System", "/private/var/db", "/usr/bin", "/usr/sbin", "/sbin")


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path)).resolve()


def _guard_write(p: Path) -> None:
    s = str(p)
    for r in _REFUSED_ROOTS:
        if s.startswith(r):
            raise PermissionError(f"write refused: {s} is under protected root {r}")


def tool_ls(path: str = ".", hidden: bool = False) -> dict[str, Any]:
    """List entries in a directory. `hidden=True` includes dotfiles."""
    p = _expand(path)
    if not p.exists():
        return {"error": f"path not found: {path}"}
    if not p.is_dir():
        return {"error": f"not a directory: {path}"}

    entries = []
    for child in sorted(p.iterdir()):
        if child.name.startswith(".") and not hidden:
            continue
        try:
            st = child.stat()
            entries.append({
                "name": child.name,
                "type": "dir" if child.is_dir() else "file",
                "size": st.st_size,
            })
        except OSError as e:
            entries.append({"name": child.name, "error": str(e)})
    return {"path": str(p), "count": len(entries), "entries": entries}


def tool_find(pattern: str, root: str = ".", max_results: int = 100) -> dict[str, Any]:
    """Find files whose name matches a glob (e.g. '*.py' or '**/test_*.ts').

    Non-recursive unless the pattern contains '**'.
    """
    base = _expand(root)
    if not base.exists():
        return {"error": f"root not found: {root}"}

    limit = min(max_results, _FIND_MAX_RESULTS)
    matches: list[str] = []
    walker = base.rglob(pattern.replace("**/", "", 1)) if "**" in pattern else base.glob(pattern)
    for m in walker:
        matches.append(str(m))
        if len(matches) >= limit:
            break

    # Fallback: if glob returned nothing and pattern has no glob chars,
    # do a substring match across the tree
    if not matches and not any(c in pattern for c in "*?["):
        for dirpath, _, files in os.walk(base):
            for f in files:
                if pattern in f:
                    matches.append(os.path.join(dirpath, f))
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

    return {
        "root": str(base), "pattern": pattern,
        "count": len(matches), "truncated": len(matches) >= limit,
        "matches": matches,
    }


def tool_grep(pattern: str, path: str = ".", case_insensitive: bool = False,
              max_matches: int = 50, include: str | None = None) -> dict[str, Any]:
    """Search file contents for a regex pattern under `path`.

    `include` is an optional glob filter on filenames (e.g. '*.py').
    """
    base = _expand(path)
    if not base.exists():
        return {"error": f"path not found: {path}"}

    try:
        flags = re.IGNORECASE if case_insensitive else 0
        rx = re.compile(pattern, flags)
    except re.error as e:
        return {"error": f"bad regex: {e}"}

    limit = min(max_matches, _GREP_MAX_MATCHES)
    results: list[dict] = []
    files = [base] if base.is_file() else [f for f in base.rglob("*") if f.is_file()]
    for f in files:
        if include and not fnmatch.fnmatch(f.name, include):
            continue
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    if rx.search(line):
                        results.append({
                            "file": str(f), "line": lineno,
                            "text": line.rstrip("\n")[:500],
                        })
                        if len(results) >= limit:
                            break
        except OSError:
            continue
        if len(results) >= limit:
            break

    return {
        "pattern": pattern, "path": str(base),
        "count": len(results), "truncated": len(results) >= limit,
        "matches": results,
    }


def tool_read(path: str, offset: int = 0, limit: int = 200) -> dict[str, Any]:
    """Read a text file. Returns up to `limit` lines starting at `offset` (0-indexed)."""
    p = _expand(path)
    if not p.exists():
        return {"error": f"path not found: {path}"}
    if not p.is_file():
        return {"error": f"not a file: {path}"}
    if p.stat().st_size > _READ_MAX_BYTES:
        return {"error": f"file too large ({p.stat().st_size} bytes, max {_READ_MAX_BYTES})"}

    try:
        with open(p, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as e:
        return {"error": str(e)}

    end = min(offset + limit, len(lines))
    return {
        "path": str(p),
        "total_lines": len(lines),
        "offset": offset,
        "returned": end - offset,
        "content": "".join(lines[offset:end]),
    }


def tool_write(path: str, content: str, append: bool = False) -> dict[str, Any]:
    """Write text to a file. `append=True` appends; otherwise overwrites."""
    if len(content.encode("utf-8")) > _WRITE_MAX_BYTES:
        return {"error": f"content too large (max {_WRITE_MAX_BYTES} bytes)"}

    p = _expand(path)
    try:
        _guard_write(p)
    except PermissionError as e:
        return {"error": str(e)}

    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    try:
        with open(p, mode, encoding="utf-8") as fh:
            fh.write(content)
    except OSError as e:
        return {"error": str(e)}
    return {
        "path": str(p),
        "bytes": len(content.encode("utf-8")),
        "mode": "appended" if append else "overwrote",
    }
