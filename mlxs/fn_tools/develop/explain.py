from __future__ import annotations

import re
from typing import Any

from ._shared import _resolve_in_project, PROJECT_ROOT

_LINES_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


def _parse_lines(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    m = _LINES_RE.match(spec)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if a < 1 or b < a:
        return None
    return a, b


def tool_explain(path: str, lines: str | None = None, context: int = 5) -> dict[str, Any]:
    """Return code from `path` (optionally lines A-B) with surrounding context."""
    p = _resolve_in_project(path)
    if p is None:
        return {"error": f"path outside project root: {path}"}
    if not p.is_file():
        return {"error": f"not a file: {path}"}
    try:
        all_lines = p.open(encoding="utf-8", errors="replace").readlines()
    except OSError as e:
        return {"error": str(e)}

    total = len(all_lines)
    rng = _parse_lines(lines)
    if rng is None:
        start, end = 1, total
        ctx_start, ctx_end = start, end
    else:
        a, b = rng
        start = max(1, a)
        end = min(total, b)
        ctx_start = max(1, start - context)
        ctx_end = min(total, end + context)

    return {
        "path": str(p),
        "total_lines": total,
        "range": {"start": start, "end": end},
        "context_range": {"start": ctx_start, "end": ctx_end},
        "body": "".join(all_lines[start - 1:end]),
        "context": "".join(all_lines[ctx_start - 1:ctx_end]),
    }
