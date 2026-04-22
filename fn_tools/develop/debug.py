from __future__ import annotations

import re
from typing import Any

from ._shared import PROJECT_ROOT, _git, _resolve_in_project

_STOP_WORDS = {"the", "and", "for", "not", "with", "from", "into", "error", "when", "then"}


def _extract_symbols(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)
    seen: list[str] = []
    for s in raw:
        if s.lower() not in _STOP_WORDS and s not in seen:
            seen.append(s)
    return seen[:10]


def tool_debug(symptom: str, path: str | None = None) -> dict[str, Any]:
    """Collect evidence for a bug symptom: greps + file hits."""
    if not symptom or not symptom.strip():
        return {"error": "symptom required"}

    if path:
        scope = _resolve_in_project(path)
        if scope is None:
            return {"error": f"path outside project root: {path}"}
    else:
        scope = PROJECT_ROOT

    symbols = _extract_symbols(symptom)
    hits: list[dict[str, Any]] = []
    for sym in symbols:
        r = _git("grep", "-nI", "--max-count=5", sym, "--", str(scope))
        if r.returncode != 0 or not r.stdout.strip():
            continue
        found: list[dict[str, str]] = []
        for ln in r.stdout.splitlines()[:10]:
            parts = ln.split(":", 2)
            if len(parts) == 3:
                found.append({"file": parts[0], "line": parts[1], "text": parts[2][:240]})
            else:
                found.append({"raw": ln[:240]})
        hits.append({"symbol": sym, "matches": found})

    literal = _git("grep", "-nI", "--max-count=5", "-F", symptom.strip(), "--", str(scope))
    literal_hits: list[dict[str, str]] = []
    if literal.returncode == 0:
        for ln in literal.stdout.splitlines()[:10]:
            parts = ln.split(":", 2)
            if len(parts) == 3:
                literal_hits.append({"file": parts[0], "line": parts[1], "text": parts[2][:240]})

    return {
        "symptom": symptom,
        "scope": str(scope),
        "extracted_symbols": symbols,
        "symbol_hits": hits,
        "literal_hits": literal_hits,
        "advice": "iterate: narrow symbols, re-call debug with a more specific symptom or path.",
    }
