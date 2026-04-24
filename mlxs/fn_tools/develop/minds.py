"""Brilliant minds corpus access.

Reads from ~/benchmarks/Work/brilliant_minds/minds/ — 81 historical figures,
each with an IDENTITY.md and optional research_philosophy.md / research_papers.md.

Returned content is intended for injection as a system message to activate
a mind's perspective in the current develop session.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._shared import BRILLIANT_MINDS_ROOT


def _resolve_mind_dir(minds_root: Path, name: str) -> Path | None:
    """Resolve a mind name. Handles short forms: 'shannon' → 'claude_shannon'."""
    norm = name.lower().replace("-", "_").replace(" ", "_")
    exact = minds_root / norm
    if exact.is_dir():
        return exact
    for d in sorted(minds_root.iterdir()):
        if not d.is_dir():
            continue
        if d.name == norm or d.name.endswith(f"_{norm}") or d.name.startswith(f"{norm}_"):
            return d
    return None


def tool_minds(op: str = "list", name: str | None = None, depth: str = "core") -> dict[str, Any]:
    """Brilliant minds corpus access.

    ops:
      list    — list all available minds with a short description
      load    — load a mind's identity for injection as system context (name required)
      search  — search minds by keyword in their IDENTITY.md (name = search term)

    depth (for load):
      core    — IDENTITY.md only
      full    — IDENTITY.md + research_philosophy.md + research_papers.md (when present)
    """
    minds_root = BRILLIANT_MINDS_ROOT / "minds"
    if not minds_root.exists():
        return {"error": f"brilliant_minds corpus not found at {BRILLIANT_MINDS_ROOT}"}

    if op == "list":
        available = sorted(d.name for d in minds_root.iterdir() if d.is_dir() and not d.name.startswith("."))
        results: list[dict[str, str]] = []
        for mind_name in available:
            desc = ""
            identity_file = minds_root / mind_name / "IDENTITY.md"
            if identity_file.exists():
                try:
                    for line in identity_file.read_text(encoding="utf-8", errors="replace").splitlines():
                        stripped = line.strip().lstrip("#").strip()
                        if stripped and len(stripped) > 10 and not stripped.startswith("*"):
                            desc = stripped[:100]
                            break
                except OSError:
                    pass
            results.append({"name": mind_name, "description": desc})
        return {"count": len(results), "minds": results}

    if op == "load":
        if not name:
            return {"error": "name required for op=load"}
        mind_dir = _resolve_mind_dir(minds_root, name)
        if mind_dir is None:
            return {"error": f"mind not found: {name!r}. Use op=list to see available minds."}

        identity_file = mind_dir / "IDENTITY.md"
        if not identity_file.exists():
            return {"error": f"IDENTITY.md not found in {mind_dir.name}"}

        try:
            parts = [identity_file.read_text(encoding="utf-8", errors="replace")]
            files_loaded = ["IDENTITY.md"]
        except OSError as e:
            return {"error": f"could not read IDENTITY.md: {e}"}

        if depth == "full":
            for extra in ("research_philosophy.md", "research_papers.md"):
                ef = mind_dir / extra
                if ef.exists():
                    try:
                        parts.append(ef.read_text(encoding="utf-8", errors="replace"))
                        files_loaded.append(extra)
                    except OSError:
                        pass

        return {
            "mind": mind_dir.name,
            "depth": depth,
            "files_loaded": files_loaded,
            "content": "\n\n---\n\n".join(parts),
            "usage": (
                "Prepend or append this content as a system message to activate the "
                "mind's perspective in the current develop session."
            ),
        }

    if op == "search":
        if not name:
            return {"error": "name (search term) required for op=search"}
        term = name.lower()
        hits: list[dict[str, str]] = []
        for mind_dir in sorted(minds_root.iterdir()):
            if not mind_dir.is_dir() or mind_dir.name.startswith("."):
                continue
            identity_file = mind_dir / "IDENTITY.md"
            if not identity_file.exists():
                continue
            try:
                text = identity_file.read_text(encoding="utf-8", errors="replace")
                idx = text.lower().find(term)
                if idx == -1:
                    continue
                snippet = text[max(0, idx - 40): idx + 120].replace("\n", " ")
                hits.append({"mind": mind_dir.name, "snippet": snippet})
            except OSError:
                continue
        return {"term": name, "count": len(hits), "results": hits}

    return {"error": f"unknown op: {op!r}. Valid: list, load, search"}
