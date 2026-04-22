"""Mind — persistent filesystem database for model memory.

Root: ~/.mlx/mind/
Namespaces (subdirectories):
  chats/      saved conversations (markdown or JSONL)
  contexts/   user context blocks (~/.mlx/mind/contexts/)
  docs/       documents written for or by specific minds (docs/<mind>/ subtrees allowed)
  protocols/  behavioral procedures
  doctrines/  persistent beliefs and accumulated principles
  notes/      ad-hoc notes
  minds/      local extensions to the brilliant_minds corpus
  tools/      user LLM-callable tools (~/.mlx/mind/tools/)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._shared import BUNDLED_MIND_DIR, MIND_ROOT

VALID_NAMESPACES = frozenset({"chats", "contexts", "docs", "protocols", "doctrines", "notes", "minds", "tools"})
_TEXT_SUFFIXES = frozenset({".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ""})
_ROOTS = (MIND_ROOT, BUNDLED_MIND_DIR)  # user wins; bundled is fallback


def _ensure(namespace: str | None = None) -> Path:
    target = MIND_ROOT / namespace if namespace else MIND_ROOT
    target.mkdir(parents=True, exist_ok=True)
    return target


def _resolve(namespace: str, name: str, ext: str = "md") -> Path:
    _ensure(namespace)
    return MIND_ROOT / namespace / (name if "." in Path(name).name else f"{name}.{ext}")


def _index_path() -> Path:
    return MIND_ROOT / "index.json"


def _load_index() -> list[dict]:
    p = _index_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return []


def _upsert_index(namespace: str, name: str, path: Path) -> None:
    entries = _load_index()
    rel = str(path.relative_to(MIND_ROOT))
    entries = [e for e in entries if e.get("path") != rel]
    entries.append({
        "namespace": namespace,
        "name": name,
        "path": rel,
        "size": path.stat().st_size if path.exists() else 0,
        "updated": datetime.now(timezone.utc).isoformat(),
    })
    _ensure()
    _index_path().write_text(json.dumps(entries, indent=2))


def _drop_index(path: Path) -> None:
    entries = _load_index()
    rel = str(path.relative_to(MIND_ROOT))
    entries = [e for e in entries if e.get("path") != rel]
    _index_path().write_text(json.dumps(entries, indent=2))


def tool_mind(
    op: str = "list",
    namespace: str = "",
    name: str = "",
    content: str = "",
    query: str = "",
    ext: str = "md",
) -> dict[str, Any]:
    """Persistent memory database for model-authored content.

    Ops:
      namespaces — list namespaces with file counts
      list       — list files (namespace optional; omit to list all namespaces)
      read       — read a file (namespace + name required)
      write      — write a file; creates or overwrites (namespace + name + content)
      append     — append to a file, auto-creating (namespace + name + content)
      delete     — delete a file (namespace + name required)
      search     — full-text search across all namespaces (query required)

    Namespaces: chats, contexts, docs, protocols, doctrines, notes, minds
    Docs subtrees: use name like 'shannon/note' to organise within docs/.
    """
    _ensure()

    if op == "namespaces":
        result = []
        for ns in sorted(VALID_NAMESPACES):
            count = sum(
                sum(1 for f in (r / ns).rglob("*") if f.is_file())
                for r in _ROOTS if (r / ns).exists()
            )
            result.append({"namespace": ns, "files": count})
        return {"root": str(MIND_ROOT), "namespaces": result}

    if op == "list":
        if not namespace:
            return tool_mind(op="namespaces")
        seen: set[str] = set()
        entries = []
        for root in _ROOTS:
            ns_dir = root / namespace
            if not ns_dir.exists():
                continue
            for f in sorted(ns_dir.rglob("*")):
                if not f.is_file() or f.name.startswith("."):
                    continue
                try:
                    rel = str(f.relative_to(ns_dir))
                    if rel not in seen:
                        seen.add(rel)
                        entries.append({"name": rel, "size": f.stat().st_size})
                except (OSError, ValueError):
                    pass
        return {"namespace": namespace, "count": len(entries), "files": entries}

    if op == "read":
        if not namespace or not name:
            return {"error": "namespace and name required for op=read"}
        for root in _ROOTS:
            p = root / namespace / (name if "." in Path(name).name else f"{name}.{ext}")
            if not p.exists():
                for candidate in (root / namespace).glob(f"{name}*") if (root / namespace).exists() else []:
                    if candidate.is_file():
                        p = candidate
                        break
            if p.exists():
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                    return {
                        "namespace": namespace,
                        "name": name,
                        "path": str(p.relative_to(root)),
                        "content": text,
                        "size": len(text),
                    }
                except OSError as e:
                    return {"error": str(e)}
        return {"error": f"not found: {namespace}/{name}"}

    if op == "write":
        if not namespace or not name:
            return {"error": "namespace and name required for op=write"}
        p = _resolve(namespace, name, ext)
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.write_text(content or "", encoding="utf-8")
            _upsert_index(namespace, name, p)
            return {
                "ok": True,
                "namespace": namespace,
                "name": name,
                "path": str(p.relative_to(MIND_ROOT)),
                "bytes": len((content or "").encode()),
            }
        except OSError as e:
            return {"error": str(e)}

    if op == "append":
        if not namespace or not name:
            return {"error": "namespace and name required for op=append"}
        if not content:
            return {"error": "content required for op=append"}
        p = _resolve(namespace, name, ext)
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            existing = p.read_text(encoding="utf-8") if p.exists() else ""
            sep = "\n" if existing and not existing.endswith("\n") else ""
            merged = existing + sep + content
            p.write_text(merged, encoding="utf-8")
            _upsert_index(namespace, name, p)
            return {
                "ok": True,
                "namespace": namespace,
                "name": name,
                "path": str(p.relative_to(MIND_ROOT)),
                "total_bytes": len(merged.encode()),
            }
        except OSError as e:
            return {"error": str(e)}

    if op == "delete":
        if not namespace or not name:
            return {"error": "namespace and name required for op=delete"}
        p = _resolve(namespace, name, ext)
        if not p.exists():
            return {"error": f"not found: {namespace}/{name}"}
        try:
            p.unlink()
            _drop_index(p)
            return {"ok": True, "deleted": str(p.relative_to(MIND_ROOT))}
        except OSError as e:
            return {"error": str(e)}

    if op == "search":
        if not query:
            return {"error": "query required for op=search"}
        term = query.lower()
        hits: list[dict] = []
        seen_paths: set[str] = set()
        for root in _ROOTS:
            if not root.exists():
                continue
            for f in sorted(root.rglob("*")):
                if not f.is_file() or f.name.startswith(".") or f.suffix not in _TEXT_SUFFIXES:
                    continue
                try:
                    rel = f.relative_to(root)
                    rel_str = str(rel)
                    if rel_str in seen_paths:
                        continue
                    seen_paths.add(rel_str)
                    text = f.read_text(encoding="utf-8", errors="replace")
                    idx = text.lower().find(term)
                    if idx == -1:
                        continue
                    snippet = text[max(0, idx - 60): idx + 160].replace("\n", " ").strip()
                    hits.append({
                        "path": rel_str,
                        "namespace": rel.parts[0] if len(rel.parts) > 1 else "",
                        "snippet": snippet,
                    })
                except OSError:
                    continue
        return {"query": query, "count": len(hits), "results": hits}

    return {"error": f"unknown op: {op!r}. Valid: namespaces, list, read, write, append, delete, search"}
