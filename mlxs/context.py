"""Context management for mlx chat / develop sessions.

A "context" is a markdown file prepended as a system message to a session.
Every file may carry a YAML frontmatter block with fields:
  name, title, source, tokens, richness, description, tags

Search order (first match wins for reads; all merged for listing):
  USER_CONTEXT_DIR         — ~/.mlx/mind/contexts/         user overrides WIN
  BUNDLED_MIND_CONTEXT_DIR — <package>/mind/contexts/      produced by `mlx mind package`
  BUNDLED_CONTEXT_DIR      — <package>/contexts/           committed fallback
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_PKG = Path(__file__).parent
BUNDLED_CONTEXT_DIR      = _PKG / "contexts"
BUNDLED_MIND_CONTEXT_DIR = _PKG / "mind" / "contexts"
USER_CONTEXT_DIR         = Path.home() / ".mlx" / "mind" / "contexts"
DEFAULT_FILE = USER_CONTEXT_DIR / ".default"
STACK_FILE   = USER_CONTEXT_DIR / ".stack"   # ordered JSON array of names

# User overrides come first — edits in ~/.mlx/mind/contexts/ shadow bundled copies.
_CONTEXT_SEARCH_DIRS = (USER_CONTEXT_DIR, BUNDLED_MIND_CONTEXT_DIR, BUNDLED_CONTEXT_DIR)

# Legacy alias so existing callers that reference CONTEXT_DIR keep working
CONTEXT_DIR = USER_CONTEXT_DIR


def ensure_dir() -> None:
    USER_CONTEXT_DIR.mkdir(parents=True, exist_ok=True)


def context_path(name: str) -> Path:
    """Write path for a context — always in user dir (create/edit/remove)."""
    name = name.strip()
    if not name.endswith(".md"):
        name = f"{name}.md"
    return USER_CONTEXT_DIR / name


def list_contexts() -> list[Path]:
    """All *.md context files across all search dirs, deduped by filename."""
    seen: set[str] = set()
    results: list[Path] = []
    for d in _CONTEXT_SEARCH_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.md")):
            if p.name.startswith(".") or p.name in seen:
                continue
            seen.add(p.name)
            results.append(p)
    return results


def read_context(name: str) -> str | None:
    """Read a context by name. Search order: bundled → bundled-mind → user."""
    name = name.strip()
    if not name.endswith(".md"):
        name = f"{name}.md"
    for d in _CONTEXT_SEARCH_DIRS:
        p = d / name
        if p.exists():
            try:
                return p.read_text()
            except OSError:
                pass
    return None


def first_line_title(p: Path) -> str:
    """Return a short title — the first non-empty stripped line of the file."""
    try:
        for line in p.read_text().splitlines():
            s = line.strip().lstrip("#").strip()
            if s:
                return s
    except OSError:
        pass
    return ""


def write_template(p: Path, name: str) -> None:
    """Seed a new context file with a minimal markdown template."""
    p.write_text(
        f"# {name}\n\n"
        "<!-- This block is prepended as a system message to chat/develop sessions.\n"
        "     Replace this with your context — project conventions, persona,\n"
        "     code style, anything you want the model to know. -->\n\n"
    )


def get_default() -> str | None:
    """Name of the default context, or None if not set."""
    if not DEFAULT_FILE.exists():
        return None
    name = DEFAULT_FILE.read_text().strip()
    return name or None


def set_default(name: str | None) -> None:
    """Set or clear the default context name."""
    ensure_dir()
    if name is None:
        DEFAULT_FILE.unlink(missing_ok=True)
    else:
        DEFAULT_FILE.write_text(name.strip() + "\n")


def open_in_editor(p: Path) -> int:
    """Spawn $EDITOR on the given path. Returns exit code."""
    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
    return os.system(f'{editor} "{p}"')


# ── precontext ─────────────────────────────────────────────────────────────────
# A single persistent file that is ALWAYS prepended to every chat session,
# before any named context or default context. Edit it freely — it's yours.

PRECONTEXT_FILE = USER_CONTEXT_DIR / "precontext.md"


def get_precontext() -> str | None:
    """Return the precontext content, or None if the file is absent, empty, or
    contains only the boilerplate template (headings + HTML comments + whitespace).

    The boilerplate would otherwise inject instructions like "This is injected
    before every chat session" into the system prompt, confusing the model into
    treating the context as user-supplied documentation.
    """
    if not PRECONTEXT_FILE.exists():
        return None
    try:
        text = PRECONTEXT_FILE.read_text()
    except OSError:
        return None
    if not text.strip():
        return None
    # Strip HTML comments (possibly multi-line) and markdown-heading-only lines;
    # if nothing substantive remains, treat as empty.
    import re as _re
    stripped = _re.sub(r"<!--.*?-->", "", text, flags=_re.DOTALL)
    meaningful = [
        ln for ln in stripped.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not meaningful:
        return None
    return text.strip()


def set_precontext(text: str | None) -> None:
    """Write or clear the precontext file."""
    ensure_dir()
    if text is None:
        PRECONTEXT_FILE.unlink(missing_ok=True)
    else:
        PRECONTEXT_FILE.write_text(text if text.endswith("\n") else text + "\n")


def precontext_path() -> Path:
    return PRECONTEXT_FILE


# ── context source tracking ────────────────────────────────────────────────────

def resolve_context_source(name: str) -> Path | None:
    """Return the Path of the context file that read_context(name) would return."""
    n = name.strip()
    if not n.endswith(".md"):
        n = f"{n}.md"
    for d in _CONTEXT_SEARCH_DIRS:
        p = d / n
        if p.exists():
            return p
    return None


# ── frontmatter ────────────────────────────────────────────────────────────────
# Each standard-format context carries a small YAML block bracketed by ---
# lines at the top. We parse it ourselves (no PyYAML dep) because only a
# known handful of fields matter.

_FM_FIELDS = {"name", "title", "source", "tokens", "richness", "description", "tags"}


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Return (metadata_dict, body). Missing/invalid frontmatter → ({}, full_text)."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta: dict = {}
    for raw in lines[1:end]:
        if ":" not in raw:
            continue
        k, _, v = raw.partition(":")
        k = k.strip()
        v = v.strip()
        if k not in _FM_FIELDS:
            continue
        # Try JSON-decode for strings/arrays/numbers; fall back to raw.
        try:
            meta[k] = json.loads(v) if v else ""
        except Exception:
            meta[k] = v
    body = "\n".join(lines[end + 1 :])
    # Strip a single leading blank line after the frontmatter block.
    if body.startswith("\n"):
        body = body[1:]
    return meta, body


def read_meta(name: str) -> dict:
    """Return the frontmatter dict (with body-level fallbacks) for a context."""
    text = read_context(name)
    if text is None:
        return {}
    meta, body = parse_frontmatter(text)
    if "tokens" not in meta:
        meta["tokens"] = max(1, len(body) // 4)
    if "description" not in meta:
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                meta["description"] = (s[:140] + "…") if len(s) > 140 else s
                break
        else:
            meta["description"] = ""
    if "title" not in meta:
        meta["title"] = first_line_title(resolve_context_source(name) or Path("/nonexistent"))
    if "name" not in meta:
        meta["name"] = name
    return meta


def read_body(name: str) -> str | None:
    """Return only the body (stripped of frontmatter) of a context."""
    text = read_context(name)
    if text is None:
        return None
    _, body = parse_frontmatter(text)
    return body


# ── stack ──────────────────────────────────────────────────────────────────────
# Ordered list of context names injected as one concatenated system message,
# in the order specified. Falls back to single-default for back-compat.

def get_stack() -> list[str]:
    """Return the current ordered stack of context names. Empty list = no stack."""
    if not STACK_FILE.exists():
        return []
    try:
        data = json.loads(STACK_FILE.read_text())
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def set_stack(names: list[str]) -> None:
    """Overwrite the stack with the given ordered name list."""
    ensure_dir()
    cleaned = [n.strip() for n in names if n and n.strip()]
    if not cleaned:
        STACK_FILE.unlink(missing_ok=True)
    else:
        STACK_FILE.write_text(json.dumps(cleaned, indent=2) + "\n")


def stack_add(name: str, at: int | None = None) -> list[str]:
    """Insert name into the stack at position `at` (default: append). Dedup allowed?
    We dedup: if already present, remove the old entry first so `at` works predictably.
    """
    st = [n for n in get_stack() if n != name]
    if at is None or at >= len(st):
        st.append(name)
    else:
        st.insert(max(0, at), name)
    set_stack(st)
    return st


def stack_remove(name: str) -> list[str]:
    st = [n for n in get_stack() if n != name]
    set_stack(st)
    return st


def stack_clear() -> None:
    STACK_FILE.unlink(missing_ok=True)


def stack_path() -> Path:
    return STACK_FILE


def compose_stack() -> tuple[str, list[dict]]:
    """Concatenate every stack entry's *body* in order, with H2 separators.
    Returns (combined_text, list_of_per_entry_records).
    """
    parts: list[str] = []
    records: list[dict] = []
    for name in get_stack():
        body = read_body(name)
        if body is None:
            records.append({"name": name, "missing": True})
            continue
        meta = read_meta(name)
        tok = meta.get("tokens", max(1, len(body) // 4))
        parts.append(body.rstrip() + "\n")
        records.append({"name": name, "tokens": tok, "title": meta.get("title", "")})
    return ("\n---\n\n".join(parts), records)
