"""Context management for mlx chat / develop sessions.

A "context" is a markdown file prepended as a system message to a session.

Search order (first match wins for reads; all merged for listing):
  BUNDLED_CONTEXT_DIR      — <package>/contexts/          committed, ships with repo
  BUNDLED_MIND_CONTEXT_DIR — <package>/mind/contexts/     produced by `mlx mind package`
  USER_CONTEXT_DIR         — ~/.mlx/mind/contexts/         user additions and overrides
"""

from __future__ import annotations

import os
from pathlib import Path

_PKG = Path(__file__).parent
BUNDLED_CONTEXT_DIR      = _PKG / "contexts"
BUNDLED_MIND_CONTEXT_DIR = _PKG / "mind" / "contexts"
USER_CONTEXT_DIR         = Path.home() / ".mlx" / "mind" / "contexts"
DEFAULT_FILE = USER_CONTEXT_DIR / ".default"

_CONTEXT_SEARCH_DIRS = (BUNDLED_CONTEXT_DIR, BUNDLED_MIND_CONTEXT_DIR, USER_CONTEXT_DIR)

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
    """Return the precontext content, or None if the file is absent or empty."""
    if not PRECONTEXT_FILE.exists():
        return None
    try:
        text = PRECONTEXT_FILE.read_text()
        return text.strip() or None
    except OSError:
        return None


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
