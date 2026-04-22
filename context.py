"""Context management for mlx chat / develop sessions.

A "context" is a markdown file at `~/.mlx/context/<name>.md` that gets
prepended to a chat session as a system message. Discovery is by filesystem
scan (no registry file).

Used by `mlx context` (cli.py::_cmd_context) and auto-injected by `mlx chat`
when a default context is set.
"""

from __future__ import annotations

import os
from pathlib import Path

CONTEXT_DIR = Path.home() / ".mlx/context"
DEFAULT_FILE = CONTEXT_DIR / ".default"


def ensure_dir() -> None:
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)


def context_path(name: str) -> Path:
    """Resolve a context name to a file path. Adds `.md` if missing."""
    name = name.strip()
    if not name.endswith(".md"):
        name = f"{name}.md"
    return CONTEXT_DIR / name


def list_contexts() -> list[Path]:
    """All `*.md` context files, alphabetically. Excludes the dotfile default."""
    if not CONTEXT_DIR.exists():
        return []
    return sorted(p for p in CONTEXT_DIR.glob("*.md") if not p.name.startswith("."))


def read_context(name: str) -> str | None:
    p = context_path(name)
    if not p.exists():
        return None
    return p.read_text()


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
