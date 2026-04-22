"""Persistent default model — stored as a plain text alias in ~/.mlx/default_model.

Read by `mlx serve` (no args) and `mlx chat` / `mlx query` (when no alias given).
Written by `mlx model set <alias>`.
"""

from __future__ import annotations

import os
from pathlib import Path

_FILE = Path(os.path.expanduser("~/.mlx/default_model"))
_FALLBACK = "qwen"


def get() -> str:
    """Return the current default alias (falls back to 'qwen')."""
    try:
        val = _FILE.read_text().strip()
        return val or _FALLBACK
    except OSError:
        return _FALLBACK


def set_(alias: str) -> Path:
    """Set the default alias. Returns the file path written."""
    _FILE.parent.mkdir(parents=True, exist_ok=True)
    _FILE.write_text(alias.strip() + "\n")
    return _FILE


def clear() -> bool:
    """Delete the file. Returns True if it existed."""
    if _FILE.exists():
        _FILE.unlink()
        return True
    return False


def path() -> Path:
    return _FILE
