"""Shared paths, git helpers, and project-scope guards for develop tools."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]  # .../mlx-fork
DEVELOP_STATE_DIR = Path(os.path.expanduser("~/.mlx/develop"))
TASKS_PATH = DEVELOP_STATE_DIR / "tasks.json"
SESSION_PATH = DEVELOP_STATE_DIR / "session.json"
JOURNAL_PATH = DEVELOP_STATE_DIR / "journal.jsonl"
BRILLIANT_MINDS_ROOT = Path(os.path.expanduser("~/benchmarks/Work/brilliant_minds"))


def _ensure_state_dir() -> None:
    DEVELOP_STATE_DIR.mkdir(parents=True, exist_ok=True)


def _inside_project(p: Path) -> bool:
    try:
        p.resolve().relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


def _resolve_in_project(path: str) -> Path | None:
    """Resolve a path against the project root. Returns None if outside."""
    pth = Path(path)
    if not pth.is_absolute():
        pth = PROJECT_ROOT / pth
    pth = pth.resolve()
    return pth if _inside_project(pth) else None


def _git(*args: str, cwd: Path = PROJECT_ROOT, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=check,
    )


def _git_out(*args: str) -> str:
    return _git(*args).stdout.strip()
