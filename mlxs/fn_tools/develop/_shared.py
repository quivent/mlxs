"""Shared paths, git helpers, and project-scope guards for develop tools."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # repo root (~/mlxs), containing pyproject.toml

# Runtime state lives inside the repo under .mlx/ (gitignored).
DEVELOP_STATE_DIR = PROJECT_ROOT / ".mlx" / "develop"
TASKS_PATH = DEVELOP_STATE_DIR / "tasks.json"
SESSION_PATH = DEVELOP_STATE_DIR / "session.json"
JOURNAL_PATH = DEVELOP_STATE_DIR / "journal.jsonl"


def _resolve_minds_root() -> Path:
    """Locate the brilliant minds corpus.

    Search order:
      1. MLX_MINDS_ROOT env var (explicit override)
      2. <repo>/minds/              (bundled subset, if present)
      3. ~/benchmarks/Work/brilliant_minds  (legacy home location)
    """
    env = os.environ.get("MLX_MINDS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    bundled = PROJECT_ROOT / "minds"
    if bundled.exists():
        return bundled
    return Path(os.path.expanduser("~/benchmarks/Work/brilliant_minds"))


BRILLIANT_MINDS_ROOT = _resolve_minds_root()

MIND_ROOT = Path.home() / ".mlx" / "mind"
BUNDLED_MIND_DIR = Path(__file__).resolve().parents[2] / "mind"  # src/mlxs/mind/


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
