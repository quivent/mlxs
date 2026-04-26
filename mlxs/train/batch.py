"""Non-interactive prompt loop for `--prompts FILE --auto`.

Reads prompts (one per line, # for comments) and runs them sequentially
through the existing REPL machinery without prompting for user input.
Useful for replaying a saved session, scripted runs, or eval sweeps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


def load_prompts(path: Path) -> list[str]:
    """One prompt per line. Lines starting with '#' are comments. Blank lines skipped."""
    out: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            continue
        out.append(line)
    return out
