"""`_serve_bg` — prompt for a model alias and launch `mlx serve` in the
background, staying inside curses. Pulled out of the monolith because
it's a self-contained flow with its own layout."""
from __future__ import annotations

import curses
import shutil
import subprocess
from pathlib import Path

from .capture import _output_overlay
from .core import _cp, _safe_addstr, _C_HEADER, _C_DIM


def _mlx(*args: str) -> list[str]:
    found = shutil.which("mlx")
    return [found if found else "mlx", *args]


def _serve_bg(win) -> None:
    """Prompt for model alias, launch serve in background, stay in TUI."""
    from .chat import _get_line_input  # lazy: chat also owns the input helper

    max_y, max_x = win.getmaxyx()
    oy = max_y // 2 - 1
    ox = max(2, max_x // 4)
    ow = max_x - ox * 2

    win.erase()
    _safe_addstr(win, oy,     ox, "Start server".center(ow), _cp(_C_HEADER) | curses.A_BOLD)
    _safe_addstr(win, oy + 1, ox, "─" * ow, _cp(_C_DIM) | curses.A_DIM)
    _safe_addstr(win, oy + 2, ox, " Leave blank to cancel.", _cp(_C_DIM))
    win.refresh()

    model = _get_line_input(win, oy + 3, ox, ow - 1, " model alias: ")
    if not model or not model.strip():
        return

    try:
        log_dir = Path.home() / ".mlx" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"serve-{model.strip()}.log"
        with open(log_path, "a") as lf:
            subprocess.Popen(
                _mlx("serve", model.strip()),
                stdout=lf, stderr=lf,
                start_new_session=True,
            )
        _output_overlay(win, "serve launched",
                        [f"Server starting: {model.strip()}",
                         f"Log: {log_path}",
                         "",
                         "It will appear in SERVERS once it's up.",
                         "Press r to refresh now."])
    except Exception as e:
        _output_overlay(win, "serve error", [str(e)])
