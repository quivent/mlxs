"""Primitives shared by every other TUI submodule: focus constants,
color pairs, safe drawing helpers, text wrapping.

Kept deliberately small so `markdown.py`, `panels/*.py`, `capture.py`
etc. can import from here without pulling the whole package.
"""
from __future__ import annotations

import curses
import textwrap


# ── focus states (which panel owns keyboard input) ────────────────────────────

FOCUS_SIDEBAR  = 0
FOCUS_CONTEXTS = 1
FOCUS_DOCS     = 2


# ── color pair indices (see _init_colors for their fg/bg pairings) ───────────
# Dynamic pairs for glow-rendered markdown start at markdown._PAIR_BASE = 32.

_C_HEADER  = 1
_C_FOOTER  = 2
_C_GREEN   = 3
_C_RED     = 4
_C_YELLOW  = 5
_C_DIM     = 6
_C_CYAN    = 7
_C_BAR_ON  = 8
_C_BAR_OFF = 9
_C_SIDEBAR = 10
_C_SEL     = 11   # focused selection
_C_UNFOCUS = 12   # unfocused selection
_C_HDR_SEC = 13   # sidebar section header
_C_CHECK   = 14   # [x] checked


def _init_colors() -> None:
    """Set up all static color pairs and clear any leftover dynamic pairs.
    Called from main.run() and again on SIGWINCH so resize doesn't leak
    stale glow-pair allocations."""
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(_C_HEADER,  curses.COLOR_WHITE,  curses.COLOR_BLUE)
    curses.init_pair(_C_FOOTER,  curses.COLOR_WHITE,  curses.COLOR_BLACK)
    curses.init_pair(_C_GREEN,   curses.COLOR_GREEN,  -1)
    curses.init_pair(_C_RED,     curses.COLOR_RED,    -1)
    curses.init_pair(_C_YELLOW,  curses.COLOR_YELLOW, -1)
    curses.init_pair(_C_DIM,     curses.COLOR_WHITE,  -1)
    curses.init_pair(_C_CYAN,    curses.COLOR_CYAN,   -1)
    curses.init_pair(_C_BAR_ON,  curses.COLOR_GREEN,  -1)
    curses.init_pair(_C_BAR_OFF, curses.COLOR_BLACK,  -1)
    curses.init_pair(_C_SIDEBAR, curses.COLOR_WHITE,  curses.COLOR_BLACK)
    curses.init_pair(_C_SEL,     curses.COLOR_BLACK,  curses.COLOR_CYAN)
    curses.init_pair(_C_UNFOCUS, curses.COLOR_CYAN,   curses.COLOR_BLACK)
    curses.init_pair(_C_HDR_SEC, curses.COLOR_CYAN,   curses.COLOR_BLACK)
    curses.init_pair(_C_CHECK,   curses.COLOR_GREEN,  -1)
    # Reset any previous glow/markdown pair allocations.
    from .markdown import _reset_dynamic_pairs
    _reset_dynamic_pairs()


def _cp(idx: int) -> int:
    return curses.color_pair(idx)


# ── drawing helpers ───────────────────────────────────────────────────────────

def _bar(frac: float, width: int) -> tuple[str, str]:
    fill = max(0, min(width, int(round(frac * width))))
    return "█" * fill, "░" * (width - fill)


def _safe_addstr(win, y: int, x: int, text: str, attr: int = 0) -> None:
    """Clip-and-write: never raises curses.error at screen edges."""
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x < 0 or x >= max_x:
        return
    avail = max_x - x - 1
    if avail <= 0:
        return
    try:
        win.addstr(y, x, text[:avail], attr)
    except curses.error:
        pass


def _hline(win, y: int, x0: int, width: int) -> None:
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y:
        return
    w = min(width, max_x - x0 - 1)
    try:
        win.addstr(y, x0, "─" * max(0, w), _cp(_C_DIM) | curses.A_DIM)
    except curses.error:
        pass


def _wrap_lines(lines: list[str], width: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append("")
        elif len(line) <= width:
            out.append(line)
        else:
            out.extend(textwrap.wrap(line, width) or [""])
    return out
