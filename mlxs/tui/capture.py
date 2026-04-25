"""Sidebar command output — both flavors.

  _run_capture         — legacy full-screen scrollable overlay; used for
                         error paths (e.g. serve failures) where blocking
                         the UI is appropriate.
  _run_capture_inline  — populates cfg.capture_buffer so the main pane
                         renders the output in place of the context view
                         (the path Enter-on-sidebar takes now).
  _draw_capture_output — the inline renderer, uses glow via _render_markdown.
  _output_overlay      — scrollable pager used by _run_capture and by a
                         handful of error paths in chat / serve.
"""
from __future__ import annotations

import curses
import subprocess
from typing import TYPE_CHECKING

from .core import _cp, _safe_addstr, _C_HEADER, _C_FOOTER, _C_DIM, _C_CYAN
from .markdown import _render_markdown, _draw_md_segments

if TYPE_CHECKING:
    from .main import TuiConfig


def _output_overlay(win, title: str, lines: list[str]) -> None:
    """Full-screen scrollable output pane. q / ESC / Enter to dismiss."""
    scroll = 0
    win.nodelay(False)
    while True:
        max_y, max_x = win.getmaxyx()
        vis = max_y - 2
        win.erase()
        hdr = f" {title} "
        try:
            win.addstr(0, 0, hdr[:max_x - 1].ljust(max_x - 1), _cp(_C_HEADER) | curses.A_BOLD)
        except curses.error:
            pass
        for i, line in enumerate(lines[scroll: scroll + vis]):
            _safe_addstr(win, i + 1, 0, line, 0)
        total = len(lines)
        end   = min(scroll + vis, total)
        ftr   = f" q/ESC close   ↑↓ PgUp/Dn scroll   {scroll + 1}–{end}/{total} "
        try:
            win.addstr(max_y - 1, 0, ftr[:max_x - 1], _cp(_C_FOOTER) | curses.A_BOLD)
        except curses.error:
            pass
        win.refresh()
        ch = win.getch()
        if ch in (ord("q"), ord("Q"), 27, ord("\n"), ord("\r")):
            break
        elif ch in (curses.KEY_UP, ord("k")):
            scroll = max(0, scroll - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            scroll = min(max(0, total - vis), scroll + 1)
        elif ch == curses.KEY_PPAGE:
            scroll = max(0, scroll - vis)
        elif ch == curses.KEY_NPAGE:
            scroll = min(max(0, total - vis), scroll + vis)
        elif ch == curses.KEY_RESIZE:
            curses.resizeterm(*win.getmaxyx())
    win.nodelay(True)
    win.erase()


def _run_capture(win, argv: list[str], title: str) -> None:
    """Run command, capture output, show in overlay — never leaves curses."""
    _safe_addstr(win, win.getmaxyx()[0] // 2, 2, f"running {title}…", _cp(_C_DIM))
    win.refresh()
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        out = res.stdout + res.stderr
    except subprocess.TimeoutExpired:
        out = f"[timed out after 30 s]\n\nCommand: {' '.join(argv)}"
    except Exception as e:
        out = f"[error: {e}]\n\nCommand: {' '.join(argv)}"
    lines = out.splitlines() or ["(no output)"]
    _output_overlay(win, title, lines)


def _run_capture_inline(cfg: "TuiConfig", argv: list[str], title: str) -> None:
    """Run command, store output in cfg.capture_buffer for inline rendering.
    Replaces the previous buffer if any. Safe to call repeatedly — the
    right pane picks up the new text on the next render tick."""
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        out = res.stdout + res.stderr
    except subprocess.TimeoutExpired:
        out = f"[timed out after 30 s]\n\nCommand: {' '.join(argv)}"
    except Exception as e:
        out = f"[error: {e}]\n\nCommand: {' '.join(argv)}"
    cfg.capture_buffer = {
        "title": title,
        "text": out or "(no output)",
        "scroll": 0,
    }


def _draw_capture_output(win, buf: dict, body_start: int, prev_x: int,
                          prev_w: int, max_y: int) -> None:
    """Render a sidebar-command's captured output inline via glow."""
    title = f" {buf.get('title', 'capture')}  [esc=dismiss] "
    _safe_addstr(win, body_start, prev_x, title[:prev_w],
                 _cp(_C_CYAN) | curses.A_BOLD)

    text = buf.get("text", "") or "(no output)"
    wrapped = _render_markdown(text, prev_w)
    scroll = max(0, int(buf.get("scroll", 0)))
    r = body_start + 1
    for segments in wrapped[scroll:]:
        if r >= max_y - 1:
            break
        _draw_md_segments(win, r, prev_x, prev_w, segments)
        r += 1

    total = len(wrapped)
    vis_h = max_y - 1 - body_start - 1
    if total > vis_h:
        pct = f" {scroll + 1}/{total} ↕ "
        _safe_addstr(win, max_y - 2, prev_x + prev_w - len(pct), pct,
                     _cp(_C_DIM))
