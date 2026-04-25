"""Glow markdown renderer + ANSI → curses color bridge.

Dependencies on siblings: `_cp`, the `_C_*` fallback color constants,
and `_safe_addstr` live in `.core`. The rest of this module is
self-contained — no runtime dependency on the main loop.

Public-ish API (used by panels):
  _render_markdown(text, width) → list[list[(segment, attr)]]
  _draw_md_segments(win, row, col, width, segments)
  _reset_dynamic_pairs()   — called from _init_colors on (re)init

Kept as underscored names to match the pre-split callsites verbatim.
"""
from __future__ import annotations

import curses
import os
import re
import shutil
import subprocess
from pathlib import Path

from .core import _cp, _C_CYAN, _C_YELLOW, _C_DIM, _C_GREEN, _safe_addstr


# ── dynamic color-pair allocator ──────────────────────────────────────────────

_PAIR_BASE = 32
_DYN_PAIRS: dict[tuple[int, int], int] = {}
_DYN_PAIR_NEXT = _PAIR_BASE


def _reset_dynamic_pairs() -> None:
    global _DYN_PAIRS, _DYN_PAIR_NEXT
    _DYN_PAIRS = {}
    _DYN_PAIR_NEXT = _PAIR_BASE


def _quantize_256(c: int) -> int:
    """Map an xterm-256 color index (0..255) to one of the 8 curses COLOR_*
    constants. Loses precision but works on any terminal."""
    base = [
        curses.COLOR_BLACK, curses.COLOR_RED,     curses.COLOR_GREEN,
        curses.COLOR_YELLOW, curses.COLOR_BLUE,   curses.COLOR_MAGENTA,
        curses.COLOR_CYAN,   curses.COLOR_WHITE,
    ]
    if c < 0:
        return -1
    if c < 16:
        return base[c % 8]
    if c < 232:
        idx = c - 16
        r = (idx // 36) % 6
        g = (idx //  6) % 6
        b =  idx        % 6
        if r == g == b:
            return curses.COLOR_WHITE if r >= 3 else curses.COLOR_BLACK
        if r >= 3 and g >= 3 and b < 2:
            return curses.COLOR_YELLOW
        if r >= 3 and b >= 3 and g < 2:
            return curses.COLOR_MAGENTA
        if g >= 3 and b >= 3 and r < 2:
            return curses.COLOR_CYAN
        if r > g and r > b:
            return curses.COLOR_RED
        if g > r and g > b:
            return curses.COLOR_GREEN
        if b > r and b > g:
            return curses.COLOR_BLUE
        return curses.COLOR_WHITE
    return curses.COLOR_BLACK if c < 240 else curses.COLOR_WHITE


def _ensure_pair(fg256: int, bg256: int) -> int:
    """Return a curses color_pair index for (fg, bg) given as xterm-256
    indices. -1 means 'default'. Returns 0 when pairs are exhausted or
    when called outside initscr() (smoke-test / import path)."""
    global _DYN_PAIR_NEXT
    key = (fg256, bg256)
    cached = _DYN_PAIRS.get(key)
    if cached is not None:
        return cached
    try:
        _max_pairs = curses.COLOR_PAIRS
    except AttributeError:
        _max_pairs = 64
    if _DYN_PAIR_NEXT >= min(_max_pairs, 250):
        return 0
    fg = _quantize_256(fg256) if fg256 >= 0 else -1
    bg = _quantize_256(bg256) if bg256 >= 0 else -1
    try:
        curses.init_pair(_DYN_PAIR_NEXT, fg, bg)
    except (curses.error, ValueError):
        return 0
    _DYN_PAIRS[key] = _DYN_PAIR_NEXT
    idx = _DYN_PAIR_NEXT
    _DYN_PAIR_NEXT += 1
    return idx


# ── ANSI-colored markdown rendering via glow ─────────────────────────────────

_ANSI_SGR = re.compile(r"\x1b\[([0-9;]*)m")
_GLOW_CACHE: "dict[tuple[int, int], list[list[tuple[str, int]]]]" = {}
_GLOW_CACHE_MAX = 64
_GLOW_PATH: str | None = None


def _glow_path() -> str | None:
    global _GLOW_PATH
    if _GLOW_PATH is not None:
        return _GLOW_PATH or None
    found = shutil.which("glow") or ""
    if not found:
        candidate = Path.home() / "go" / "bin" / "glow"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            found = str(candidate)
    _GLOW_PATH = found
    return _GLOW_PATH or None


def _parse_ansi_line(line: str) -> list[tuple[str, int]]:
    """Split one line of ANSI-escaped text into (text, curses_attr) segments."""
    segments: list[tuple[str, int]] = []
    pos = 0
    fg = -1
    bg = -1
    flags = 0
    for m in _ANSI_SGR.finditer(line):
        if m.start() > pos:
            text = line[pos:m.start()]
            if text:
                segments.append((text, _cp(_ensure_pair(fg, bg)) | flags))
        raw = m.group(1)
        params = [int(p) for p in raw.split(";") if p] if raw else [0]
        i = 0
        while i < len(params):
            p = params[i]
            if p == 0:
                fg, bg, flags = -1, -1, 0
            elif p == 1:
                flags |= curses.A_BOLD
            elif p == 2:
                flags |= curses.A_DIM
            elif p == 3:
                flags |= curses.A_REVERSE
            elif p == 4:
                flags |= curses.A_UNDERLINE
            elif p == 22:
                flags &= ~(curses.A_BOLD | curses.A_DIM)
            elif p == 23:
                flags &= ~curses.A_REVERSE
            elif p == 24:
                flags &= ~curses.A_UNDERLINE
            elif 30 <= p <= 37:
                fg = p - 30
            elif p == 38 and i + 2 < len(params) and params[i + 1] == 5:
                fg = params[i + 2]; i += 2
            elif p == 38 and i + 4 < len(params) and params[i + 1] == 2:
                r, g, b = params[i + 2], params[i + 3], params[i + 4]
                fg = 16 + 36 * (r * 5 // 255) + 6 * (g * 5 // 255) + (b * 5 // 255)
                i += 4
            elif p == 39:
                fg = -1
            elif 40 <= p <= 47:
                bg = p - 40
            elif p == 48 and i + 2 < len(params) and params[i + 1] == 5:
                bg = params[i + 2]; i += 2
            elif p == 48 and i + 4 < len(params) and params[i + 1] == 2:
                r, g, b = params[i + 2], params[i + 3], params[i + 4]
                bg = 16 + 36 * (r * 5 // 255) + 6 * (g * 5 // 255) + (b * 5 // 255)
                i += 4
            elif p == 49:
                bg = -1
            elif 90 <= p <= 97:
                fg = (p - 90) + 8
            elif 100 <= p <= 107:
                bg = (p - 100) + 8
            i += 1
        pos = m.end()
    if pos < len(line):
        text = line[pos:]
        if text:
            segments.append((text, _cp(_ensure_pair(fg, bg)) | flags))
    return segments


def _fallback_md_line(line: str) -> list[tuple[str, int]]:
    """Per-line heuristic used when glow is missing or fails."""
    stripped = line.lstrip()
    if stripped.startswith("# "):
        attr = _cp(_C_CYAN) | curses.A_BOLD
    elif stripped.startswith("## "):
        attr = _cp(_C_YELLOW) | curses.A_BOLD
    elif stripped.startswith("### "):
        attr = _cp(_C_DIM) | curses.A_BOLD
    elif stripped.startswith(("- ", "* ", "> ", "• ", "│")):
        attr = _cp(_C_DIM)
    elif stripped.startswith("```"):
        attr = _cp(_C_GREEN)
    elif stripped.startswith("|"):
        attr = _cp(_C_DIM)
    else:
        attr = 0
    return [(line, attr)]


def _render_markdown(text: str, width: int) -> list[list[tuple[str, int]]]:
    """Render `text` as markdown for curses. Cached by (hash(text), width).
    Falls back to the per-line heuristic when glow is unavailable."""
    if not text or not text.strip():
        return [[]]
    width = max(20, int(width))
    key = (hash(text), width)
    cached = _GLOW_CACHE.get(key)
    if cached is not None:
        return cached

    glow = _glow_path()
    rendered: list[list[tuple[str, int]]] | None = None
    if glow:
        try:
            proc = subprocess.run(
                [glow, "-s", "dark", "-w", str(width)],
                input=text, capture_output=True, text=True, timeout=3,
                env={**os.environ, "CLICOLOR_FORCE": "1", "TERM": "xterm-256color"},
            )
            if proc.returncode == 0:
                rendered = [_parse_ansi_line(ln) for ln in proc.stdout.splitlines()]
        except (subprocess.TimeoutExpired, OSError):
            rendered = None

    if rendered is None:
        rendered = [_fallback_md_line(ln) for ln in text.splitlines()]

    if len(_GLOW_CACHE) >= _GLOW_CACHE_MAX:
        _GLOW_CACHE.pop(next(iter(_GLOW_CACHE)))
    _GLOW_CACHE[key] = rendered
    return rendered


def _draw_md_segments(win, row: int, col: int, width: int,
                       segments: list[tuple[str, int]]) -> None:
    """Paint a list of (text, attr) segments within [col, col+width)."""
    x = col
    for text, attr in segments:
        remaining = width - (x - col)
        if remaining <= 0:
            break
        clipped = text[:remaining]
        if clipped:
            _safe_addstr(win, row, x, clipped, attr)
            x += len(clipped)
