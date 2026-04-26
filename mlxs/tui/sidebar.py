"""Sidebar: item list, navigation helpers, and renderer.

The `mode` field on each sidebar tuple is what the event loop branches on:
  "chat"      — embedded HTTP chat pane
  "serve"     — background server launcher
  "capture"   — run CLI, render output inline (capture buffer)
  "docs-mode" — switch focus to the docs browser
  None        — section header (not selectable)
"""
from __future__ import annotations

import curses

from .core import (
    _cp, _safe_addstr,
    _C_SEL, _C_SIDEBAR, _C_UNFOCUS, _C_DIM, _C_HDR_SEC,
)


SIDEBAR_W = 16


# (label, argv|None, mode|None)
_SIDEBAR: list[tuple[str, list[str] | None, str | None]] = [
    ("── Run ──",     None,                    None),
    ("chat",          ["chat"],                "chat"),
    ("develop",       ["develop", "chat"],     "chat"),
    ("serve",         ["serve"],               "serve"),
    ("generate",      ["generate"],            "capture"),
    ("── Manage ──",  None,                    None),
    ("status",        ["status"],              "capture"),
    ("stop",          ["stop"],                "capture"),
    ("server",        ["server"],              "capture"),
    ("log",           ["log"],                 "capture"),
    ("models",        ["models"],              "capture"),
    ("model",         ["model"],               "capture"),
    ("context",       ["context", "list"],     "capture"),
    ("memory",        ["memory"],              "capture"),
    ("remote",        ["remote"],              "capture"),
    ("tunnel",        ["tunnel"],              "capture"),
    ("── Develop ──", None,                    None),
    ("benchmark",     ["benchmark"],           "capture"),
    ("tools",         ["tools"],               "capture"),
    ("tool",          ["tool"],                "capture"),
    ("minds",         ["minds", "list"],       "capture"),
    ("manifest",      ["manifest"],            "capture"),
    ("optimizations", ["optimizations"],       "capture"),
    ("docs",          ["docs"],                "capture"),
    ("── Train ──",   None,                                None),
    ("mind",          ["train", "mind"],                    "capture"),
    ("scan",          ["train", "scan"],                    "capture"),
    ("tree",          ["train", "tree", "--all"],           "capture"),
    ("aware",         ["train", "aware"],                   "capture"),
    ("graph",         ["train", "graph"],                   "capture"),
    ("observatory",   ["train", "observatory"],             "capture"),
    ("trn status",    ["train", "status"],                  "capture"),
    ("patterns",      ["train", "mind", "--patterns"],      "capture"),
    ("catalog",       ["train", "mind", "--catalog"],       "capture"),
    ("hardware",      ["train", "aware", "--hardware"],     "capture"),
    ("ports",         ["train", "aware", "--ports"],        "capture"),
    ("processes",     ["train", "aware", "--processes"],    "capture"),
    ("methods",       ["train", "tree", "--commands"],      "capture"),
    ("playbook",      ["train", "docs"],                    "capture"),
    ("── Browse ──",  None,                    None),
    ("use",           ["use"],                 "capture"),
    ("paths",         ["paths", "--help"],     "capture"),
    ("browse docs",   None,                    "docs-mode"),
]

_SELECTABLES: list[int] = [i for i, (_, a, _m) in enumerate(_SIDEBAR) if a is not None]


def _sidebar_move(sel_idx: int, delta: int) -> int:
    try:
        pos = _SELECTABLES.index(sel_idx)
    except ValueError:
        pos = 0
    return _SELECTABLES[max(0, min(len(_SELECTABLES) - 1, pos + delta))]


def _sidebar_scroll_for(sel_idx: int, scroll: int, vis_rows: int) -> int:
    if sel_idx < scroll:
        return sel_idx
    if sel_idx - scroll >= vis_rows:
        return sel_idx - vis_rows + 1
    return scroll


def _draw_sidebar(win, focused: bool, sel_idx: int, scroll: int) -> None:
    max_y, _ = win.getmaxyx()

    hdr_attr = (_cp(_C_SEL) | curses.A_BOLD) if focused else (_cp(_C_SIDEBAR) | curses.A_BOLD)
    _safe_addstr(win, 1, 0, " COMMANDS ".center(SIDEBAR_W)[:SIDEBAR_W], hdr_attr)
    _safe_addstr(win, 2, 0, "─" * SIDEBAR_W, _cp(_C_DIM) | curses.A_DIM)

    row = 3
    for i in range(scroll, len(_SIDEBAR)):
        if row >= max_y - 1:
            break
        label, argv, _mode = _SIDEBAR[i]
        if argv is None:
            _safe_addstr(win, row, 0, label[:SIDEBAR_W], _cp(_C_HDR_SEC) | curses.A_DIM)
        else:
            is_cur = (i == sel_idx)
            txt    = ("▶ " + label if is_cur else "  " + label)[:SIDEBAR_W].ljust(SIDEBAR_W)[:SIDEBAR_W]
            if is_cur and focused:
                attr = _cp(_C_SEL) | curses.A_BOLD
            elif is_cur:
                attr = _cp(_C_UNFOCUS) | curses.A_BOLD
            else:
                attr = _cp(_C_SIDEBAR)
            _safe_addstr(win, row, 0, txt, attr)
        row += 1

    while row < max_y - 1:
        _safe_addstr(win, row, 0, " " * SIDEBAR_W, _cp(_C_SIDEBAR))
        row += 1

    for r in range(1, max_y - 1):
        try:
            win.addch(r, SIDEBAR_W, ord("│"), _cp(_C_DIM) | curses.A_DIM)
        except curses.error:
            pass
