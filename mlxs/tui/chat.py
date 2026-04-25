"""Embedded HTTP chat pane and its single-line input helper.

`_get_line_input` also lives here because the chat pane is the dominant
caller; serve.py imports it lazily to avoid pulling chat in when only
the serve launcher is needed.

The chat pane runs a single unified keystroke loop so that scroll, input,
sidebar navigation, and context injection share one state machine. The
right-hand sidebar lists available context docs; press Tab to focus it,
Enter to inject the selected context as a fresh system message.
"""
from __future__ import annotations

import curses
import json
import textwrap
import time
import urllib.request as _urllib_req
from typing import TYPE_CHECKING

from .capture import _output_overlay
from .core import (
    _cp, _safe_addstr,
    _C_CYAN, _C_DIM, _C_FOOTER, _C_GREEN, _C_HDR_SEC, _C_HEADER, _C_RED,
    _C_SEL, _C_SIDEBAR, _C_UNFOCUS, _C_YELLOW,
)

if TYPE_CHECKING:
    from .main import Snapshot

_BUDGET_WINDOW = 131072
_CTX_SIDEBAR_W = 22
_CTX_SIDEBAR_MIN_TERM_W = 50


def _get_line_input(win, y: int, x: int, max_w: int, prompt: str = "") -> str | None:
    """Collect a line of text at (y, x). Returns None on ESC or empty cancel.

    Still exported for serve.py's model-alias prompt. The chat pane no
    longer uses this — it runs its own unified event loop.
    """
    win.nodelay(False)
    curses.curs_set(1)
    buf: list[str] = []
    px = x + len(prompt)

    while True:
        display = "".join(buf)
        _safe_addstr(win, y, x, (prompt + display).ljust(max_w)[:max_w], _cp(_C_SEL))
        try:
            win.move(y, min(px + len(display), x + max_w - 1))
        except curses.error:
            pass
        win.refresh()
        try:
            ch = win.get_wch()
        except Exception:
            ch = -1

        if isinstance(ch, str):
            if ch in ("\n", "\r"):
                break
            elif ch == "\x1b":
                buf = []
                break
            elif ch in ("\x7f", "\b"):
                if buf:
                    buf.pop()
            elif ch >= " ":
                buf.append(ch)
        elif isinstance(ch, int):
            if ch in (curses.KEY_ENTER,):
                break
            elif ch in (curses.KEY_BACKSPACE,):
                if buf:
                    buf.pop()
            elif ch == 27:
                buf = []
                break

    curses.curs_set(0)
    win.nodelay(True)
    return "".join(buf) or None


def _prewarm(port: str, messages: list[dict]) -> None:
    """Seed the server KV cache with the current prefix so the next real turn hits warm cache.

    Sends a 1-token completion request with the same prefix + a trivial user
    turn. Fire-and-forget — errors are swallowed so injection feels immediate
    regardless of server state.
    """
    payload = list(messages) + [{"role": "user", "content": "ready"}]
    body = json.dumps({"messages": payload, "max_tokens": 1}).encode()
    req = _urllib_req.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _urllib_req.urlopen(req, timeout=60):
            pass
    except Exception:
        pass


def _chat_api(port: str, messages: list[dict],
              max_tokens: int = 1024) -> tuple[str, dict, float]:
    """POST to /v1/chat/completions. Returns (content, usage, elapsed_seconds)."""
    body = json.dumps({"messages": messages, "stream": False,
                       "max_tokens": max_tokens}).encode()
    req = _urllib_req.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with _urllib_req.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            usage = dict(data.get("usage") or {})
            if data.get("x_tps") is not None:
                usage.setdefault("tokens_per_second", data["x_tps"])
            return content, usage, time.perf_counter() - t0
    except Exception as e:
        return f"[error: {e}]", {}, time.perf_counter() - t0


def _draw_ctx_bar(win, row: int, width: int, used: int, ctx_window: int,
                  tps: float | None, completion: int | None) -> None:
    """Compact context-usage bar with optional tps/tok readout."""
    total = ctx_window if ctx_window and ctx_window > 0 else _BUDGET_WINDOW
    frac = min(1.0, used / total) if total > 0 else 0.0
    if frac < 0.5:
        fill_attr = _cp(_C_GREEN)
    elif frac < 0.8:
        fill_attr = _cp(_C_YELLOW)
    else:
        fill_attr = _cp(_C_RED)
    prefix = "ctx ["
    suffix = f"] {used:,} / {total:,} ({int(round(frac * 100))}%)"
    tps_str = ""
    if tps is not None and tps > 0:
        tps_str = f"  {tps:.1f} tok/s"
        if completion is not None:
            tps_str += f" · {used}→{completion} tok"
    bar_w = width - len(prefix) - len(suffix) - len(tps_str) - 2
    bar_w = max(5, bar_w)
    fill_w = int(round(bar_w * frac))
    fill_w = max(0, min(bar_w, fill_w))
    _safe_addstr(win, row, 0, prefix, _cp(_C_DIM))
    _safe_addstr(win, row, len(prefix), "█" * fill_w, fill_attr)
    _safe_addstr(win, row, len(prefix) + fill_w,
                 "░" * (bar_w - fill_w), _cp(_C_DIM) | curses.A_DIM)
    _safe_addstr(win, row, len(prefix) + bar_w, suffix, _cp(_C_DIM))
    if tps_str:
        _safe_addstr(win, row, len(prefix) + bar_w + len(suffix),
                     tps_str, _cp(_C_GREEN))


def _draw_chat_sidebar(win, x0: int, width: int, height: int,
                       contexts: list[str], sel: int, scroll: int,
                       focused: bool) -> None:
    """Right-side library of injectable contexts.

    height is the number of rows available starting at row 0 (exclusive of
    the global footer at max_y - 1). x0 is the column where the sidebar
    body starts (one column right of the divider).
    """
    hdr_attr = (_cp(_C_SEL) | curses.A_BOLD) if focused else (_cp(_C_CYAN) | curses.A_BOLD)
    _safe_addstr(win, 0, x0, " Contexts ".center(width)[:width], hdr_attr)
    _safe_addstr(win, 1, x0, "─" * width, _cp(_C_DIM) | curses.A_DIM)

    visible = max(0, height - 2)

    if not contexts:
        _safe_addstr(win, 2, x0, "  (none)".ljust(width)[:width], _cp(_C_DIM))
        for row in range(3, height):
            _safe_addstr(win, row, x0, " " * width, _cp(_C_SIDEBAR))
        return

    shown_end = min(len(contexts), scroll + visible)
    for row_off, i in enumerate(range(scroll, shown_end)):
        row = 2 + row_off
        name = contexts[i]
        is_sel = (i == sel)
        arrow = "▶ " if is_sel else "  "
        text = (arrow + name)[:width].ljust(width)
        if is_sel and focused:
            attr = _cp(_C_SEL) | curses.A_BOLD
        elif is_sel:
            attr = _cp(_C_UNFOCUS) | curses.A_BOLD
        else:
            attr = _cp(_C_SIDEBAR)
        _safe_addstr(win, row, x0, text, attr)

    for row in range(2 + (shown_end - scroll), height):
        _safe_addstr(win, row, x0, " " * width, _cp(_C_SIDEBAR))

    if scroll > 0:
        _safe_addstr(win, 2, x0 + width - 2, "↑ ", _cp(_C_DIM))
    if shown_end < len(contexts):
        _safe_addstr(win, height - 1, x0 + width - 2, "↓ ", _cp(_C_DIM))


def _tui_chat(win, snap: "Snapshot", system: str | None = None) -> None:
    """Embedded chat pane talking directly to a running server via HTTP."""
    from .main import _gather_servers, _shortname

    servers = snap.servers or _gather_servers()
    if not servers:
        _output_overlay(win, "chat – no server",
                        ["No server is running.",
                         "",
                         "Select  serve  in the sidebar, enter a model alias,",
                         "wait for the server to appear in SERVERS, then try chat."])
        return

    server  = servers[0]
    port    = server["port"]
    alias   = _shortname(server.get("model", "?"))
    model_display = alias.capitalize() if alias else "Model"
    model_prefix  = f"{model_display}: "

    msgs: list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})

    # Context library for injection (best-effort; chat works without it)
    try:
        from mlxs.context import list_contexts, read_body as _read_body_impl
        contexts: list[str] = [p.stem for p in list_contexts()]
        _read_body = _read_body_impl
    except Exception:
        contexts = []
        def _read_body(_name: str) -> str | None:  # type: ignore[misc]
            return None

    ctx_window = _BUDGET_WINDOW
    try:
        from mlxs.cli import _model_context_length as _mcl
        _cw = _mcl(server.get("model", ""))
        if _cw:
            ctx_window = int(_cw)
    except Exception:
        pass

    last_prompt_tokens = 0
    last_completion_tokens: int | None = None
    last_tps: float | None = None

    history: list[str] = []
    if system:
        history += [f"[context injected — {len(system)} chars]", ""]
    banner = f"Connected to :{port}  ({alias})   ESC=return"
    if contexts:
        banner += "  Tab=contexts"
    history += [banner, "─" * 40, ""]

    buf: list[str] = []
    scroll = 0
    focus = "input"        # "input" | "ctx"
    ctx_sel = 0
    ctx_scroll = 0

    def _submit(user_input: str) -> None:
        """Commit one user turn, render 'thinking…', call the server, append response."""
        nonlocal last_prompt_tokens, last_completion_tokens, last_tps, scroll
        history.append(f"▸ {user_input}")
        history.append("")
        msgs.append({"role": "user", "content": user_input})
        scroll = 0

        max_y_, max_x_ = win.getmaxyx()
        if max_x_ >= _CTX_SIDEBAR_MIN_TERM_W:
            sb_w_ = min(_CTX_SIDEBAR_W, max(14, max_x_ // 5))
            main_w_ = max_x_ - sb_w_ - 1
        else:
            sb_w_ = 0
            main_w_ = max_x_
        inp_row_ = max_y_ - 2
        vis_h_ = max(1, inp_row_ - 2)

        win.erase()
        hdr_ = f" mlx chat  :{port} ({alias})  ESC=return"
        if sb_w_ and contexts:
            hdr_ += "  Tab=contexts"
        try:
            win.addstr(0, 0, hdr_[:main_w_].ljust(main_w_),
                       _cp(_C_HEADER) | curses.A_BOLD)
        except curses.error:
            pass
        disp_ = history[max(0, len(history) - vis_h_):][:vis_h_]
        for i_, line_ in enumerate(disp_):
            if line_.startswith("▸ "):
                a_ = _cp(_C_CYAN) | curses.A_BOLD
            elif line_.startswith("["):
                a_ = _cp(_C_DIM)
            else:
                a_ = 0
            _safe_addstr(win, i_ + 1, 0, line_[:main_w_ - 1], a_)
        _draw_ctx_bar(win, inp_row_ - 1, main_w_,
                      last_prompt_tokens, ctx_window,
                      last_tps, last_completion_tokens)
        if sb_w_:
            for r_ in range(0, max_y_ - 1):
                try:
                    win.addch(r_, main_w_, ord("│"), _cp(_C_DIM) | curses.A_DIM)
                except curses.error:
                    pass
            _draw_chat_sidebar(win, main_w_ + 1, sb_w_, max_y_ - 1,
                               contexts, ctx_sel, ctx_scroll, False)
        _safe_addstr(win, inp_row_, 0, "  thinking…",
                     _cp(_C_DIM) | curses.A_DIM)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        win.refresh()

        response, usage, elapsed = _chat_api(port, msgs)
        msgs.append({"role": "assistant", "content": response})

        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        tps = usage.get("tokens_per_second")
        if not tps and ct and elapsed > 0:
            tps = ct / elapsed
        if pt is not None:
            last_prompt_tokens = int(pt)
        if ct is not None:
            last_completion_tokens = int(ct)
        last_tps = float(tps) if tps else None

        resp_body = textwrap.wrap(model_prefix + response,
                                  width=max(10, main_w_ - 1),
                                  initial_indent="",
                                  subsequent_indent="  ",
                                  break_long_words=False,
                                  replace_whitespace=False) \
                    or [model_prefix + response]
        history.extend(resp_body)
        stats: list[str] = []
        if last_tps:
            stats.append(f"{last_tps:.1f} tok/s")
        if pt is not None or ct is not None:
            stats.append(f"{pt or 0}→{ct or 0} tok")
        if stats:
            history.append("  " + " · ".join(stats))
        history.append("")

    win.nodelay(False)

    while True:
        max_y, max_x = win.getmaxyx()

        # Layout: split into main pane + right sidebar only when wide enough.
        if max_x >= _CTX_SIDEBAR_MIN_TERM_W:
            sb_w = min(_CTX_SIDEBAR_W, max(14, max_x // 5))
            main_w = max_x - sb_w - 1
        else:
            sb_w = 0
            main_w = max_x

        inp_row = max_y - 2
        vis_h = max(1, inp_row - 2)   # history rows 1..inp_row-2; inp_row-1 is ctx bar

        win.erase()

        # ── Header
        hdr = f" mlx chat  :{port} ({alias})  ESC=return"
        if sb_w and contexts:
            hdr += "  Tab=contexts"
        try:
            win.addstr(0, 0, hdr[:main_w].ljust(main_w),
                       _cp(_C_HEADER) | curses.A_BOLD)
        except curses.error:
            pass

        # ── History (clipped to main_w)
        disp = history[max(0, len(history) - vis_h - scroll):][:vis_h]
        for i, line in enumerate(disp):
            if line.startswith("▸ "):
                attr = _cp(_C_CYAN) | curses.A_BOLD
            elif line.startswith(model_prefix):
                attr = _cp(_C_YELLOW)
            elif line.startswith("  "):
                attr = _cp(_C_DIM)
            elif line.startswith("["):
                attr = _cp(_C_DIM)
            elif line.startswith("─"):
                attr = _cp(_C_DIM) | curses.A_DIM
            else:
                attr = 0
            _safe_addstr(win, i + 1, 0, line[:main_w - 1], attr)

        # ── Ctx bar (above the input row, main pane only)
        _draw_ctx_bar(win, inp_row - 1, main_w,
                      last_prompt_tokens, ctx_window,
                      last_tps, last_completion_tokens)
        if scroll:
            scroll_hint = f"↑{scroll}"
            _safe_addstr(win, inp_row - 1,
                         max(0, main_w - len(scroll_hint) - 1),
                         scroll_hint, _cp(_C_DIM))

        # ── Right sidebar (divider + contexts list)
        if sb_w:
            for r in range(0, max_y - 1):
                try:
                    win.addch(r, main_w, ord("│"), _cp(_C_DIM) | curses.A_DIM)
                except curses.error:
                    pass
            _draw_chat_sidebar(win, main_w + 1, sb_w, max_y - 1,
                               contexts, ctx_sel, ctx_scroll,
                               focus == "ctx")

        # ── Footer (context-sensitive)
        if focus == "ctx":
            footer = " ↑↓ select   Enter inject   Tab/ESC back to chat "
        elif sb_w and contexts:
            footer = " ESC return   PgUp/PgDn scroll   Tab contexts   Enter send "
        else:
            footer = " ESC return   PgUp/PgDn scroll   Enter send "
        try:
            win.addstr(max_y - 1, 0,
                       footer[:max_x - 1].ljust(max_x - 1),
                       _cp(_C_FOOTER) | curses.A_BOLD)
        except curses.error:
            pass

        # ── Input row: cursor (▸) + live buf (cyan bold on default bg)
        _safe_addstr(win, inp_row, 0, "▸ ", _cp(_C_DIM))
        avail_w = max(1, main_w - 3)
        buf_str = "".join(buf)
        display = buf_str[-avail_w:] if len(buf_str) > avail_w else buf_str
        _safe_addstr(win, inp_row, 2, display.ljust(avail_w)[:avail_w],
                     _cp(_C_CYAN) | curses.A_BOLD)

        # ── Cursor management (refresh-synced)
        try:
            if focus == "input":
                curses.curs_set(1)
                cur_x = min(2 + len(display), main_w - 1)
                win.move(inp_row, cur_x)
            else:
                curses.curs_set(0)
        except curses.error:
            pass

        win.refresh()

        # ── One blocking read drives the whole loop.
        try:
            ch = win.get_wch()
        except KeyboardInterrupt:
            break
        except Exception:
            continue

        # ── Sidebar-focused branch
        if focus == "ctx":
            _inject = False
            if isinstance(ch, str):
                if ch == "\x1b" or ch == "\t":
                    focus = "input"
                    continue
                if ch == "k":
                    ctx_sel = max(0, ctx_sel - 1)
                elif ch == "j":
                    ctx_sel = min(max(0, len(contexts) - 1), ctx_sel + 1)
                elif ch in ("\n", "\r"):
                    _inject = True
            elif isinstance(ch, int):
                if ch == 27:
                    focus = "input"; continue
                if ch == curses.KEY_UP:
                    ctx_sel = max(0, ctx_sel - 1)
                elif ch == curses.KEY_DOWN:
                    ctx_sel = min(max(0, len(contexts) - 1), ctx_sel + 1)
                elif ch == curses.KEY_PPAGE:
                    ctx_sel = max(0, ctx_sel - 10)
                elif ch == curses.KEY_NPAGE:
                    ctx_sel = min(max(0, len(contexts) - 1), ctx_sel + 10)
                elif ch == curses.KEY_HOME:
                    ctx_sel = 0
                elif ch == curses.KEY_END:
                    ctx_sel = max(0, len(contexts) - 1)
                elif ch == curses.KEY_ENTER:
                    _inject = True
                elif ch == curses.KEY_RESIZE:
                    continue

            # Keep sidebar scroll tracking the selection
            visible = max(1, (max_y - 1) - 2)
            if ctx_sel < ctx_scroll:
                ctx_scroll = ctx_sel
            elif ctx_sel >= ctx_scroll + visible:
                ctx_scroll = ctx_sel - visible + 1

            if _inject and contexts:
                name = contexts[ctx_sel]
                body = _read_body(name) or ""
                if body:
                    msgs.append({"role": "system", "content": body})
                    warm_line = f"[injected: {name} — {len(body):,} chars · warming…]"
                    warm_idx = len(history)
                    history.append(warm_line)
                    history.append("")

                    # Fire prewarm in a daemon thread: server tokenizes the new
                    # prefix + caches KV now so the next real turn hits warm cache.
                    import threading as _thr
                    _prefix_snapshot = list(msgs)

                    def _warm_then_mark() -> None:
                        _t0 = time.perf_counter()
                        _prewarm(port, _prefix_snapshot)
                        _dt = time.perf_counter() - _t0
                        done_line = f"[injected: {name} — {len(body):,} chars · warmed in {_dt:.1f}s]"
                        if warm_idx < len(history) and history[warm_idx].startswith(f"[injected: {name}"):
                            history[warm_idx] = done_line

                    _thr.Thread(target=_warm_then_mark, daemon=True).start()
                else:
                    history.append(f"[inject failed: {name} — empty/missing]")
                    history.append("")
                focus = "input"
                scroll = 0
            continue

        # ── Input-focused branch
        if isinstance(ch, str):
            if ch == "\x1b":
                break
            if ch == "\t":
                if sb_w and contexts:
                    focus = "ctx"
                    if ctx_sel >= len(contexts):
                        ctx_sel = 0
                continue
            if ch in ("\x7f", "\b"):
                if buf:
                    buf.pop()
                continue
            if ch in ("\n", "\r"):
                user_input = "".join(buf).strip()
                buf = []
                if user_input:
                    _submit(user_input)
                continue
            if ch >= " ":
                buf.append(ch)
                continue

        if isinstance(ch, int):
            if ch == 27:
                break
            if ch == curses.KEY_RESIZE:
                continue
            if ch == curses.KEY_UP:
                scroll = min(max(0, len(history) - vis_h), scroll + 1); continue
            if ch == curses.KEY_DOWN:
                scroll = max(0, scroll - 1); continue
            if ch == curses.KEY_PPAGE:
                scroll = min(max(0, len(history) - vis_h), scroll + vis_h); continue
            if ch == curses.KEY_NPAGE:
                scroll = max(0, scroll - vis_h); continue
            if ch == curses.KEY_BACKSPACE:
                if buf:
                    buf.pop()
                continue
            if ch == curses.KEY_ENTER:
                user_input = "".join(buf).strip()
                buf.clear()
                if user_input:
                    _submit(user_input)
                continue
            # Any other int key (HOME/END/etc.) — ignore
            continue

    # ── Exit cleanup
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    win.nodelay(True)
    win.erase()
