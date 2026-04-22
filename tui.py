"""Live status dashboard for mlx_mtp — everything stays inside the TUI.

`mlx tui` — curses split-panel dashboard.  No subprocess take-overs.

Layout:
  header bar        (title + clock + refresh countdown)
  ┌─ COMMANDS ─┬── content ─────────────────────────────┐
  │  sidebar   │  SERVERS / MEMORY / TASKS / CONTEXTS   │
  │  ↑↓ nav    │  [x] context checkboxes + live preview │
  └────────────┴────────────────────────────────────────┘
  footer bar        (context-sensitive key hints)

Interaction modes (never leave curses):
  capture  — run command, show stdout/stderr in scrollable overlay
  chat     — embedded HTTP chat against the running server
  serve    — prompt for model, launch in background, stay in TUI
  contexts — Tab-focus the panel, SPACE toggle, Enter → embedded chat

Config persisted to ~/.mlx/mind/tui.json.
"""

from __future__ import annotations

import curses
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from urllib import request as _urllib_req

# ── layout ─────────────────────────────────────────────────────────────────────

SIDEBAR_W      = 16
FOCUS_SIDEBAR  = 0
FOCUS_CONTEXTS = 1

# ── sidebar items ─────────────────────────────────────────────────────────────
# (label, argv|None, mode|None)
#   mode: "chat" | "capture" | "serve" | None(=header)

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


# ── mlx binary ────────────────────────────────────────────────────────────────

def _mlx_bin() -> str:
    """Return path to the installed mlx binary (never the module)."""
    found = shutil.which("mlx")
    return found if found else "mlx"


def _mlx(*args: str) -> list[str]:
    return [_mlx_bin()] + list(args)


# ── config ─────────────────────────────────────────────────────────────────────

class TuiConfig:
    PATH = Path.home() / ".mlx" / "mind" / "tui.json"

    def __init__(self) -> None:
        self.selected_contexts: set[str] = set()
        self._load()

    def _load(self) -> None:
        if self.PATH.exists():
            try:
                data = json.loads(self.PATH.read_text())
                self.selected_contexts = set(data.get("selected_contexts", []))
            except Exception:
                pass

    def save(self) -> None:
        self.PATH.parent.mkdir(parents=True, exist_ok=True)
        self.PATH.write_text(json.dumps(
            {"selected_contexts": sorted(self.selected_contexts)}, indent=2
        ))

    def toggle(self, name: str) -> None:
        if name in self.selected_contexts:
            self.selected_contexts.discard(name)
        else:
            self.selected_contexts.add(name)
        self.save()


# ── context discovery & reading ───────────────────────────────────────────────

def _list_contexts() -> list[str]:
    from mlx_mtp.context import list_contexts
    return [p.stem for p in list_contexts()]


def _read_context_content(name: str) -> list[str]:
    from mlx_mtp.context import read_context
    body = read_context(name)
    if body is not None:
        return body.splitlines()
    return [f"(context '{name}' not found)"]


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


def _build_system_prompt(names: list[str]) -> str:
    parts = ["\n".join(_read_context_content(n)) for n in names]
    return "\n\n---\n\n".join(parts)


# ── server data ────────────────────────────────────────────────────────────────

_SERVER_RE = re.compile(
    r"mlx_lm\.server|mlx_mtp.*serve|mlx_mtp.*server|llama-server"
)


def _gather_servers() -> list[dict]:
    try:
        lines = subprocess.run(
            ["ps", "-eo", "pid,args"], capture_output=True, text=True,
        ).stdout.splitlines()[1:]
    except Exception:
        return []
    out: list[dict] = []
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, args = parts
        if not _SERVER_RE.search(args) or "grep" in args:
            continue
        if re.search(r"\bproxy\b", args):
            continue
        port_m  = re.search(r"--port[= ](\d+)", args)
        model_m = re.search(r"--model[= ](\S+)", args) or re.search(r"\s-m\s+(\S+)", args)
        try:
            out.append({
                "pid":   int(pid_s),
                "port":  port_m.group(1) if port_m else "?",
                "model": model_m.group(1) if model_m else "?",
            })
        except ValueError:
            continue
    return out


def _shortname(model_path: str) -> str:
    name = Path(model_path).name.lower()
    for alias in ("llama", "qwen", "gemma", "mistral", "phi", "deepseek", "smollm"):
        if alias in name:
            return alias
    return name[:12]


def _rss_gb(pid: int) -> float:
    try:
        raw = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(raw) / (1024 * 1024)
    except Exception:
        return 0.0


def _mem_gb() -> tuple[float, float]:
    total = free = 0.0
    try:
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1024**3
    except Exception:
        pass
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        f = s = 0
        for line in out.splitlines():
            if "Pages free" in line:
                f = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages speculative" in line:
                s = int(line.split(":")[1].strip().rstrip("."))
        free = (f + s) * 4096 / 1024**3
    except Exception:
        pass
    return free, total


def _server_uptime(pid: int) -> str:
    try:
        return subprocess.check_output(["ps", "-o", "etime=", "-p", str(pid)], text=True).strip()
    except Exception:
        return "?"


def _server_alive(port: str) -> bool:
    try:
        _urllib_req.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
        return True
    except Exception:
        return False


def _load_tasks() -> list[dict]:
    p = Path.home() / ".mlx/develop/tasks.json"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


class Snapshot:
    def __init__(self) -> None:
        self.servers:   list[dict] = []
        self.free_gb:   float = 0.0
        self.total_gb:  float = 0.0
        self.mlx_rss:   float = 0.0
        self.tasks:     list[dict] = []
        self.ts:        float = 0.0

    def refresh(self) -> None:
        self.servers = _gather_servers()
        for s in self.servers:
            s["rss"]    = _rss_gb(s["pid"])
            s["uptime"] = _server_uptime(s["pid"])
            s["alive"]  = _server_alive(s["port"])
            s["name"]   = _shortname(s["model"])
        self.free_gb, self.total_gb = _mem_gb()
        self.mlx_rss = sum(s["rss"] for s in self.servers)
        self.tasks   = _load_tasks()
        self.ts      = time.time()


# ── colors ─────────────────────────────────────────────────────────────────────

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


def _cp(idx: int) -> int:
    return curses.color_pair(idx)


def _bar(frac: float, width: int) -> tuple[str, str]:
    fill = max(0, min(width, int(round(frac * width))))
    return "█" * fill, "░" * (width - fill)


def _safe_addstr(win, y: int, x: int, text: str, attr: int = 0) -> None:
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


# ── overlay: scrollable output ────────────────────────────────────────────────

def _output_overlay(win, title: str, lines: list[str]) -> None:
    """Full-screen scrollable output pane.  q / ESC / Enter to dismiss."""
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


# ── single-line input ─────────────────────────────────────────────────────────

def _get_line_input(win, y: int, x: int, max_w: int, prompt: str = "") -> str | None:
    """Collect a line of text at (y, x).  Returns None on ESC or empty cancel."""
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


# ── embedded HTTP chat ────────────────────────────────────────────────────────

def _chat_api(port: str, messages: list[dict], max_tokens: int = 1024) -> str:
    body = json.dumps({"messages": messages, "stream": False,
                       "max_tokens": max_tokens}).encode()
    req = _urllib_req.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _urllib_req.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[error: {e}]"


def _tui_chat(win, snap: Snapshot, system: str | None = None) -> None:
    """Embedded chat pane talking directly to a running server via HTTP."""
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
    msgs:   list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})

    # history is a list of rendered display lines
    history: list[str] = []
    if system:
        history += [f"[context injected — {len(system)} chars]", ""]
    history += [f"Connected to :{port}  ({alias})   ESC to return", "─" * 40, ""]

    scroll = 0
    win.nodelay(False)

    while True:
        max_y, max_x = win.getmaxyx()
        inp_row = max_y - 2
        vis_h   = inp_row - 1   # rows for history (row 1 .. inp_row-2)

        win.erase()
        hdr = f" mlx chat  :{port} ({alias})  ESC=return "
        try:
            win.addstr(0, 0, hdr[:max_x - 1].ljust(max_x - 1), _cp(_C_HEADER) | curses.A_BOLD)
        except curses.error:
            pass

        # history display — show bottom of history unless user scrolled up
        disp = history[max(0, len(history) - vis_h - scroll):][:vis_h]
        for i, line in enumerate(disp):
            stripped = line.lstrip()
            if line.startswith("you: "):
                attr = _cp(_C_CYAN) | curses.A_BOLD
            elif line.startswith("model: ") or line.startswith("  "):
                attr = 0
            elif line.startswith("["):
                attr = _cp(_C_DIM)
            elif line.startswith("─"):
                attr = _cp(_C_DIM) | curses.A_DIM
            else:
                attr = 0
            _safe_addstr(win, i + 1, 0, line[:max_x - 1], attr)

        _hline(win, inp_row - 1, 0, max_x)
        scroll_hint = f"  ↑{scroll}" if scroll else ""
        _safe_addstr(win, inp_row - 1, max_x - len(scroll_hint) - 2, scroll_hint, _cp(_C_DIM))

        try:
            win.addstr(max_y - 1, 0,
                       " ESC return   PgUp/Dn scroll history "[:max_x - 1],
                       _cp(_C_FOOTER) | curses.A_BOLD)
        except curses.error:
            pass

        # Draw input prompt before collecting input
        _safe_addstr(win, inp_row, 0, "you: ", _cp(_C_CYAN) | curses.A_BOLD)
        win.refresh()

        # Non-chat keys first (check for ESC / scroll before entering input)
        # We do a quick getch in nodelay mode to catch ESC/scroll
        win.nodelay(True)
        ch = win.getch()
        win.nodelay(False)

        if ch == 27:  # ESC
            break
        elif ch in (curses.KEY_UP, ord("k")):
            scroll = min(max(0, len(history) - vis_h), scroll + 1)
            continue
        elif ch in (curses.KEY_DOWN, ord("j")):
            scroll = max(0, scroll - 1)
            continue
        elif ch == curses.KEY_PPAGE:
            scroll = min(max(0, len(history) - vis_h), scroll + vis_h)
            continue
        elif ch == curses.KEY_NPAGE:
            scroll = max(0, scroll - vis_h)
            continue
        elif ch == curses.KEY_RESIZE:
            curses.resizeterm(*win.getmaxyx())
            continue

        # Collect user input
        user_input = _get_line_input(win, inp_row, 5, max_x - 6)
        if user_input is None:
            break
        if not user_input.strip():
            continue

        history.append(f"you: {user_input}")
        msgs.append({"role": "user", "content": user_input})
        scroll = 0

        # Show "thinking" indicator
        win.erase()
        try:
            win.addstr(0, 0, hdr[:max_x - 1].ljust(max_x - 1), _cp(_C_HEADER) | curses.A_BOLD)
        except curses.error:
            pass
        for i, line in enumerate(history[-vis_h:]):
            _safe_addstr(win, i + 1, 0, line[:max_x - 1], 0)
        _safe_addstr(win, inp_row, 0, "  thinking…", _cp(_C_DIM) | curses.A_DIM)
        win.refresh()

        response = _chat_api(port, msgs)
        msgs.append({"role": "assistant", "content": response})

        wrapped = _wrap_lines(["model: " + response], max_x - 2)
        history.extend(wrapped)
        history.append("")

    win.nodelay(True)
    win.erase()


# ── serve in background ───────────────────────────────────────────────────────

def _serve_bg(win) -> None:
    """Prompt for model alias, launch serve in background, stay in TUI."""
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


# ── drawing: sidebar ──────────────────────────────────────────────────────────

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


# ── drawing: content sections ─────────────────────────────────────────────────

def _draw_servers(win, snap: Snapshot, row: int, cx: int, cw: int, srv_scroll: int) -> int:
    max_y, _ = win.getmaxyx()
    bar_w = min(20, max(8, cw - 48))
    count = len(snap.servers)
    lbl = f"  SERVERS  ({count} running)" if count else "  SERVERS  (none running)"
    _safe_addstr(win, row, cx, lbl, _cp(_C_YELLOW) | curses.A_BOLD)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    for s in snap.servers[srv_scroll:]:
        if row >= max_y - 1:
            break
        dot_attr = _cp(_C_GREEN) if s["alive"] else _cp(_C_RED)
        dot    = "●" if s["alive"] else "○"
        name   = s["name"].ljust(10)
        port   = f":{s['port']}".ljust(7)
        rss    = f"{s['rss']:.1f}G".rjust(6)
        frac   = min(1.0, s["rss"] / snap.total_gb) if snap.total_gb else 0.0
        filled, empty = _bar(frac, bar_w)
        pct    = f"{frac * 100:4.0f}%"
        uptime = s["uptime"].rjust(8)

        x = cx + 2
        _safe_addstr(win, row, x, dot,    dot_attr | curses.A_BOLD);          x += 2
        _safe_addstr(win, row, x, name,   _cp(_C_CYAN) | curses.A_BOLD);      x += len(name) + 1
        _safe_addstr(win, row, x, port,   _cp(_C_DIM));                        x += len(port) + 1
        _safe_addstr(win, row, x, rss,    0);                                  x += len(rss) + 1
        _safe_addstr(win, row, x, filled, _cp(_C_BAR_ON) | curses.A_BOLD);    x += len(filled)
        _safe_addstr(win, row, x, empty,  _cp(_C_DIM));                        x += len(empty) + 1
        _safe_addstr(win, row, x, pct,    _cp(_C_DIM));                        x += len(pct) + 2
        _safe_addstr(win, row, x, uptime, _cp(_C_DIM))
        row += 1

    if not snap.servers:
        _safe_addstr(win, row, cx + 4, "no servers — select serve in sidebar to start one", _cp(_C_DIM))
        row += 1

    return row + 1


def _draw_memory(win, snap: Snapshot, row: int, cx: int, cw: int) -> int:
    max_y, _ = win.getmaxyx()
    bar_w = min(20, max(8, cw - 44))
    _safe_addstr(win, row, cx, "  MEMORY", _cp(_C_YELLOW) | curses.A_BOLD)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    total   = snap.total_gb or 1.0
    used_gb = total - snap.free_gb
    for label, frac, gb, suffix in [
        ("system",  min(1.0, used_gb / total),      used_gb,      f"/ {total:.1f}G  free {snap.free_gb:.1f}G"),
        ("mlx rss", min(1.0, snap.mlx_rss / total), snap.mlx_rss, f"of {total:.1f}G total"),
    ]:
        if row >= max_y - 1:
            break
        filled, empty = _bar(frac, bar_w)
        pct = f"{frac * 100:4.0f}%"
        _safe_addstr(win, row, cx + 2, label.ljust(8), _cp(_C_DIM))
        x = cx + 12
        _safe_addstr(win, row, x, filled, _cp(_C_BAR_ON) | curses.A_BOLD); x += len(filled)
        _safe_addstr(win, row, x, empty,  _cp(_C_DIM));                     x += len(empty) + 1
        _safe_addstr(win, row, x, pct,    _cp(_C_DIM));                     x += len(pct) + 2
        _safe_addstr(win, row, x, f"{gb:.1f}G  {suffix}", 0)
        row += 1

    return row + 1


def _draw_tasks(win, snap: Snapshot, row: int, cx: int, cw: int) -> int:
    max_y, _ = win.getmaxyx()
    active = [t for t in snap.tasks if t.get("status") != "done"]
    _safe_addstr(win, row, cx, f"  TASKS  ({len(active)} active)", _cp(_C_YELLOW) | curses.A_BOLD)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    if not active:
        _safe_addstr(win, row, cx + 4, "no pending tasks", _cp(_C_DIM))
        return row + 2

    for t in active[:5]:
        if row >= max_y - 1:
            break
        tid    = str(t.get("id", "?")).rjust(2)
        subj   = t.get("subject", "")[:cw - 20]
        status = t.get("status", "")
        s_attr = _cp(_C_CYAN) if status == "in_progress" else _cp(_C_DIM)
        _safe_addstr(win, row, cx + 2, f"[{tid}]", _cp(_C_DIM))
        _safe_addstr(win, row, cx + 7, subj, 0)
        _safe_addstr(win, row, cx + cw - 14, status.rjust(12), s_attr)
        row += 1

    return row + 1


def _draw_contexts(win, ctx_items: list[str], cfg: TuiConfig,
                   focused: bool, ctx_idx: int, ctx_scroll: int,
                   prev_scroll: int, row: int, cx: int, cw: int) -> int:
    """Checkbox list on left, live content preview on right."""
    max_y, _ = win.getmaxyx()

    n_sel = len(cfg.selected_contexts)
    hint  = "  [Tab] to focus" if not focused else "  [SPACE] toggle  [⏎] chat  [PgUp/Dn] preview"
    lbl   = f"  CONTEXTS  ({n_sel} selected){hint}"
    _safe_addstr(win, row, cx, lbl, _cp(_C_YELLOW) | curses.A_BOLD)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    if not ctx_items:
        _safe_addstr(win, row, cx + 4, "no contexts found", _cp(_C_DIM))
        return row + 2

    list_w    = min(28, max(16, cw // 3))
    sep_x     = cx + list_w
    prev_x    = sep_x + 1
    prev_w    = max(8, cw - list_w - 2)
    body_start = row

    # ── checkbox list ─────────────────────────────────────────────────────────
    for i, name in enumerate(ctx_items[ctx_scroll:]):
        r = row + i
        if r >= max_y - 1:
            break
        abs_i   = i + ctx_scroll
        checked = name in cfg.selected_contexts
        is_cur  = (abs_i == ctx_idx)

        if is_cur and focused:
            row_attr = _cp(_C_SEL) | curses.A_BOLD
        elif is_cur:
            row_attr = _cp(_C_UNFOCUS) | curses.A_BOLD
        else:
            row_attr = 0

        _safe_addstr(win, r, cx, " " * list_w, row_attr)
        box      = "[x]" if checked else "[ ]"
        box_attr = (_cp(_C_CHECK) | curses.A_BOLD) if (checked and not is_cur) else row_attr
        _safe_addstr(win, r, cx + 1, box,  box_attr)
        _safe_addstr(win, r, cx + 5, name[:list_w - 6], row_attr)

    # ── vertical separator ────────────────────────────────────────────────────
    for r in range(body_start, max_y - 1):
        try:
            win.addch(r, sep_x, ord("│"), _cp(_C_DIM) | curses.A_DIM)
        except curses.error:
            pass

    # ── preview pane ──────────────────────────────────────────────────────────
    if ctx_items and 0 <= ctx_idx < len(ctx_items):
        cur_name = ctx_items[ctx_idx]
        raw      = _read_context_content(cur_name)
        wrapped  = _wrap_lines(raw, prev_w)

        is_checked = cur_name in cfg.selected_contexts
        mark       = " [✓]" if is_checked else ""
        ph         = f" {cur_name}{mark} "
        ph_attr    = (_cp(_C_CHECK) | curses.A_BOLD) if is_checked else (_cp(_C_CYAN) | curses.A_BOLD)
        _safe_addstr(win, body_start, prev_x, ph[:prev_w], ph_attr)

        r = body_start + 1
        for line in wrapped[prev_scroll:]:
            if r >= max_y - 1:
                break
            stripped = line.lstrip()
            if stripped.startswith("# "):
                attr = _cp(_C_CYAN) | curses.A_BOLD
            elif stripped.startswith("## "):
                attr = _cp(_C_YELLOW) | curses.A_BOLD
            elif stripped.startswith("### "):
                attr = _cp(_C_DIM) | curses.A_BOLD
            elif stripped.startswith(("- ", "* ", "> ")):
                attr = _cp(_C_DIM)
            elif stripped.startswith("```"):
                attr = _cp(_C_GREEN)
            else:
                attr = 0
            _safe_addstr(win, r, prev_x, line[:prev_w], attr)
            r += 1

        total  = len(wrapped)
        vis_h  = max_y - 1 - body_start - 1
        if total > vis_h:
            pct = f" {prev_scroll + 1}/{total} ↕ "
            _safe_addstr(win, max_y - 2, prev_x + prev_w - len(pct), pct, _cp(_C_DIM))

    return max_y - 1


# ── header / footer ───────────────────────────────────────────────────────────

def _draw_header(win, interval: int, next_refresh: float) -> None:
    _, max_x = win.getmaxyx()
    title     = " mlx_mtp "
    ts        = time.strftime("%H:%M:%S")
    remaining = max(0, int(next_refresh - time.time()))
    right     = f" {ts}  refresh in {remaining}s "
    pad       = max(0, max_x - len(title) - len(right) - 1)
    line      = title + " " * pad + right
    try:
        win.addstr(0, 0, line[:max_x - 1], _cp(_C_HEADER) | curses.A_BOLD)
    except curses.error:
        pass


def _draw_footer(win, focus: int, cfg: TuiConfig) -> None:
    max_y, max_x = win.getmaxyx()
    if focus == FOCUS_SIDEBAR:
        keys = " q quit   ↑↓ nav   ⏎ launch   Tab→contexts   r refresh "
    else:
        n    = len(cfg.selected_contexts)
        info = f" ({n} on)" if n else ""
        keys = f" q quit   ↑↓ nav   SPACE toggle{info}   ⏎ chat   PgUp/Dn preview   Tab→sidebar "
    try:
        win.addstr(max_y - 1, 0, keys[:max_x - 1], _cp(_C_FOOTER) | curses.A_BOLD)
    except curses.error:
        pass


# ── full render ────────────────────────────────────────────────────────────────

def _render(win, snap: Snapshot, cfg: TuiConfig, ctx_items: list[str],
            focus: int, sidebar_sel: int, sidebar_scroll: int,
            srv_scroll: int, ctx_idx: int, ctx_scroll: int, prev_scroll: int,
            interval: int, next_refresh: float) -> None:
    win.erase()
    max_y, max_x = win.getmaxyx()
    cx = SIDEBAR_W + 1
    cw = max(10, max_x - cx - 1)

    _draw_header(win, interval, next_refresh)
    _draw_sidebar(win, focus == FOCUS_SIDEBAR, sidebar_sel, sidebar_scroll)

    row = 2
    row = _draw_servers(win, snap, row, cx, cw, srv_scroll)
    if row < max_y - 5:
        row = _draw_memory(win, snap, row, cx, cw)
    if row < max_y - 5:
        row = _draw_tasks(win, snap, row, cx, cw)
    if row < max_y - 3:
        _draw_contexts(win, ctx_items, cfg, focus == FOCUS_CONTEXTS,
                       ctx_idx, ctx_scroll, prev_scroll, row, cx, cw)

    _draw_footer(win, focus, cfg)
    win.refresh()


# ── main loop ─────────────────────────────────────────────────────────────────

def run(interval: int = 2) -> None:
    """Entry point called by `mlx tui`."""
    def _main(win: "curses._CursesWindow") -> None:
        _init_colors()
        curses.cbreak()
        curses.noecho()
        win.keypad(True)
        win.nodelay(True)
        curses.curs_set(0)

        snap      = Snapshot()
        snap.refresh()
        cfg       = TuiConfig()
        ctx_items = _list_contexts()

        focus          = FOCUS_SIDEBAR
        sidebar_sel    = _SELECTABLES[0]
        sidebar_scroll = 0
        srv_scroll     = 0
        ctx_idx        = 0
        ctx_scroll     = 0
        prev_scroll    = 0

        next_refresh = time.time() + interval

        while True:
            max_y, _ = win.getmaxyx()
            vis_sidebar = max_y - 4
            vis_ctx     = max(1, max_y - 14)

            sidebar_scroll = _sidebar_scroll_for(sidebar_sel, sidebar_scroll, vis_sidebar)

            _render(win, snap, cfg, ctx_items,
                    focus, sidebar_sel, sidebar_scroll,
                    srv_scroll, ctx_idx, ctx_scroll, prev_scroll,
                    interval, next_refresh)

            deadline = min(next_refresh, time.time() + 0.25)
            while time.time() < deadline:
                ch = win.getch()
                if ch == -1:
                    time.sleep(0.05)
                    continue

                # ── global ─────────────────────────────────────────────────
                if ch in (ord("q"), ord("Q"), 3):
                    return

                if ch in (ord("r"), ord("R")):
                    ctx_items = _list_contexts()
                    next_refresh = 0
                    break

                if ch == ord("\t"):
                    focus = FOCUS_CONTEXTS if focus == FOCUS_SIDEBAR else FOCUS_SIDEBAR
                    break

                if ch == curses.KEY_RESIZE:
                    curses.resizeterm(*win.getmaxyx())
                    break

                # ── sidebar ────────────────────────────────────────────────
                if focus == FOCUS_SIDEBAR:
                    if ch in (curses.KEY_UP, ord("k")):
                        sidebar_sel    = _sidebar_move(sidebar_sel, -1)
                        sidebar_scroll = _sidebar_scroll_for(sidebar_sel, sidebar_scroll, vis_sidebar)
                        break

                    if ch in (curses.KEY_DOWN, ord("j")):
                        sidebar_sel    = _sidebar_move(sidebar_sel, +1)
                        sidebar_scroll = _sidebar_scroll_for(sidebar_sel, sidebar_scroll, vis_sidebar)
                        break

                    if ch in (curses.KEY_ENTER, ord("\n"), ord("\r")):
                        _, argv, mode = _SIDEBAR[sidebar_sel]
                        if not argv:
                            break
                        if mode == "chat":
                            _tui_chat(win, snap)
                        elif mode == "serve":
                            _serve_bg(win)
                            snap.refresh()
                        else:
                            label = _SIDEBAR[sidebar_sel][0]
                            _run_capture(win, _mlx(*argv), label)
                        break

                    if ch in (curses.KEY_PPAGE,):
                        srv_scroll = max(0, srv_scroll - 1)
                        break
                    if ch in (curses.KEY_NPAGE,):
                        srv_scroll = min(max(0, len(snap.servers) - 1), srv_scroll + 1)
                        break

                # ── contexts ───────────────────────────────────────────────
                else:
                    if ch in (curses.KEY_UP, ord("k")):
                        ctx_idx    = max(0, ctx_idx - 1)
                        ctx_scroll = max(0, min(ctx_scroll, ctx_idx))
                        prev_scroll = 0
                        break

                    if ch in (curses.KEY_DOWN, ord("j")):
                        ctx_idx = min(max(0, len(ctx_items) - 1), ctx_idx + 1)
                        if ctx_idx - ctx_scroll >= vis_ctx:
                            ctx_scroll = ctx_idx - vis_ctx + 1
                        prev_scroll = 0
                        break

                    if ch == ord(" "):
                        if ctx_items:
                            cfg.toggle(ctx_items[ctx_idx])
                        break

                    if ch in (curses.KEY_ENTER, ord("\n"), ord("\r")):
                        sel = sorted(cfg.selected_contexts)
                        names = sel if sel else ([ctx_items[ctx_idx]] if ctx_items else [])
                        system = _build_system_prompt(names) if names else None
                        _tui_chat(win, snap, system=system)
                        break

                    if ch == curses.KEY_PPAGE:
                        prev_scroll = max(0, prev_scroll - 5)
                        break
                    if ch == curses.KEY_NPAGE:
                        prev_scroll += 5
                        break

            if time.time() >= next_refresh:
                snap.refresh()
                ctx_items    = _list_contexts()
                next_refresh = time.time() + interval
                srv_scroll   = min(srv_scroll, max(0, len(snap.servers) - 1))

    curses.wrapper(_main)
