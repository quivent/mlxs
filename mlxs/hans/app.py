"""mlx hans — TUI for mlxs."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.reactive import reactive
    from textual.widget import Widget
    from textual.widgets import Input, Label, Static
except ModuleNotFoundError as e:  # pragma: no cover
    sys.stderr.write(
        "mlx hans needs the `textual` package.\n"
        "Install it with:  pip3 install --user --break-system-packages textual\n"
        f"({e})\n"
    )
    raise SystemExit(1) from e


# --------------------------------------------------------------------------
# Backend discovery + launch
# --------------------------------------------------------------------------


_SCAN_PORTS = (8081, 8082, 8083, 8084, 8085, 8087, 8088, 8089)


def _classify_model(model_id: str) -> Optional[str]:
    """Return 'qwen' if the model_id is a qwen/huihui 27B, 'llama' if it's
    Llama-3.3-70B, else None (skipping the small llamas-1B/3B drafters).
    """
    s = (model_id or "").lower()
    if "qwen" in s or "huihui" in s:
        return "qwen"
    if ("llama-3.3" in s) or ("llama" in s and "70b" in s) or ("llama" in s and "70-b" in s):
        return "llama"
    return None


def _port_alive(port: int, timeout: float = 0.4) -> bool:
    """True if either /health (mlxs) or /v1/models (any OpenAI-compat
    server, including llama.cpp's llama-server) on `port` responds 2xx.
    """
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}{path}", timeout=timeout
            ) as r:
                if 200 <= r.status < 300:
                    return True
        except (urllib.error.URLError, OSError):
            continue
    return False


def _parse_serve_args(cmdline: str) -> dict[str, str]:
    """Extract `--model` and `--port` from a server cmdline.

    Handles both mlxs (`mlxs serve --fg --model X --port Y`) and llama.cpp
    (`llama-server -m X --port Y` or `--model X`).
    """
    parts = cmdline.split()
    out: dict[str, str] = {}
    for i, tok in enumerate(parts):
        if i + 1 >= len(parts):
            continue
        if tok in ("--model", "-m"):
            out["model"] = parts[i + 1]
        elif tok in ("--port", "-p"):
            out["port"] = parts[i + 1]
    return out


def _scan_processes() -> list[tuple[int, str, str, int]]:
    """Return (port, label, model_id, pid) tuples for every running
    mlxs/llama.cpp server we can identify via `ps` cmdlines.
    """
    found: list[tuple[int, str, str, int]] = []
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid,command"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (subprocess.SubprocessError, OSError):
        return found
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        # First whitespace-separated token is the pid; the rest is the cmdline
        pid_s, _, cmdline = line.partition(" ")
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        is_mlxs = ("mlxs serve --fg" in cmdline) or ("mlxs.serve" in cmdline)
        is_llamacpp = (
            "llama-server" in cmdline
            or "llama_server" in cmdline
            or "/llama.cpp/" in cmdline
        )
        if not (is_mlxs or is_llamacpp):
            continue
        flags = _parse_serve_args(cmdline)
        model = flags.get("model", "")
        port_s = flags.get("port", "")
        if not model:
            continue
        label = _classify_model(model)
        if not label:
            continue
        try:
            port = int(port_s) if port_s else (8080 if is_llamacpp else 0)
        except ValueError:
            continue
        if not port:
            continue
        if not _port_alive(port):
            continue
        found.append((port, label, model, pid))
    return found


def _scan_ports_via_http() -> Optional[tuple[int, str, str]]:
    """Probe each known port for OpenAI-compatible /v1/models. Used as a
    fallback when ps-based detection misses (e.g. a server we don't have a
    cmdline pattern for, or when /proc isn't readable).

    Heuristic for the alias-registry-vs-loaded-model issue: if the response
    has a single entry, trust it. If multiple, take the LAST one — that's
    the loaded model in mlxs and benign in llama.cpp (which only returns
    one anyway).
    """
    for port in _SCAN_PORTS:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=0.4
            ) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, ValueError):
            continue
        entries = data.get("data") or []
        if not entries:
            continue
        candidate = entries[-1].get("id") or ""
        if len(entries) == 1:
            candidate = entries[0].get("id") or candidate
        label = _classify_model(candidate)
        if label:
            return (port, label, candidate)
        # Last entry didn't classify; try ANY entry (covers weird orderings)
        for e in entries:
            mid = e.get("id") or ""
            label = _classify_model(mid)
            if label:
                return (port, label, mid)
    return None


def find_backend() -> Optional[tuple[int, str, str, Optional[int]]]:
    """Find a running qwen or llama-70B OpenAI-compat server.

    Order:
      1. `ps`-based scan (precise — catches mlxs and llama.cpp by name)
      2. `/v1/models` HTTP probe across known ports (universal fallback)
    Returns (port, label, model_id, pid) — pid is None if discovered via HTTP
    probe (we don't know the process); set by ps scan when we do.
    """
    procs = _scan_processes()
    if procs:
        return procs[0]
    http = _scan_ports_via_http()
    if http:
        port, label, model = http
        return (port, label, model, None)
    return None


def probe_mtp_endpoint(port: int, timeout: float = 1.5) -> bool:
    """Return True iff the server on `port` exposes
    `/v1/mtp/chat/completions` (mlxs only — llama.cpp does not).

    We POST a deliberately-malformed body so the server short-circuits on
    validation: mlxs returns 400 or 503 (route exists, body bad), llama.cpp
    returns 404 (route does not exist). Either way no generation runs.
    """
    body = b'{"messages":[],"max_tokens":1}'
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/mtp/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            # 200/2xx means the route handled the (empty) body somehow.
            return 200 <= r.status < 600 and r.status != 404
    except urllib.error.HTTPError as e:
        # Any non-404 HTTP error means the route exists and rejected the body.
        return e.code != 404
    except (urllib.error.URLError, OSError):
        return False


# --------------------------------------------------------------------------
# Cooperative-grammar tool execution
# --------------------------------------------------------------------------


_TOOL_NAMES = ("ls", "find", "grep", "read", "write")
_READONLY_TOOLS = ("ls", "find", "grep", "read")
_MAX_TOOL_ROUNDS = 4  # cap auto-loop depth per user turn

# Backtick-extraction regex: anything inside a single pair of backticks on a
# single line. The model is instructed to write commands this way.
_BACKTICK_RX = re.compile(r"`([^`\n]+)`")


def _parse_tool_args(name: str, args: list[str]) -> Optional[dict[str, Any]]:
    """Map a tokenized command line to a kwargs dict for fn_tools.call_tool().

    Returns None if the command is malformed (e.g. missing required args),
    in which case the caller treats it as not-a-tool-call.
    """
    if name == "ls":
        kwargs: dict[str, Any] = {}
        positional: list[str] = []
        for a in args:
            if a == "--hidden":
                kwargs["hidden"] = True
            elif a.startswith("--"):
                continue
            else:
                positional.append(a)
        if positional:
            kwargs["path"] = positional[0]
        return kwargs
    if name == "find":
        if not args:
            return None
        kwargs = {"pattern": args[0]}
        if len(args) >= 2:
            kwargs["root"] = args[1]
        if len(args) >= 3:
            try:
                kwargs["max_results"] = int(args[2])
            except ValueError:
                pass
        return kwargs
    if name == "grep":
        kwargs = {}
        positional = []
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("-i", "--case-insensitive"):
                kwargs["case_insensitive"] = True
            elif a == "--include" and i + 1 < len(args):
                kwargs["include"] = args[i + 1]
                i += 1
            elif a.startswith("--"):
                pass
            else:
                positional.append(a)
            i += 1
        if not positional:
            return None
        kwargs["pattern"] = positional[0]
        if len(positional) >= 2:
            kwargs["path"] = positional[1]
        return kwargs
    if name == "read":
        if not args:
            return None
        kwargs = {"path": args[0]}
        if len(args) >= 2:
            try:
                kwargs["offset"] = int(args[1])
            except ValueError:
                pass
        if len(args) >= 3:
            try:
                kwargs["limit"] = int(args[2])
            except ValueError:
                pass
        return kwargs
    if name == "write":
        if len(args) < 2:
            return None
        kwargs = {"path": args[0], "content": args[1]}
        if len(args) >= 3 and args[2] == "--append":
            kwargs["append"] = True
        return kwargs
    return None


def _extract_tool_calls(text: str) -> list[tuple[str, dict[str, Any], str]]:
    """Scan an assistant message for backticked tool invocations.

    Returns a list of (name, kwargs, raw_cmd) tuples. Skips backticks that
    aren't recognizable as one of the five primitives.
    """
    out: list[tuple[str, dict[str, Any], str]] = []
    for m in _BACKTICK_RX.findall(text or ""):
        cmd = m.strip()
        try:
            parts = shlex.split(cmd)
        except ValueError:
            continue
        if not parts or parts[0] not in _TOOL_NAMES:
            continue
        kwargs = _parse_tool_args(parts[0], parts[1:])
        if kwargs is None:
            continue
        out.append((parts[0], kwargs, cmd))
    return out


def _format_tool_result(name: str, result: dict) -> str:
    """Render a fn_tools result into a compact text block for the assistant
    to consume on the next turn.
    """
    if "error" in result:
        return f"error: {result['error']}"
    if name == "ls":
        entries = result.get("entries") or []
        rows = []
        for e in entries:
            tag = "/" if e.get("type") == "dir" else ""
            sz = e.get("size", 0)
            rows.append(f"  {e.get('name','?')}{tag}\t{sz}")
        return f"{result.get('path','?')}  ({result.get('count',0)} entries)\n" + "\n".join(rows)
    if name == "find":
        matches = result.get("matches") or []
        head = f"{len(matches)} match(es) for {result.get('pattern','?')}"
        if result.get("truncated"):
            head += " [truncated]"
        return head + "\n" + "\n".join(f"  {p}" for p in matches[:50])
    if name == "grep":
        matches = result.get("matches") or []
        head = f"{len(matches)} hit(s) for /{result.get('pattern','?')}/"
        if result.get("truncated"):
            head += " [truncated]"
        rows = [
            f"  {m.get('file','?')}:{m.get('line','?')}  {m.get('text','')}"
            for m in matches[:60]
        ]
        return head + "\n" + "\n".join(rows)
    if name == "read":
        total = result.get("total_lines")
        ret = result.get("returned")
        head = f"{result.get('path','?')}  ({ret}/{total} lines from offset {result.get('offset',0)})"
        return head + "\n" + (result.get("content") or "")
    if name == "write":
        return (
            f"wrote {result.get('bytes',0)} bytes "
            f"({result.get('mode','?')}) to {result.get('path','?')}"
        )
    return json.dumps(result)


def _execute_tool(name: str, kwargs: dict[str, Any]) -> dict:
    """Dispatch through mlxs.fn_tools.call_tool. Returns the raw result dict."""
    try:
        from mlxs.fn_tools import call_tool
    except Exception as e:  # noqa: BLE001
        return {"error": f"fn_tools unavailable: {e}"}
    return call_tool(name, kwargs)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

STYLES_PATH = str(Path(__file__).with_name("styles.tcss"))

VERSION = "0.1.0"
MODEL_NAME = "llama-3.3-70b-instruct"
MODEL_EFFORT = "local inference · mlxs routing"

CAPTAIN_ART = (
    "  ▄▄██████▄▄  \n"
    "  ▄▄▄▄▄▄▄▄▄▄  \n"
    " █▀▀▀▀▀▀▀▀▀▀█ \n"
    " █  ██    ██ █\n"
    " █  ▀▀    ▀▀ █\n"
    " █▄▄▄▄▄▄▄▄▄▄█ \n"
    "  █  █  █  █  "
)

WELCOME_BANNER = (
    " ╻ ╻┏━┓┏┓╻┏━┓  ┏━╸┏━┓╺┳┓┏━╸\n"
    " ┣━┫┣━┫┃┗┫┗━┓  ┃  ┃ ┃ ┃┃┣╸ \n"
    " ╹ ╹╹ ╹╹ ╹┗━┛  ┗━╸┗━┛╺┻┛┗━╸"
)

# Nautical palette — brass for captain rank, sea blue for depth
BRASS = "#c9a961"
SEA   = "#4a7a9e"
FOAM  = "#7fb3c9"
WHEEL = "⎈"   # ship's wheel glyph

CANNED_REPLY = (
    "Standing by, Captain. Streaming wiring is next — this turn is a "
    "placeholder echo to confirm the UI flow.\n\n"
    "When [accent]mlxs[/accent] is hooked in for real, this is where the "
    "streamed response lands."
)

SLASH_COMMANDS = [
    ("/help",       "Show available commands"),
    ("/clear",      "Clear the conversation (keeps system context)"),
    ("/context",    "Show the loaded system-prompt context"),
    ("/restart",    "Stop and relaunch the backend"),
    ("/cache-save", "Save the live KV cache to a file"),
    ("/cache-load", "Load a KV cache file into the live server"),
    ("/cache-clear","Evict the KV cache without saving"),
    ("/cache-status","Show KV cache stats"),
    ("/exit",       "Exit mlx hans"),
    ("/model",      "Switch model"),
    ("/cost",       "Show token / cost summary"),
    ("/compact",    "Compact prior turns"),
]

THINKING_FRAMES = [
    "⎈  Charting course",
    "⎈  Charting course.",
    "⎈  Charting course..",
    "⎈  Charting course...",
    "⎈  Charting course..",
    "⎈  Charting course.",
]


# --------------------------------------------------------------------------
# Sub-widgets
# --------------------------------------------------------------------------


class HeaderBar(Static):
    """Top header: captain + mlx hans + version, model stacked above path."""

    def render(self):
        from rich.table import Table
        home = os.path.expanduser("~")
        # Captain: brass cap-band row, rust body
        cap_band = f"[{BRASS}]  ▄▄██████▄▄  [/{BRASS}]\n"
        body = "\n".join(CAPTAIN_ART.splitlines()[1:])
        left = cap_band + f"[#d97757]{body}[/#d97757]"
        center = (
            f"[{BRASS}]{WHEEL}[/{BRASS}]  "
            f"[#7a7a7d]Welcome aboard[/#7a7a7d]  "
            f"[{BRASS}]{WHEEL}[/{BRASS}]\n"
            f"[#d97757]{WELCOME_BANNER}[/#d97757]\n"
            f"[{SEA}]∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿[/{SEA}]"
        )
        right_top = (
            f"[{BRASS}]{WHEEL}[/{BRASS}] "
            f"[b #e8e8e8]Hans Code[/b #e8e8e8] "
            f"[#a0a0a0]v{VERSION}[/#a0a0a0]"
        )
        right_mid = f"[#d97757]{MODEL_EFFORT}[/#d97757]"
        right_bot = f"[{FOAM}]⚓[/{FOAM}] [#d97757]{home}[/#d97757]"
        right = f"{right_top}\n{right_mid}\n{right_bot}"
        tbl = Table.grid(expand=True, padding=(0, 2))
        tbl.add_column(justify="left", no_wrap=True)
        tbl.add_column(justify="center", ratio=1, no_wrap=True)
        tbl.add_column(justify="left", no_wrap=True)
        tbl.add_row(left, center, right)
        return tbl


class ContextBar(Static):
    """Visual context-window usage bar.

    Three regions: system-prompt usage (FOAM blue), chat usage (accent
    orange), unused (dim). All values are token-estimated as chars/4 for
    speed; close enough for a budget gauge.
    """

    DEFAULT_MAX_CONTEXT = 32768  # matches the hive-qwen / default profile --max-context

    def render(self):
        app = self.app
        max_ctx = self.DEFAULT_MAX_CONTEXT
        sys_chars = len(getattr(app, "context_text", "") or "")
        msgs = getattr(app, "messages", []) or []
        chat_chars = sum(
            len(m.get("content", "") or "")
            for m in msgs
            if m.get("role") != "system"
        )
        sys_tok = sys_chars // 4
        chat_tok = chat_chars // 4
        total_tok = sys_tok + chat_tok

        width = 36
        sys_cells = max(0, min(width, int(round(width * sys_tok / max_ctx))))
        chat_cells = max(0, min(width - sys_cells, int(round(width * chat_tok / max_ctx))))
        empty_cells = max(0, width - sys_cells - chat_cells)
        # Force at least 1 cell when sys is non-zero, so a loaded context is
        # always visible even if it's tiny relative to the window.
        if sys_tok > 0 and sys_cells == 0 and width > 0:
            sys_cells = 1
            empty_cells = max(0, empty_cells - 1)

        bar = (
            f"[{FOAM}]{'█' * sys_cells}[/{FOAM}]"
            f"[#d97757]{'█' * chat_cells}[/#d97757]"
            f"[#3a3a3c]{'░' * empty_cells}[/#3a3a3c]"
        )
        ctx_name = getattr(app, "context_name", None) or "none"
        active_dot = (
            f"[#87b87f]●[/#87b87f]" if sys_tok > 0
            else f"[#d8a657]●[/#d8a657]"
        )
        return (
            f"{active_dot} [#7a7a7d]ctx[/#7a7a7d] {bar}  "
            f"[{FOAM}]sys {sys_tok:,}t[/{FOAM}] · "
            f"[#d97757]chat {chat_tok:,}t[/#d97757] · "
            f"[#a0a0a0]{total_tok:,}/{max_ctx:,}[/#a0a0a0]  "
            f"[#7a7a7d]({ctx_name})[/#7a7a7d]"
        )


class StatusBar(Static):
    """Bottom status row: backend state, tokens, hints."""

    tokens: reactive[int] = reactive(0)

    def __init__(self, **kw):
        super().__init__(**kw)
        # Random reasonable token count so it looks alive
        self.tokens = random.randint(1100, 4800)

    def _backend_segment(self) -> str:
        """Read live backend state from the App and format a colored label."""
        app = self.app
        port = getattr(app, "backend_port", None)
        label = getattr(app, "backend_label", None)
        state = getattr(app, "backend_state", "detecting")
        ctx = getattr(app, "context_name", None)
        # Lost state takes precedence over port/label being set — the server
        # was alive at one point but isn't responding now.
        if state == "lost":
            tag = f"{label} :{port}" if (port and label) else "backend"
            return f"[#d97757]●[/#d97757]  [{SEA}]{tag} LOST[/{SEA}]  [#d97757]/restart[/#d97757]"
        if port and label and state == "ready":
            dot = "[#87b87f]●[/#87b87f]"
            ctx_tag = f"  [#7a7a7d]ctx:{ctx}[/#7a7a7d]" if ctx else "  [#d8a657]ctx:none[/#d8a657]"
            return f"{dot}  [{SEA}]{label} :{port}[/{SEA}]{ctx_tag}"
        if state == "starting":
            return f"[#d8a657]●[/#d8a657]  [{SEA}]starting…[/{SEA}]"
        if state == "failed":
            return f"[#d97757]●[/#d97757]  [{SEA}]no backend[/{SEA}]"
        return f"[#a0a0a0]●[/#a0a0a0]  [{SEA}]detecting…[/{SEA}]"

    def render(self):
        from rich.table import Table
        tbl = Table.grid(expand=True)
        tbl.add_column(justify="left", no_wrap=True)
        tbl.add_column(justify="right", ratio=1, no_wrap=True)
        left = (
            f"[{FOAM}]⚓[/{FOAM}]  "
            f"[#a0a0a0]{self.tokens:,}t[/#a0a0a0]  "
            f"{self._backend_segment()}"
        )
        right = "[#7a7a7d]^C exit · / cmd · @ file · ↑ hist[/#7a7a7d]"
        tbl.add_row(left, right)
        return tbl


class UserTurn(Static):
    """One user turn — left dim bar with role label."""

    DEFAULT_CSS = ""

    def __init__(self, text: str, **kw):
        super().__init__(**kw)
        self._text = text
        self.add_class("user-turn")

    def render(self) -> str:
        return (
            "[#7a7a7d]> User[/#7a7a7d]\n"
            f"[#d4d4d4]{self._text}[/#d4d4d4]"
        )


class AssistantTurn(Static):
    """One assistant turn — accent glyph + indented body."""

    def __init__(self, text: str, **kw):
        super().__init__(**kw)
        self._text = text
        self.add_class("assistant-turn")

    def render(self) -> str:
        # Asterisk-shaped glyph followed by "Assistant" label, then body
        return (
            "[#d97757][b]✻ Assistant[/b][/#d97757]\n"
            f"  [#e6e6e6]{self._text}[/#e6e6e6]"
        )


class ToolCard(Static):
    """Collapsed-by-default tool/edit card with chevron expand."""

    expanded: reactive[bool] = reactive(False)

    def __init__(self, label: str, body: str, **kw):
        super().__init__(**kw)
        self._label = label
        self._body = body
        self.add_class("tool-card")

    def watch_expanded(self, value: bool) -> None:
        self.set_class(value, "expanded")
        self.refresh()

    def on_click(self) -> None:
        self.expanded = not self.expanded

    def render(self) -> str:
        chev = "▾" if self.expanded else "▸"
        head = (
            f"[#d97757]{chev}[/#d97757] "
            f"[#a0a0a0]{self._label}[/#a0a0a0]"
        )
        if self.expanded:
            return head + "\n" + f"[#b8b8b8]{self._body}[/#b8b8b8]"
        return head


class ThinkingIndicator(Static):
    """Animated assistant-thinking row with rotating glyphs."""

    frame_idx: reactive[int] = reactive(0)

    def __init__(self, **kw):
        super().__init__(**kw)
        self._timer = None

    def start(self) -> None:
        self.add_class("active")
        self.refresh()
        # Animate ~5 fps
        self._timer = self.set_interval(0.18, self._advance)

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.remove_class("active")
        self.refresh()

    def _advance(self) -> None:
        self.frame_idx = (self.frame_idx + 1) % len(THINKING_FRAMES)

    def render(self) -> str:
        frame = THINKING_FRAMES[self.frame_idx]
        return f"[#d97757]{frame}[/#d97757]  [#7a7a7d](esc to interrupt)[/#7a7a7d]"


class SlashPalette(Static):
    """Command palette shown above input when prefix is `/`."""

    selected: reactive[int] = reactive(0)
    items: reactive[list] = reactive(list, recompose=False)

    def __init__(self, **kw):
        super().__init__(**kw)
        self.items = list(SLASH_COMMANDS)

    def show(self, query: str) -> None:
        q = (query or "/").lower()
        items = [c for c in SLASH_COMMANDS if c[0].startswith(q)]
        if not items:
            self.remove_class("visible")
            return
        self.items = items
        if self.selected >= len(items):
            self.selected = 0
        self.add_class("visible")
        self.refresh()

    def hide(self) -> None:
        self.remove_class("visible")

    def cycle(self, delta: int) -> None:
        if not self.items:
            return
        self.selected = (self.selected + delta) % len(self.items)
        self.refresh()

    def chosen(self) -> Optional[str]:
        if not self.items:
            return None
        return self.items[self.selected][0]

    def render(self) -> str:
        if not self.items:
            return ""
        lines = ["[#7a7a7d]Slash commands[/#7a7a7d]"]
        for i, (cmd, desc) in enumerate(self.items):
            sel = i == self.selected
            if sel:
                lines.append(
                    f"[on #3a3a3c][b][#d97757]{cmd}[/#d97757]"
                    f"  [#c0c0c0]{desc}[/#c0c0c0][/b][/on #3a3a3c]"
                )
            else:
                lines.append(
                    f"[#d97757]{cmd}[/#d97757]  [#7a7a7d]{desc}[/#7a7a7d]"
                )
        return "\n".join(lines)


class MentionsPopover(Static):
    """File @-mention autocomplete."""

    selected: reactive[int] = reactive(0)
    items: reactive[list] = reactive(list, recompose=False)

    def show(self, query: str) -> None:
        q = (query or "").lower()
        try:
            entries = sorted(
                p for p in os.listdir(".") if not p.startswith(".")
            )
        except OSError:
            entries = []
        if q:
            entries = [e for e in entries if q in e.lower()]
        entries = entries[:6]
        if not entries:
            self.remove_class("visible")
            return
        self.items = entries
        if self.selected >= len(entries):
            self.selected = 0
        self.add_class("visible")
        self.refresh()

    def hide(self) -> None:
        self.remove_class("visible")

    def cycle(self, delta: int) -> None:
        if not self.items:
            return
        self.selected = (self.selected + delta) % len(self.items)
        self.refresh()

    def chosen(self) -> Optional[str]:
        if not self.items:
            return None
        return self.items[self.selected]

    def render(self) -> str:
        if not self.items:
            return ""
        lines = ["[#7a7a7d]@ files in cwd[/#7a7a7d]"]
        for i, name in enumerate(self.items):
            kind = "📁" if Path(name).is_dir() else "📄"
            sel = i == self.selected
            if sel:
                lines.append(
                    f"[on #3a3a3c][b][#d97757]{kind}[/#d97757]"
                    f"  [#c0c0c0]{name}[/#c0c0c0][/b][/on #3a3a3c]"
                )
            else:
                lines.append(
                    f"[#d97757]{kind}[/#d97757]  [#b8b8b8]{name}[/#b8b8b8]"
                )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------


class HansApp(App):
    """The Hans TUI — Claude Code-styled placeholder."""

    CSS_PATH = STYLES_PATH

    BINDINGS = [
        Binding("ctrl+c", "quit", "Exit", show=False),
        Binding("ctrl+d", "quit", "Exit", show=False),
        Binding("ctrl+l", "clear_conv", "Clear", show=False),
        Binding("escape", "dismiss_overlay", "Dismiss overlays", show=False),
        Binding("up", "history_prev", "History prev", show=False),
        Binding("down", "history_next", "History next", show=False),
        Binding("tab", "complete", "Complete selection", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.history: list[str] = []
        self.hist_idx: int = -1
        # Backend state — populated on mount via _init_backend()
        self.backend_port: Optional[int] = None
        self.backend_label: Optional[str] = None  # "qwen" or "llama"
        self.backend_model_id: str = ""
        self.backend_pid: Optional[int] = None  # for /restart
        self.backend_state: str = "detecting"  # detecting | starting | ready | lost | failed
        self.backend_supports_mtp: bool = False  # mlxs has /v1/mtp/...; llama.cpp doesn't
        self._missed_health_polls: int = 0  # consecutive misses → flip to "lost"
        self.context_name: Optional[str] = None  # e.g. "tooling-qwen"
        self.context_text: str = ""              # full system-prompt content
        # Multi-turn message history sent to the API. Reset whenever the
        # backend changes so the system message at index 0 stays correct.
        self.messages: list[dict] = []

    # ---- compose ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield HeaderBar(id="header")

        yield Static(
            f"[{BRASS}]{WHEEL}[/{BRASS}]  [#7a7a7d]"
            "[#d97757]/help[/#d97757] for shortcuts   "
            "[#d97757]/[/#d97757] for the command palette   "
            "[#d97757]@[/#d97757] to mention a file   "
            "[#d97757]Ctrl+C[/#d97757] twice to exit"
            "[/#7a7a7d]",
            id="hints",
        )

        with Vertical(id="input-wrap"):
            with Horizontal(id="input-frame"):
                yield Label(WHEEL, id="prompt-glyph")
                yield Input(
                    placeholder="Try \"how does this codebase work?\"",
                    id="prompt-input",
                )
        yield SlashPalette(id="palette")
        yield MentionsPopover(id="mentions")

        yield VerticalScroll(id="conversation")
        yield ThinkingIndicator(id="thinking")

        yield ContextBar(id="ctxbar")
        yield StatusBar(id="status")

    # ---- lifecycle --------------------------------------------------------

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()
        # Kick off backend detection / launch off the event loop
        self.run_worker(self._init_backend(), exclusive=True)
        # Liveness poll — every 6 s probe the backend. Two consecutive
        # misses flip backend_state to "lost"; recovery flips it back.
        self.set_interval(6.0, self._poll_health)

    # ---- backend lifecycle ------------------------------------------------

    def _post_status(self, text: str, tone: str = "info") -> None:
        """Drop a one-line status into the conversation pane."""
        color = {
            "info": FOAM,
            "ok":   "#87b87f",
            "warn": "#d8a657",
            "err":  "#d97757",
        }.get(tone, FOAM)
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(Static(f"[{color}]⎈ {text}[/{color}]", classes="dim"))
        conv.scroll_end(animate=False)

    def _load_tooling_context(self) -> None:
        """Compose the full system prompt for the chat session:

          1. captain-kamnes.md           — principal / chain-of-command
          2. supervisor.md               — supervision-system doctrine
          3. ~/.supervision/orders.md    — LIVE standing orders (if present)
          4. tooling-<label>.md          — fs primitives + cooperative grammar

        All four layers concatenated into a single system message at
        self.messages[0]. Layers are skipped silently if missing so a fresh
        clone without ~/.supervision still works.
        """
        if not self.backend_label:
            return
        tooling_name = f"tooling-{self.backend_label}"
        try:
            from mlxs.context import read_context
            tooling = read_context(tooling_name)
            principal = read_context("captain-kamnes") or ""
            supervisor = read_context("supervisor") or ""
        except Exception:  # noqa: BLE001
            tooling = None
            principal = ""
            supervisor = ""
        orders = ""
        orders_path = os.path.expanduser("~/.supervision/orders.md")
        try:
            if os.path.isfile(orders_path):
                with open(orders_path, "r", encoding="utf-8", errors="replace") as f:
                    orders = f.read().strip()
        except OSError:
            orders = ""

        if not tooling:
            self.context_name = None
            self.context_text = ""
            return

        layers: list[tuple[str, str]] = []
        if principal:
            layers.append(("captain-kamnes", principal))
        if supervisor:
            layers.append(("supervisor", supervisor))
        if orders:
            layers.append((
                "live-orders",
                "# Current Standing Orders\n\n"
                "Below is the live content of ~/.supervision/orders.md "
                "as of session start. Re-read with `read ~/.supervision/orders.md` "
                "if you suspect drift.\n\n" + orders,
            ))
        layers.append((tooling_name, tooling))

        merged = "\n\n---\n\n".join(t.strip() for _, t in layers)
        self.context_name = " + ".join(name for name, _ in layers)
        self.context_text = merged

        # Seed the system message at index 0; preserve any user/assistant
        # turns the user already typed during cold-start.
        non_system = [m for m in self.messages if m.get("role") != "system"]
        self.messages = [{"role": "system", "content": merged}] + non_system

    async def _init_backend(self) -> None:
        backend = find_backend()
        if backend:
            self.backend_port, self.backend_label, self.backend_model_id, self.backend_pid = backend
            self.backend_state = "ready"
            self._missed_health_polls = 0
            # Probe whether the server exposes /v1/mtp/chat/completions
            # (mlxs only). On llama.cpp this returns False and we use the
            # standard endpoint for everyone — keeps Hans portable.
            self.backend_supports_mtp = await asyncio.to_thread(
                probe_mtp_endpoint, self.backend_port
            )
            self._load_tooling_context()
            ctx_tag = (
                f" · context: {self.context_name}.md ({len(self.context_text)} chars)"
                if self.context_name else " · context: none"
            )
            mtp_tag = " · MTP" if self.backend_supports_mtp else " · stock"
            pid_tag = f" pid={self.backend_pid}" if self.backend_pid else ""
            self._post_status(
                f"Connected to {self.backend_label} on port {self.backend_port}"
                f"{pid_tag} ({self.backend_model_id}){mtp_tag}{ctx_tag}",
                tone="ok",
            )
            self._refresh_status_bar()
            return

        self.backend_state = "starting"
        self._refresh_status_bar()
        self._post_status(
            "No qwen or llama-70B server running — starting qwen…",
            tone="info",
        )
        await self._launch_backend("qwen")

    async def _launch_backend(self, alias: str) -> None:
        """Spawn a backend and poll until /health (or /v1/models) reports
        ready. Surface progress as conversation status lines.

        Launcher resolution order:
          1. $MLXS_HANS_LAUNCH_CMD — explicit override (use a full shell-style
             command, e.g. "llama-server -m ~/models/qwen.gguf --port 8081"
             for a NixOS / Linux friend running llama.cpp).
          2. `mlx serve <alias>` if `mlx` is on PATH (mlxs case on macOS).
          3. Refuse and tell the user to start their server manually.
        """
        override = os.environ.get("MLXS_HANS_LAUNCH_CMD", "").strip()
        if override:
            cmd = shlex.split(os.path.expanduser(os.path.expandvars(override)))
            display = override
        elif shutil.which("mlx"):
            cmd = ["mlx", "serve", alias]
            display = " ".join(cmd)
        else:
            self.backend_state = "failed"
            self._refresh_status_bar()
            self._post_status(
                "No `mlx` on PATH and no $MLXS_HANS_LAUNCH_CMD set. Start your "
                "OpenAI-compatible server (e.g. `llama-server -m model.gguf "
                "--port 8081`), then resend.",
                tone="err",
            )
            return

        self._post_status(f"spawning: {display}", tone="info")
        try:
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except (OSError, FileNotFoundError) as e:
            self.backend_state = "failed"
            self._refresh_status_bar()
            self._post_status(f"failed to spawn `{display}`: {e}", tone="err")
            return

        # Poll up to 90 seconds. 27B Qwen typically loads in ~7s; the tooling
        # ack adds another ~9s; allow generous headroom for slower machines.
        deadline = 90
        last_status = ""
        for elapsed in range(deadline):
            await asyncio.sleep(1)
            backend = find_backend()
            if backend:
                self.backend_port, self.backend_label, self.backend_model_id, self.backend_pid = backend
                self.backend_state = "ready"
                self._missed_health_polls = 0
                self.backend_supports_mtp = await asyncio.to_thread(
                    probe_mtp_endpoint, self.backend_port
                )
                self._load_tooling_context()
                ctx_tag = (
                    f" · context: {self.context_name}.md"
                    if self.context_name else " · context: none"
                )
                mtp_tag = " · MTP" if self.backend_supports_mtp else " · stock"
                self._post_status(
                    f"{self.backend_label} ready on port {self.backend_port} "
                    f"({elapsed + 1}s){mtp_tag}{ctx_tag}",
                    tone="ok",
                )
                self._refresh_status_bar()
                return
            tick = elapsed + 1
            if tick in (3, 8, 15, 30, 60):
                msg = {
                    3:  "loading weights…",
                    8:  "compiling kernels (V5 mx.compile)…",
                    15: "loading MTP bank…",
                    30: "running tooling acknowledgment…",
                    60: "still starting (this is unusually slow)…",
                }[tick]
                if msg != last_status:
                    self._post_status(msg, tone="info")
                    last_status = msg

        self.backend_state = "failed"
        self._refresh_status_bar()
        self._post_status(
            f"`mlx serve {alias}` did not become ready within {deadline}s — "
            f"check `mlx log {alias}`",
            tone="err",
        )

    def _refresh_status_bar(self) -> None:
        """Update the bottom status row + context bar with live state."""
        for sel, cls in (("#status", StatusBar), ("#ctxbar", ContextBar)):
            try:
                self.query_one(sel, cls).refresh()
            except Exception:  # noqa: BLE001
                pass

    # ---- input change → palette / mentions visibility --------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        text = event.value
        palette = self.query_one("#palette", SlashPalette)
        mentions = self.query_one("#mentions", MentionsPopover)

        if text.startswith("/"):
            palette.show(text)
            mentions.hide()
            return

        # @mention triggers when the LAST token starts with @
        last = text.rsplit(" ", 1)[-1]
        if last.startswith("@"):
            mentions.show(last[1:])
            palette.hide()
            return

        palette.hide()
        mentions.hide()

    # ---- enter → submit ---------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return

        # Slash commands are intercepted
        if text.startswith("/"):
            self._handle_slash(text)
            self.query_one("#prompt-input", Input).value = ""
            self.query_one("#palette", SlashPalette).hide()
            return

        self.history.append(text)
        self.hist_idx = -1

        # Echo user turn
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(UserTurn(text))

        # Maybe show a tool card if the user mentioned a file (decorative)
        if "@" in text:
            for tok in text.split():
                if tok.startswith("@") and len(tok) > 1:
                    conv.mount(
                        ToolCard(
                            label=f"Read({tok[1:]})",
                            body=(
                                "  1  # placeholder file content\n"
                                "  2  # mlx hans does not yet read files\n"
                                "  3  # this card is part of the design match"
                            ),
                        )
                    )
                    break

        conv.scroll_end(animate=False)

        # Clear input, kick off thinking → real backend call
        self.query_one("#prompt-input", Input).value = ""
        self._show_thinking()
        self.messages.append({"role": "user", "content": text})
        self.run_worker(self._send_chat(), exclusive=False)

    # ---- key handling for palette navigation ----------------------------

    def on_key(self, event) -> None:
        palette = self.query_one("#palette", SlashPalette)
        mentions = self.query_one("#mentions", MentionsPopover)

        if palette.has_class("visible"):
            if event.key == "down":
                palette.cycle(+1)
                event.stop()
                event.prevent_default()
            elif event.key == "up":
                palette.cycle(-1)
                event.stop()
                event.prevent_default()
            elif event.key == "tab":
                self.action_complete()
                event.stop()
                event.prevent_default()
        elif mentions.has_class("visible"):
            if event.key == "down":
                mentions.cycle(+1)
                event.stop()
                event.prevent_default()
            elif event.key == "up":
                mentions.cycle(-1)
                event.stop()
                event.prevent_default()
            elif event.key == "tab":
                self.action_complete()
                event.stop()
                event.prevent_default()

    # ---- actions ----------------------------------------------------------

    def action_dismiss_overlay(self) -> None:
        self.query_one("#palette", SlashPalette).hide()
        self.query_one("#mentions", MentionsPopover).hide()

    def action_clear_conv(self) -> None:
        conv = self.query_one("#conversation", VerticalScroll)
        conv.remove_children()
        # Preserve only the system message so the model keeps its tooling
        # awareness across /clear.
        self.messages = [m for m in self.messages if m.get("role") == "system"]
        ctx_note = (
            f" · context [b]{self.context_name}.md[/b] kept"
            if self.context_name else ""
        )
        conv.mount(
            Static(
                f"[#7a7a7d]Conversation cleared.{ctx_note}[/#7a7a7d]",
                classes="dim",
            )
        )

    def action_history_prev(self) -> None:
        if not self.history:
            return
        if self.hist_idx == -1:
            self.hist_idx = len(self.history) - 1
        else:
            self.hist_idx = max(0, self.hist_idx - 1)
        self.query_one("#prompt-input", Input).value = self.history[self.hist_idx]

    def action_history_next(self) -> None:
        if not self.history or self.hist_idx == -1:
            return
        self.hist_idx += 1
        if self.hist_idx >= len(self.history):
            self.hist_idx = -1
            self.query_one("#prompt-input", Input).value = ""
        else:
            self.query_one("#prompt-input", Input).value = self.history[self.hist_idx]

    def action_complete(self) -> None:
        palette = self.query_one("#palette", SlashPalette)
        mentions = self.query_one("#mentions", MentionsPopover)
        inp = self.query_one("#prompt-input", Input)

        if palette.has_class("visible"):
            chosen = palette.chosen()
            if chosen:
                inp.value = chosen + " "
                palette.hide()
            return
        if mentions.has_class("visible"):
            chosen = mentions.chosen()
            if chosen:
                # Replace the last @token with @<chosen>
                parts = inp.value.rsplit(" ", 1)
                if parts and parts[-1].startswith("@"):
                    parts[-1] = "@" + chosen + " "
                    inp.value = " ".join(parts)
                else:
                    inp.value = inp.value + chosen + " "
                mentions.hide()

    # ---- internals --------------------------------------------------------

    def _handle_slash(self, text: str) -> None:
        cmd = text.split()[0].lower()
        conv = self.query_one("#conversation", VerticalScroll)

        if cmd == "/exit":
            self.exit(0)
            return
        if cmd == "/clear":
            self.action_clear_conv()
            return
        if cmd == "/help":
            help_body = (
                "Available commands:\n"
                "  [#d97757]/help[/#d97757]     show this help\n"
                "  [#d97757]/clear[/#d97757]    clear the conversation (keeps system context)\n"
                "  [#d97757]/context[/#d97757]  show the loaded tooling context\n"
                "  [#d97757]/exit[/#d97757]     exit mlx hans\n"
                "  [#d97757]/model[/#d97757]    switch model (placeholder)\n"
                "  [#d97757]/cost[/#d97757]     token / cost summary (placeholder)\n"
                "\n"
                "Keys: [#a0a0a0]Ctrl+C[/#a0a0a0] exit  ·  "
                "[#a0a0a0]Ctrl+L[/#a0a0a0] clear  ·  "
                "[#a0a0a0]Esc[/#a0a0a0] dismiss  ·  "
                "[#a0a0a0]↑/↓[/#a0a0a0] history"
            )
            conv.mount(AssistantTurn(help_body))
            conv.scroll_end(animate=False)
            return
        if cmd == "/restart":
            self.run_worker(self._cmd_restart(), exclusive=False)
            return
        if cmd in ("/cache-save", "/cache-load", "/cache-clear", "/cache-status"):
            arg_path = text.split(maxsplit=1)[1].strip() if " " in text else ""
            self.run_worker(self._cmd_cache(cmd, arg_path), exclusive=False)
            return
        if cmd == "/context":
            if not self.context_name:
                body = (
                    "[#d8a657]No tooling context is loaded.[/#d8a657]\n"
                    "  Backend label: "
                    f"[#a0a0a0]{self.backend_label or 'unknown'}[/#a0a0a0]\n"
                    "  Expected file: "
                    f"[#a0a0a0]mlxs/contexts/tooling-{self.backend_label or '<label>'}.md[/#a0a0a0]"
                )
            else:
                preview = "\n".join(self.context_text.splitlines()[:14])
                body = (
                    f"[#87b87f]Loaded:[/#87b87f] [b]{self.context_name}.md[/b] "
                    f"[#7a7a7d]({len(self.context_text)} chars · sent as system "
                    f"message at index 0)[/#7a7a7d]\n\n"
                    f"[#7a7a7d]── first 14 lines ──[/#7a7a7d]\n"
                    f"[#b8b8b8]{preview}[/#b8b8b8]"
                )
            conv.mount(AssistantTurn(body))
            conv.scroll_end(animate=False)
            return

        # Unknown / placeholder slash command
        conv.mount(
            Static(
                f"[#d8a657]⚠ {cmd} is a placeholder in mlx hans.[/#d8a657]",
                classes="warn",
            )
        )
        conv.scroll_end(animate=False)

    def _show_thinking(self) -> None:
        ind = self.query_one("#thinking", ThinkingIndicator)
        ind.start()

    def _hide_thinking(self) -> None:
        ind = self.query_one("#thinking", ThinkingIndicator)
        ind.stop()

    def _emit_canned_reply(self) -> None:
        # Retained for backward-compat / testing; live path is _send_chat().
        self._hide_thinking()
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(AssistantTurn(CANNED_REPLY))
        status = self.query_one("#status", StatusBar)
        status.tokens = status.tokens + random.randint(80, 240)
        conv.scroll_end(animate=False)

    async def _poll_health(self) -> None:
        """Liveness check fired by `set_interval`. If the backend port stops
        responding for 2 consecutive polls, flip state to "lost" and refresh
        the status bar so the user sees red. On recovery, flip back to "ready".
        """
        if self.backend_port is None:
            return
        alive = await asyncio.to_thread(_port_alive, self.backend_port, 0.6)
        if alive:
            if self.backend_state == "lost":
                # Recovered — re-probe MTP support in case the new server
                # differs (e.g. user restarted with a different binary).
                self.backend_supports_mtp = await asyncio.to_thread(
                    probe_mtp_endpoint, self.backend_port
                )
                self.backend_state = "ready"
                self._post_status(
                    f"backend recovered on port {self.backend_port}",
                    tone="ok",
                )
                self._refresh_status_bar()
            self._missed_health_polls = 0
            return
        self._missed_health_polls += 1
        if self._missed_health_polls >= 2 and self.backend_state != "lost":
            self.backend_state = "lost"
            self._post_status(
                f"backend on port {self.backend_port} stopped responding "
                f"— type /restart to relaunch.",
                tone="err",
            )
            self._refresh_status_bar()

    async def _cmd_restart(self) -> None:
        """Stop the current backend (if we know its PID) and re-run init."""
        old_pid = self.backend_pid
        old_port = self.backend_port
        self._post_status("restarting backend…", tone="info")
        # Try graceful shutdown first; SIGTERM is enough for both mlxs
        # (which has shutdown hooks) and llama.cpp.
        if old_pid:
            try:
                os.kill(old_pid, 15)  # SIGTERM
                self._post_status(f"sent SIGTERM to pid {old_pid}", tone="info")
            except (ProcessLookupError, PermissionError) as e:
                self._post_status(f"could not signal pid {old_pid}: {e}", tone="warn")
        # Reset state so _init_backend's relaunch path triggers
        self.backend_port = None
        self.backend_label = None
        self.backend_model_id = ""
        self.backend_pid = None
        self.backend_state = "detecting"
        self._missed_health_polls = 0
        self._refresh_status_bar()
        # Give the OS ~2 s to release the port, then re-detect/relaunch.
        await asyncio.sleep(2.0)
        await self._init_backend()

    async def _cmd_cache(self, cmd: str, arg: str) -> None:
        """Implement /cache-save, /cache-load, /cache-clear, /cache-status."""
        if self.backend_port is None or self.backend_state != "ready":
            self._post_status(
                f"{cmd} unavailable — backend not ready",
                tone="warn",
            )
            return
        host = "127.0.0.1"
        port = self.backend_port

        # Default path: ~/.mlx/cells/hans-<utc-iso>.safetensors
        def _default_path() -> str:
            from datetime import datetime, timezone
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            d = Path.home() / ".mlx" / "cells"
            d.mkdir(parents=True, exist_ok=True)
            return str(d / f"hans-{ts}.safetensors")

        async def _post(path: str, body: dict, timeout: int = 120) -> dict:
            data = json.dumps(body).encode()
            req = urllib.request.Request(
                f"http://{host}:{port}{path}",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            def _do() -> dict:
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        return json.loads(r.read().decode("utf-8", errors="replace"))
                except urllib.error.HTTPError as e:
                    return {"error": f"HTTP {e.code}", "detail": e.reason}
                except (urllib.error.URLError, OSError, ValueError) as e:
                    return {"error": f"{type(e).__name__}: {e}"}
            return await asyncio.to_thread(_do)

        if cmd == "/cache-save":
            path = os.path.expanduser(arg) if arg else _default_path()
            self._post_status(f"saving KV cache → {path}", tone="info")
            res = await _post("/v1/cache/save", {"path": path})
            if res.get("saved"):
                tok = res.get("tokens", "?")
                self._post_status(f"saved {tok} tokens to {path}", tone="ok")
            else:
                self._post_status(f"save failed: {res.get('error', res)}", tone="err")
            return

        if cmd == "/cache-load":
            if not arg:
                self._post_status("/cache-load needs a path argument", tone="warn")
                return
            path = os.path.expanduser(arg)
            self._post_status(f"loading KV cache ← {path}", tone="info")
            res = await _post("/v1/cache/load", {"path": path})
            if res.get("loaded") or res.get("ok"):
                tok = res.get("tokens", "?")
                self._post_status(f"loaded {tok} tokens from {path}", tone="ok")
            else:
                self._post_status(f"load failed: {res.get('error', res)}", tone="err")
            return

        if cmd == "/cache-clear":
            res = await _post("/v1/cache/evict", {})
            if "error" in res:
                self._post_status(f"clear failed: {res['error']}", tone="err")
            else:
                self._post_status(f"KV cache evicted: {res}", tone="ok")
            return

        if cmd == "/cache-status":
            req = urllib.request.Request(
                f"http://{host}:{port}/v1/cache/status", method="GET",
            )
            def _do() -> dict:
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return json.loads(r.read().decode("utf-8", errors="replace"))
                except urllib.error.HTTPError as e:
                    return {"error": f"HTTP {e.code}"}
                except (urllib.error.URLError, OSError, ValueError) as e:
                    return {"error": f"{type(e).__name__}: {e}"}
            res = await asyncio.to_thread(_do)
            if "error" in res:
                self._post_status(f"status failed: {res['error']}", tone="warn")
            else:
                conv = self.query_one("#conversation", VerticalScroll)
                conv.mount(AssistantTurn(json.dumps(res, indent=2)[:1200]))
                conv.scroll_end(animate=False)
            return

    async def _run_tool_loop(self, last_assistant_text: str, depth: int = 0) -> None:
        """Execute backticked tool calls in `last_assistant_text` and continue
        the conversation with the results until the assistant stops emitting
        commands or we hit `_MAX_TOOL_ROUNDS`.

        Read-only primitives auto-execute. `write` is gated — for now we
        surface an approval-pending status line and skip it.
        """
        if depth >= _MAX_TOOL_ROUNDS:
            self._post_status(
                f"tool-loop cap ({_MAX_TOOL_ROUNDS}) reached — pausing here.",
                tone="warn",
            )
            return
        calls = _extract_tool_calls(last_assistant_text)
        if not calls:
            return

        conv = self.query_one("#conversation", VerticalScroll)
        result_blocks: list[str] = []
        for name, kwargs, raw in calls:
            if name == "write":
                # Gate writes — model still sees a result block but we don't
                # execute. Surface a clear "needs approval" line.
                self._post_status(
                    f"write skipped (needs approval): {raw}",
                    tone="warn",
                )
                result_blocks.append(f"$ {raw}\n[write paused — needs your approval. Resend with /approve to allow.]")
                continue
            result = await asyncio.to_thread(_execute_tool, name, kwargs)
            body = _format_tool_result(name, result)
            conv.mount(ToolCard(label=f"$ {raw}", body=body))
            conv.scroll_end(animate=False)
            result_blocks.append(f"$ {raw}\n{body}")

        # Feed results back as a synthetic user turn. Standard OpenAI chat
        # doesn't have a `tool` role without function-calling spec; using
        # `user` keeps llama.cpp + mlxs both happy.
        feedback = "\n\n".join(result_blocks)
        self.messages.append({"role": "user", "content": feedback})
        self._refresh_status_bar()

        # Continue: ask the assistant to react to the tool output.
        self._show_thinking()
        next_text = await self._fetch_assistant_turn()
        self._hide_thinking()
        if next_text and not next_text.startswith("[err"):
            conv.mount(AssistantTurn(next_text))
            conv.scroll_end(animate=False)
            self.messages.append({"role": "assistant", "content": next_text})
            self._refresh_status_bar()
            await self._run_tool_loop(next_text, depth=depth + 1)

    async def _fetch_assistant_turn(self) -> Optional[str]:
        """Single round-trip: post current self.messages, return text. Used by
        the tool-loop continuation path so we don't recurse through the full
        _send_chat workflow.
        """
        if self.backend_port is None or self.backend_label is None:
            return None
        path = (
            "/v1/mtp/chat/completions"
            if (self.backend_label == "qwen" and self.backend_supports_mtp)
            else "/v1/chat/completions"
        )
        url = f"http://127.0.0.1:{self.backend_port}{path}"
        body = json.dumps({
            "model": self.backend_label,
            "messages": list(self.messages),
            "max_tokens": 1024,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")

        def _req() -> Optional[str]:
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    payload = json.loads(r.read().decode("utf-8", errors="replace"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                return f"[err: {type(exc).__name__}: {exc}]"
            try:
                msg = payload["choices"][0].get("message", {})
                return (msg.get("content") or msg.get("reasoning") or "").strip() or "[empty response]"
            except (KeyError, IndexError, TypeError):
                return f"[malformed response: {str(payload)[:200]}]"

        return await asyncio.to_thread(_req)

    async def _send_chat(self) -> None:
        """POST current message history to the running mlx server and render
        the response into a new AssistantTurn. Mirrors `mlx chat <alias>`.

        If the backend isn't ready yet (cold-start in progress), wait — the
        thinking indicator stays on so the user knows the message was queued.
        """
        # Wait up to 90s for the backend to come up. Poll every 250 ms so the
        # transition from "starting" → "ready" feels snappy.
        waited = 0.0
        while self.backend_port is None and self.backend_state != "failed" and waited < 90.0:
            await asyncio.sleep(0.25)
            waited += 0.25
        if self.backend_port is None:
            self._hide_thinking()
            self._post_status(
                "Backend never came up — try /clear and resend after `mlx status` looks healthy.",
                tone="err",
            )
            return

        # Prefer the MTP path only if the server actually exposes it. This
        # makes Hans portable to llama.cpp (which doesn't have /v1/mtp/...).
        path = (
            "/v1/mtp/chat/completions"
            if (self.backend_label == "qwen" and self.backend_supports_mtp)
            else "/v1/chat/completions"
        )
        url = f"http://127.0.0.1:{self.backend_port}{path}"
        body = json.dumps({
            "model": self.backend_label or "default",
            "messages": list(self.messages),
            "max_tokens": 1024,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")

        def _do_request() -> tuple[Optional[str], Optional[int]]:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    payload = json.loads(r.read().decode("utf-8", errors="replace"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                return (f"[err: {type(exc).__name__}: {exc}]", None)
            try:
                ch = payload["choices"][0]
                msg = ch.get("message", {})
                content = msg.get("content") or msg.get("reasoning") or ""
                tokens = (payload.get("usage") or {}).get("completion_tokens")
                return (content.strip() or "[empty response]", tokens)
            except (KeyError, IndexError, TypeError):
                return (f"[malformed response: {str(payload)[:200]}]", None)

        text, tokens = await asyncio.to_thread(_do_request)
        self._hide_thinking()
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(AssistantTurn(text or "[empty]"))
        conv.scroll_end(animate=False)
        # Track the assistant turn in history so the next user message has
        # context.
        if text and not text.startswith("[err"):
            self.messages.append({"role": "assistant", "content": text})
        if tokens is not None:
            try:
                status = self.query_one("#status", StatusBar)
                status.tokens = status.tokens + int(tokens)
            except Exception:
                pass
        self._refresh_status_bar()

        # Cooperative-grammar loop: if the assistant emitted backticked tool
        # calls, execute the read-only ones and feed results back as a
        # synthetic user turn so the model can continue reasoning. Cap depth
        # to avoid runaway loops on a stuck model.
        if text and not text.startswith("[err"):
            await self._run_tool_loop(text)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def run(argv: Optional[list[str]] = None) -> int:
    """Launch the Hans TUI. Returns process exit code."""
    app = HansApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
