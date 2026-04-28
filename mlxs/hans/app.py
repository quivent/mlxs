"""mlx hans — Claude Code-styled placeholder TUI built on textual.

This is a *visual design match*: the focus is on layout, palette, dividers,
role indicators, the slash-command palette, and the thinking spinner.
The functionality is intentionally a placeholder — submitting a message
triggers a fake "thinking" delay then echoes a hardcoded canned reply.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Optional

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
# Constants
# --------------------------------------------------------------------------

STYLES_PATH = str(Path(__file__).with_name("styles.tcss"))

MODEL_NAME = "claude-opus-4-7"
MODE_NAME = "Sonnet via mlxs"

# Canned response for placeholder mode
CANNED_REPLY = (
    "Hans, this is the design match — palette, dividers, prompt glyph, "
    "and the slash-command palette are all wired into [b]textual[/b]. "
    "Functionality wiring to follow.\n\n"
    "When [accent]mlxs[/accent] is hooked in for real, this is where the "
    "streamed response goes. For now, every reply is the same."
)

SLASH_COMMANDS = [
    ("/help",   "Show available commands"),
    ("/clear",  "Clear the conversation"),
    ("/exit",   "Exit mlx hans"),
    ("/model",  "Switch model"),
    ("/cost",   "Show token / cost summary"),
    ("/compact", "Compact prior turns"),
    ("/init",   "Initialize project context"),
    ("/login",  "Sign in to Anthropic"),
]

THINKING_FRAMES = [
    "✶  Thinking",
    "✷  Thinking.",
    "✸  Thinking..",
    "✹  Thinking...",
    "✺  Thinking..",
    "✹  Thinking.",
]


# --------------------------------------------------------------------------
# Sub-widgets
# --------------------------------------------------------------------------


class HeaderBar(Static):
    """Top header line: title left, mode middle, context right."""

    def render(self):
        from rich.table import Table
        title = "[b #c0c0c0]mlx hans[/b #c0c0c0]"
        mode = f"[#d97757]✻ {MODE_NAME}[/#d97757]"
        cwd = os.path.basename(os.getcwd()) or "/"
        right = f"[#7a7a7d]{cwd}  ·  ⏵ ready[/#7a7a7d]"
        tbl = Table.grid(expand=True)
        tbl.add_column(justify="left", no_wrap=True)
        tbl.add_column(justify="center", ratio=1, no_wrap=True)
        tbl.add_column(justify="right", no_wrap=True)
        tbl.add_row(title, mode, right)
        return tbl


class StatusBar(Static):
    """Bottom status row: model, tokens, hints."""

    tokens: reactive[int] = reactive(0)

    def __init__(self, **kw):
        super().__init__(**kw)
        # Random reasonable token count so it looks alive
        self.tokens = random.randint(1100, 4800)

    def render(self):
        from rich.table import Table
        tbl = Table.grid(expand=True)
        tbl.add_column(justify="left", no_wrap=True)
        tbl.add_column(justify="right", ratio=1, no_wrap=True)
        left = (
            f"[#d97757]{MODEL_NAME}[/#d97757]  "
            f"[#7a7a7d]·[/#7a7a7d]  "
            f"[#a0a0a0]{self.tokens:,} tokens[/#a0a0a0]  "
            f"[#7a7a7d]·[/#7a7a7d]  "
            f"[#87b87f]● connected[/#87b87f]"
        )
        right = (
            "[#7a7a7d]"
            "Ctrl+C exit  ·  / cmd  ·  @ files  ·  ↑ history"
            "[/#7a7a7d]"
        )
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

    # ---- compose ----------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield HeaderBar(id="header")

        yield VerticalScroll(id="conversation")
        yield ThinkingIndicator(id="thinking")

        # palette + mentions sit just above input
        yield SlashPalette(id="palette")
        yield MentionsPopover(id="mentions")

        with Vertical(id="bottom-bar"):
            with Vertical(id="input-wrap"):
                with Horizontal(id="input-frame"):
                    yield Label("›", id="prompt-glyph")
                    yield Input(
                        placeholder="Try \"how does this codebase work?\"",
                        id="prompt-input",
                    )
            yield StatusBar(id="status")

    # ---- lifecycle --------------------------------------------------------

    def on_mount(self) -> None:
        # Seed conversation with a soft welcome — mirrors Claude Code's
        # empty-state hint without being noisy.
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(
            Static(
                "[#7a7a7d]Welcome to [b]mlx hans[/b]. "
                "Type a message to begin, [#d97757]/[/#d97757] for commands, "
                "[#d97757]@[/#d97757] for files.[/#7a7a7d]",
                classes="dim",
            )
        )
        self.query_one("#prompt-input", Input).focus()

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

        # Clear input, kick off thinking → canned reply
        self.query_one("#prompt-input", Input).value = ""
        self._show_thinking()
        self.set_timer(1.0, self._emit_canned_reply)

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
        conv.mount(
            Static(
                "[#7a7a7d]Conversation cleared.[/#7a7a7d]",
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
                "Available commands (placeholder):\n"
                "  [#d97757]/help[/#d97757]    show this help\n"
                "  [#d97757]/clear[/#d97757]   clear the conversation\n"
                "  [#d97757]/exit[/#d97757]    exit mlx hans\n"
                "  [#d97757]/model[/#d97757]   switch model (placeholder)\n"
                "  [#d97757]/cost[/#d97757]    token / cost summary (placeholder)\n"
                "\n"
                "Keys: [#a0a0a0]Ctrl+C[/#a0a0a0] exit  ·  "
                "[#a0a0a0]Ctrl+L[/#a0a0a0] clear  ·  "
                "[#a0a0a0]Esc[/#a0a0a0] dismiss  ·  "
                "[#a0a0a0]↑/↓[/#a0a0a0] history"
            )
            conv.mount(AssistantTurn(help_body))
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
        self._hide_thinking()
        conv = self.query_one("#conversation", VerticalScroll)
        conv.mount(AssistantTurn(CANNED_REPLY))
        # Bump the token counter a touch
        status = self.query_one("#status", StatusBar)
        status.tokens = status.tokens + random.randint(80, 240)
        conv.scroll_end(animate=False)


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
