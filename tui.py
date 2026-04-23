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
FOCUS_DOCS     = 2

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
    ("── Browse ──",  None,                    None),
    ("use",           ["use"],                 "capture"),
    ("paths",         ["paths", "--help"],     "capture"),
    ("browse docs",   None,                    "docs-mode"),
    ("? help",        None,                    "help-mode"),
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
    """Shared config. The stack is the source of truth — persisted to
    the same `.stack` file the CLI reads, so edits in either surface propagate."""
    PATH = Path.home() / ".mlx" / "mind" / "tui.json"

    def __init__(self) -> None:
        # View preferences (panel-local)
        self.preview_mode: str = "composed"   # "composed" | "single"
        self.check_view: int = 0              # index into cross-check details
        # Scope for stack edits: None = global .stack file, else a project name.
        self.project: str | None = None
        self._load()

    @property
    def selected_contexts(self) -> set[str]:
        """Backwards-compat: set of names currently in the stack."""
        return set(self.stack)

    @property
    def stack(self) -> list[str]:
        """Return the stack in the current scope (project or global)."""
        if self.project:
            from mlx_mtp import projects as _prj
            cfg = _prj.read_config(self.project) or {}
            return list(cfg.get("stack", []) or [])
        from mlx_mtp.context import get_stack
        return get_stack()

    def _save_stack(self, new_stack: list[str]) -> None:
        """Persist the stack to the current scope's backing store."""
        if self.project:
            from mlx_mtp import projects as _prj
            cfg = _prj.read_config(self.project) or {}
            cfg["stack"] = list(new_stack)
            _prj.write_config(self.project, cfg)
            return
        from mlx_mtp.context import set_stack
        set_stack(list(new_stack))

    def cycle_project(self, direction: int = 1) -> None:
        """Cycle scope: None (global) → each project alphabetically → None."""
        from mlx_mtp import projects as _prj
        names = _prj.list_projects()
        scopes: list[str | None] = [None] + names  # type: ignore[list-item]
        try:
            idx = scopes.index(self.project)
        except ValueError:
            idx = 0
        idx = (idx + direction) % len(scopes)
        self.project = scopes[idx]
        self.save()

    def _load(self) -> None:
        if self.PATH.exists():
            try:
                data = json.loads(self.PATH.read_text())
                self.preview_mode = data.get("preview_mode", "composed")
                self.check_view = int(data.get("check_view", 0))
                proj = data.get("project")
                self.project = proj if (isinstance(proj, str) and proj) else None
            except Exception:
                pass

    def save(self) -> None:
        self.PATH.parent.mkdir(parents=True, exist_ok=True)
        self.PATH.write_text(json.dumps(
            {"preview_mode": self.preview_mode, "check_view": self.check_view,
             "project": self.project},
            indent=2,
        ))

    def toggle(self, name: str) -> None:
        """If in stack → remove; else → append."""
        st = self.stack
        if name in st:
            st = [n for n in st if n != name]
        else:
            st.append(name)
        self._save_stack(st)

    def reorder(self, name: str, delta: int) -> None:
        """Move `name` up (delta<0) or down (delta>0) within the current-scope stack."""
        st = self.stack
        if name not in st:
            return
        i = st.index(name)
        j = max(0, min(len(st) - 1, i + delta))
        if i == j:
            return
        st.pop(i)
        st.insert(j, name)
        self._save_stack(st)

    def clear_stack(self) -> None:
        self._save_stack([])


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
    """Composed stack body, frontmatter stripped, in order."""
    from mlx_mtp.context import read_body
    parts: list[str] = []
    for n in names:
        body = read_body(n)
        if body is not None:
            parts.append(body)
    return "\n\n---\n\n".join(parts)


# ── cross-checks ───────────────────────────────────────────────────────────────
# Each cross-check returns a small dict: {ok, summary, details (list[str])}.
# The TUI renders a one-line status and can expand into `details`.

_BUDGET_THRESHOLDS = [(0.10, "green"), (0.25, "green"),
                      (0.50, "yellow"), (1.00, "red")]
# Max ctx we assume when scoring the budget (Llama 3.3 70B default).
_BUDGET_WINDOW = 131072


def _cc_budget(stack: list[str]) -> dict:
    from mlx_mtp.context import read_meta
    total = 0
    rows: list[str] = []
    for n in stack:
        m = read_meta(n)
        t = int(m.get("tokens", 0) or 0)
        total += t
        rows.append(f"{n:36s}  {t:>7,} tok")
    pct = total / _BUDGET_WINDOW
    color = "green" if pct < 0.10 else ("green" if pct < 0.25 else ("yellow" if pct < 0.50 else "red"))
    summary = f"{total:,} tok  /  {_BUDGET_WINDOW:,}  ({pct * 100:.1f}% of window)"
    rows.append(f"{'TOTAL':36s}  {total:>7,} tok   [{summary}]")
    return {"ok": pct < 0.50, "summary": summary, "color": color, "details": rows}


def _cc_frontmatter(stack: list[str]) -> dict:
    from mlx_mtp.context import read_meta
    required = ("name", "title", "tokens", "description")
    missing: list[str] = []
    for n in stack:
        m = read_meta(n)
        if not m:
            missing.append(f"{n}: (unreadable)")
            continue
        gaps = [k for k in required if not m.get(k) and m.get(k) != 0]
        if gaps:
            missing.append(f"{n}: missing {', '.join(gaps)}")
    return {
        "ok": not missing,
        "summary": "all entries valid" if not missing else f"{len(missing)} entries have gaps",
        "color": "green" if not missing else "yellow",
        "details": missing or ["(all frontmatter fields present)"],
    }


def _cc_stale_sources(stack: list[str]) -> dict:
    from mlx_mtp.context import read_meta, resolve_context_source
    stale: list[str] = []
    for n in stack:
        m = read_meta(n)
        src_rel = m.get("source")
        if not src_rel:
            continue
        local = resolve_context_source(n)
        src_abs = Path.home() / src_rel if not str(src_rel).startswith("/") else Path(str(src_rel))
        if not src_abs.exists() or local is None or not local.exists():
            continue
        try:
            if src_abs.stat().st_mtime > local.stat().st_mtime + 1:
                stale.append(f"{n}: source mtime newer than local copy (source drift)")
        except OSError:
            pass
    return {
        "ok": not stale,
        "summary": "no source drift" if not stale else f"{len(stale)} entries have drifted sources",
        "color": "green" if not stale else "yellow",
        "details": stale or ["(local copies match upstream sources)"],
    }


def _cc_duplicates(stack: list[str]) -> dict:
    """Blocks whose descriptions or titles substring-overlap substantially."""
    from mlx_mtp.context import read_meta
    metas = {n: read_meta(n) for n in stack}
    dups: list[str] = []
    names = list(stack)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            da = str(metas[a].get("description", ""))[:80].lower()
            db = str(metas[b].get("description", ""))[:80].lower()
            if not da or not db:
                continue
            # Naive substring overlap — cheap but catches obvious duplicates.
            short = da if len(da) < len(db) else db
            long = db if short is da else da
            if len(short) >= 25 and short in long:
                dups.append(f"{a} ↔ {b}: description substring match")
    return {
        "ok": not dups,
        "summary": "no duplicates" if not dups else f"{len(dups)} potential duplicate pair(s)",
        "color": "green" if not dups else "yellow",
        "details": dups or ["(descriptions pairwise distinct)"],
    }


def _cc_order(stack: list[str]) -> dict:
    """Heuristic: behavioral/doctrine blocks should come last so they bind most recently."""
    from mlx_mtp.context import read_meta
    metas = {n: read_meta(n) for n in stack}
    issues: list[str] = []
    behavioral_indices: list[tuple[int, str]] = []
    non_behavioral_indices: list[tuple[int, str]] = []
    for i, n in enumerate(stack):
        tags = metas[n].get("tags", []) or []
        if isinstance(tags, str):
            tags = [tags]
        if any(t in ("behavior", "doctrine", "protocol") for t in tags):
            behavioral_indices.append((i, n))
        else:
            non_behavioral_indices.append((i, n))
    # Flag any behavioral entry that sits before a non-behavioral one.
    for bi, bn in behavioral_indices:
        later_non_behavioral = [n for (i, n) in non_behavioral_indices if i > bi]
        if later_non_behavioral:
            issues.append(f"{bn} (behavioral) precedes {later_non_behavioral[0]}")
    return {
        "ok": not issues,
        "summary": "behavioral-last ordering OK" if not issues else f"{len(issues)} behavioral blocks too early",
        "color": "green" if not issues else "yellow",
        "details": issues or ["(behavioral blocks bind last — recommended order)"],
    }


def _cc_redundancy(stack: list[str]) -> dict:
    """Catch identical paragraphs across stacked entries (copy-paste import drift)."""
    from mlx_mtp.context import read_body
    seen: dict[str, str] = {}
    hits: list[str] = []
    for n in stack:
        body = read_body(n) or ""
        for para in (p.strip() for p in body.split("\n\n") if len(p.strip()) >= 80):
            fp = para[:120]
            if fp in seen and seen[fp] != n:
                hits.append(f"{seen[fp]} ↔ {n}: shared paragraph …{para[:50]}…")
            else:
                seen[fp] = n
    # Dedup messages
    hits = sorted(set(hits))[:6]
    return {
        "ok": not hits,
        "summary": "no paragraph-level redundancy" if not hits else f"{len(hits)} shared paragraph(s)",
        "color": "green" if not hits else "yellow",
        "details": hits or ["(no paragraphs repeat across entries)"],
    }


def _cc_tag_conflicts(stack: list[str]) -> dict:
    """Cheap v1: warn on combinations known to produce contradictory steering."""
    from mlx_mtp.context import read_meta
    by_tag: dict[str, list[str]] = {}
    for n in stack:
        tags = read_meta(n).get("tags", []) or []
        if isinstance(tags, str):
            tags = [tags]
        for t in tags:
            by_tag.setdefault(t, []).append(n)
    # Known contradictions (extend as patterns emerge)
    conflicts: list[str] = []
    if "concision" in " ".join(by_tag.keys()) and "verbose" in " ".join(by_tag.keys()):
        conflicts.append(f"concision vs verbose tags present: {by_tag.get('concision', [])} vs {by_tag.get('verbose', [])}")
    # Multiple behavioral rulesets
    behavioral_names = sorted({n for tag in ("behavior", "doctrine", "protocol") for n in by_tag.get(tag, [])})
    if len(behavioral_names) > 2:
        conflicts.append(f"{len(behavioral_names)} behavioral blocks may compete: {', '.join(behavioral_names)}")
    return {
        "ok": not conflicts,
        "summary": "no tag conflicts" if not conflicts else f"{len(conflicts)} tag conflict(s)",
        "color": "green" if not conflicts else "yellow",
        "details": conflicts or ["(tag set internally consistent)"],
    }


_CROSS_CHECKS: list[tuple[str, callable]] = [  # type: ignore[type-arg]
    ("budget",       _cc_budget),
    ("frontmatter",  _cc_frontmatter),
    ("stale-source", _cc_stale_sources),
    ("duplicates",   _cc_duplicates),
    ("ordering",     _cc_order),
    ("redundancy",   _cc_redundancy),
    ("tag-conflict", _cc_tag_conflicts),
]


# ── docs browser ──────────────────────────────────────────────────────────────

_DOCS_DIR = Path(__file__).resolve().parent / "docs"


def _list_docs_files() -> list[tuple[str, Path]]:
    """Return (display_name, path) for each .md in docs/, quickstart first."""
    if not _DOCS_DIR.exists():
        return []
    # Priority order for orientation-friendly sort
    priority = {
        "quickstart": 0,
        "discourse-loop": 1,
        "pools": 2,
        "tui-guide": 3,
        "mlx_mtp": 4,
        "memory_suite": 5,
        "live_kv_cache_extraction": 6,
        "camel_socratic_audit": 9,
    }
    items: list[tuple[str, Path]] = []
    for p in _DOCS_DIR.glob("*.md"):
        items.append((p.stem, p))
    items.sort(key=lambda t: (priority.get(t[0], 7), t[0]))
    return items


def _docs_first_line(p: Path) -> str:
    try:
        for line in p.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                if s.startswith("#"):
                    return s.lstrip("# ").strip()[:80]
                continue
            return s[:80]
    except OSError:
        pass
    return ""


def _draw_docs(win, focused: bool, doc_sel: int, doc_scroll: int,
               prev_scroll: int, row: int, cx: int, cw: int) -> int:
    """Two-pane docs browser: list on left, rendered content on right."""
    max_y, _ = win.getmaxyx()
    docs = _list_docs_files()

    hint = "  [Tab] to focus" if not focused else (
        "  [↑↓/jk] list  [PgUp/Dn] scroll  [Enter] jump-to-top  [?] help  [Tab] back")
    lbl = f"  DOCS  ({len(docs)} files){hint}"
    _safe_addstr(win, row, cx, lbl, _cp(_C_YELLOW) | curses.A_BOLD)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    if not docs:
        _safe_addstr(win, row, cx + 4, "no docs found in package", _cp(_C_DIM))
        return row + 2

    list_w     = min(30, max(18, cw // 3))
    sep_x      = cx + list_w
    prev_x     = sep_x + 1
    prev_w     = max(10, cw - list_w - 2)
    body_start = row

    # Clamp + scroll
    doc_sel = max(0, min(len(docs) - 1, doc_sel))
    vis_rows = max(1, max_y - body_start - 1)
    if doc_sel < doc_scroll:
        doc_scroll = doc_sel
    if doc_sel - doc_scroll >= vis_rows:
        doc_scroll = doc_sel - vis_rows + 1

    # ── left column: doc file list ─────────────────────────────────────────
    for offset in range(vis_rows):
        idx = doc_scroll + offset
        if idx >= len(docs):
            break
        r = body_start + offset
        name, _p = docs[idx]
        is_cur = (idx == doc_sel)
        if is_cur and focused:
            row_attr = _cp(_C_SEL) | curses.A_BOLD
        elif is_cur:
            row_attr = _cp(_C_UNFOCUS) | curses.A_BOLD
        else:
            row_attr = 0
        _safe_addstr(win, r, cx, " " * list_w, row_attr)
        _safe_addstr(win, r, cx + 1, name[:list_w - 2], row_attr)

    # ── vertical separator ──────────────────────────────────────────────────
    for r in range(body_start, max_y - 1):
        try:
            win.addch(r, sep_x, ord("│"), _cp(_C_DIM) | curses.A_DIM)
        except curses.error:
            pass

    # ── right column: rendered content of selected doc ──────────────────────
    sel_name, sel_path = docs[doc_sel]
    try:
        body = sel_path.read_text().splitlines()
    except OSError as e:
        body = [f"(could not read: {e})"]

    title = f" {sel_name}.md "
    _safe_addstr(win, body_start, prev_x, title[:prev_w], _cp(_C_CYAN) | curses.A_BOLD)

    wrapped = _wrap_lines(body, prev_w)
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
        elif stripped.startswith("|"):
            attr = _cp(_C_DIM)
        else:
            attr = 0
        _safe_addstr(win, r, prev_x, line[:prev_w], attr)
        r += 1

    total = len(wrapped)
    vis_h = max_y - 1 - body_start - 1
    if total > vis_h:
        pct = f" {prev_scroll + 1}/{total} ↕ "
        _safe_addstr(win, max_y - 2, prev_x + prev_w - len(pct), pct, _cp(_C_DIM))

    return max_y - 1


# ── help overlay ──────────────────────────────────────────────────────────────

_HELP_BY_FOCUS = {
    FOCUS_SIDEBAR: [
        ("↑/↓ or j/k",  "move in the sidebar"),
        ("Enter",       "run the selected item"),
        ("PgUp/PgDn",   "scroll the servers pane"),
        ("Tab",         "focus the context stack"),
    ],
    FOCUS_CONTEXTS: [
        ("↑/↓",          "navigate stack + available"),
        ("Space",        "stack row → remove  |  available row → append"),
        ("j/k",          "reorder in stack (nav in available)"),
        ("d / Del",      "remove current stack entry"),
        ("p",            "toggle preview: composed ↔ single block"),
        ("c",            "cycle cross-check focus"),
        ("P (shift-p)",  "cycle stack scope: global → project → …"),
        ("x",            "clear the current-scope stack"),
        ("Enter",        "open chat with the current stack"),
        ("PgUp/PgDn",    "scroll the preview pane"),
        ("Tab",          "focus the sidebar"),
    ],
    FOCUS_DOCS: [
        ("↑/↓ or j/k",  "navigate the file list"),
        ("PgUp/PgDn",   "scroll the rendered preview"),
        ("Enter",       "jump preview scroll to top"),
        ("Tab",         "focus the sidebar"),
    ],
}

_HELP_GLOBAL = [
    ("q / Ctrl-C", "quit"),
    ("r",          "refresh"),
    ("?",          "this help (press any key to dismiss)"),
    ("Tab",        "cycle focus"),
]


def _draw_help_overlay(win, focus: int) -> None:
    """Modal help overlay. Draws over whatever panel is active."""
    max_y, max_x = win.getmaxyx()
    rows = [
        ("Global", _HELP_GLOBAL),
        ({FOCUS_SIDEBAR: "Sidebar", FOCUS_CONTEXTS: "Context stack", FOCUS_DOCS: "Docs"}.get(focus, "Panel"),
         _HELP_BY_FOCUS.get(focus, [])),
    ]
    # Compute box size
    key_w = max((len(k) for section, items in rows for k, _ in items), default=10)
    line_w = min(max_x - 6, max(48, key_w + 40))
    box_h = 2 + sum(1 + len(items) + 1 for _sec, items in rows) + 2
    box_w = line_w + 4
    oy = max(1, (max_y - box_h) // 2)
    ox = max(1, (max_x - box_w) // 2)

    # Clear + border
    for r in range(oy, min(max_y - 1, oy + box_h)):
        _safe_addstr(win, r, ox, " " * min(box_w, max_x - ox - 1),
                     _cp(_C_HEADER) | curses.A_BOLD)

    title = " Keyboard — press any key to dismiss "
    _safe_addstr(win, oy, ox + 1, title[:box_w - 2], _cp(_C_HEADER) | curses.A_BOLD)

    r = oy + 2
    for section, items in rows:
        if not items:
            continue
        _safe_addstr(win, r, ox + 2, section, _cp(_C_YELLOW) | curses.A_BOLD)
        r += 1
        for k, desc in items:
            line = f"  {k.ljust(key_w)}   {desc}"
            _safe_addstr(win, r, ox + 2, line[:box_w - 4], _cp(_C_DIM))
            r += 1
        r += 1
    win.refresh()


def _show_help_overlay(win, focus: int) -> None:
    """Draw help, block until a key is pressed, then fall through to redraw."""
    _draw_help_overlay(win, focus)
    # Restore blocking to receive the dismiss key cleanly
    win.nodelay(False)
    try:
        win.getch()
    except curses.error:
        pass
    win.nodelay(True)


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


def _ctx_nav_items(ctx_items: list[str], stack: list[str]) -> list[tuple[str, object]]:
    """Return the flat renderable list navigable by the cursor.

    Each entry is one of:
      ("hdr",   label)                       — non-selectable section header
      ("stack", (name, position_0_based))    — selectable stack row
      ("avail", name)                        — selectable available row
    """
    items: list[tuple[str, object]] = [("hdr", f"STACK  ({len(stack)})")]
    for i, n in enumerate(stack):
        items.append(("stack", (n, i)))
    avail = [n for n in ctx_items if n not in stack]
    items.append(("hdr", f"AVAILABLE  ({len(avail)})"))
    for n in avail:
        items.append(("avail", n))
    return items


def _ctx_selectables(items: list[tuple[str, object]]) -> list[int]:
    """Indices in `items` that the cursor can land on."""
    return [i for i, (k, _) in enumerate(items) if k in ("stack", "avail")]


def _ctx_name_at(items: list[tuple[str, object]], idx: int) -> str | None:
    if not (0 <= idx < len(items)):
        return None
    kind, payload = items[idx]
    if kind == "stack":
        return payload[0]  # type: ignore[index]
    if kind == "avail":
        return payload  # type: ignore[return-value]
    return None


def _draw_contexts(win, ctx_items: list[str], cfg: TuiConfig,
                   focused: bool, ctx_idx: int, ctx_scroll: int,
                   prev_scroll: int, row: int, cx: int, cw: int) -> int:
    """Stack editor with cross-check panel.

    Left column:  STACK (ordered, numbered) + AVAILABLE (alphabetical).
    Right column: composed-stack preview OR cross-check summary (toggled with `p`).
    """
    from mlx_mtp.context import get_stack, read_meta
    max_y, _ = win.getmaxyx()

    stack = get_stack()
    items = _ctx_nav_items(ctx_items, stack)
    selectables = _ctx_selectables(items)

    mode_lbl = "preview" if cfg.preview_mode == "composed" else "block"
    if not focused:
        hint = "  [Tab] to focus"
    else:
        hint = ("  [space] add/remove  [j/k] reorder  [p] " + mode_lbl +
                "  [c] check  [d] del  [P] scope")
    scope = "global" if cfg.project is None else f"project:{cfg.project}"
    lbl = f"  CONTEXT STACK  ({scope})  ({len(stack)} / {len(ctx_items)}){hint}"
    scope_attr = _cp(_C_CYAN) | curses.A_BOLD if cfg.project else _cp(_C_YELLOW) | curses.A_BOLD
    _safe_addstr(win, row, cx, lbl, scope_attr)
    row += 1
    _hline(win, row, cx, cw)
    row += 1

    if not ctx_items:
        _safe_addstr(win, row, cx + 4, "no contexts found", _cp(_C_DIM))
        return row + 2

    list_w     = min(36, max(20, cw // 3))
    sep_x      = cx + list_w
    right_x    = sep_x + 1
    right_w    = max(10, cw - list_w - 2)
    body_start = row

    # Clamp ctx_idx to a valid selectable; normalise scroll.
    if selectables:
        if ctx_idx not in selectables:
            ctx_idx = selectables[0]
        if ctx_idx < ctx_scroll:
            ctx_scroll = ctx_idx
        vis_rows = max(1, max_y - body_start - 1)
        if ctx_idx - ctx_scroll >= vis_rows:
            ctx_scroll = ctx_idx - vis_rows + 1

    # ── left column: stack + available ───────────────────────────────────────
    for offset in range(max_y - body_start - 1):
        idx = ctx_scroll + offset
        r = body_start + offset
        if idx >= len(items):
            break
        kind, payload = items[idx]
        is_cur = (idx == ctx_idx) and kind in ("stack", "avail")

        if is_cur and focused:
            row_attr = _cp(_C_SEL) | curses.A_BOLD
        elif is_cur:
            row_attr = _cp(_C_UNFOCUS) | curses.A_BOLD
        else:
            row_attr = 0

        _safe_addstr(win, r, cx, " " * list_w, row_attr)

        if kind == "hdr":
            _safe_addstr(win, r, cx + 1, str(payload)[:list_w - 2],
                         _cp(_C_HDR_SEC) | curses.A_BOLD)
        elif kind == "stack":
            name, pos = payload  # type: ignore[assignment]
            num = f"{pos + 1:>2}."
            _safe_addstr(win, r, cx + 1, num, _cp(_C_CHECK) | curses.A_BOLD if not is_cur else row_attr)
            _safe_addstr(win, r, cx + 5, name[:list_w - 6], row_attr)
        else:  # avail
            name = payload  # type: ignore[assignment]
            _safe_addstr(win, r, cx + 3, "·", _cp(_C_DIM) if not is_cur else row_attr)
            _safe_addstr(win, r, cx + 5, name[:list_w - 6], row_attr)

    # ── vertical separator ────────────────────────────────────────────────────
    for r in range(body_start, max_y - 1):
        try:
            win.addch(r, sep_x, ord("│"), _cp(_C_DIM) | curses.A_DIM)
        except curses.error:
            pass

    # ── right column: preview OR cross-checks ────────────────────────────────
    if cfg.preview_mode == "composed":
        _draw_ctx_preview(win, stack, prev_scroll, body_start, right_x, right_w, max_y, ctx_items, ctx_idx, items)
    else:
        _draw_ctx_checks(win, stack, cfg, prev_scroll, body_start, right_x, right_w, max_y)

    return max_y - 1


def _draw_ctx_preview(win, stack: list[str], prev_scroll: int,
                       body_start: int, prev_x: int, prev_w: int, max_y: int,
                       ctx_items: list[str], ctx_idx: int,
                       items: list[tuple[str, object]]) -> None:
    """Composed-stack preview (default) — what the model will actually see.

    If the cursor is on an AVAILABLE row, show THAT block's body instead so
    the user can skim before adding. Stack-row cursor shows composed-stack.
    """
    from mlx_mtp.context import read_meta
    cur_kind, cur_payload = items[ctx_idx] if 0 <= ctx_idx < len(items) else ("", None)

    if cur_kind == "avail":
        title = f" preview: {cur_payload} "
        body_lines = _read_context_content(str(cur_payload))
    else:
        if not stack:
            _safe_addstr(win, body_start, prev_x, " (stack empty — add entries to compose) ",
                         _cp(_C_DIM))
            return
        composed = _build_system_prompt(stack)
        body_lines = composed.splitlines()
        total_tok = sum(int(read_meta(n).get("tokens", 0) or 0) for n in stack)
        title = f" composed stack  {total_tok:,} tok  {total_tok / _BUDGET_WINDOW * 100:.1f}% of 131K "

    wrapped = _wrap_lines(body_lines, prev_w)
    _safe_addstr(win, body_start, prev_x, title[:prev_w], _cp(_C_CYAN) | curses.A_BOLD)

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

    total = len(wrapped)
    vis_h = max_y - 1 - body_start - 1
    if total > vis_h:
        pct = f" {prev_scroll + 1}/{total} ↕ "
        _safe_addstr(win, max_y - 2, prev_x + prev_w - len(pct), pct, _cp(_C_DIM))


def _draw_ctx_checks(win, stack: list[str], cfg: TuiConfig,
                      prev_scroll: int, body_start: int, prev_x: int,
                      prev_w: int, max_y: int) -> None:
    """Render the 7 cross-check statuses and the currently-focused detail."""
    _safe_addstr(win, body_start, prev_x, " cross-checks "[:prev_w],
                 _cp(_C_CYAN) | curses.A_BOLD)

    if not stack:
        _safe_addstr(win, body_start + 1, prev_x,
                     " (stack empty — cross-checks need entries) ", _cp(_C_DIM))
        return

    results = []
    for label, fn in _CROSS_CHECKS:
        try:
            r = fn(stack)
        except Exception as e:  # pragma: no cover — never crash the TUI on a check
            r = {"ok": False, "summary": f"ERROR: {e}", "color": "red", "details": [str(e)]}
        results.append((label, r))

    # One status row per check
    r = body_start + 1
    for i, (label, res) in enumerate(results):
        if r >= max_y - 1:
            break
        colour = res.get("color", "green")
        color_pair = {"green": _C_GREEN, "yellow": _C_YELLOW, "red": _C_RED}.get(colour, _C_DIM)
        mark = "✓" if res.get("ok") else "!"
        is_focused = (i == cfg.check_view)
        prefix_attr = (_cp(_C_SEL) | curses.A_BOLD) if is_focused else (_cp(color_pair) | curses.A_BOLD)
        line = f"  {mark} {label:14s}  {res.get('summary','')}"
        _safe_addstr(win, r, prev_x, line[:prev_w], prefix_attr)
        r += 1

    # Detail of focused check
    r += 1
    if r < max_y - 1:
        focus_label, focus_res = results[min(cfg.check_view, len(results) - 1)]
        _safe_addstr(win, r, prev_x, f"  ── {focus_label} ────────"[:prev_w], _cp(_C_DIM) | curses.A_DIM)
        r += 1
        details = focus_res.get("details", []) or []
        for line in details[prev_scroll:]:
            if r >= max_y - 1:
                break
            _safe_addstr(win, r, prev_x, ("   " + str(line))[:prev_w], _cp(_C_DIM))
            r += 1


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
        n = len(cfg.stack)
        info = f" ({n} stacked)" if n else ""
        mode = "block" if cfg.preview_mode == "single" else "composed"
        keys = (f" q quit   ↑↓ nav   space add/rm{info}   j/k reorder   p {mode}   "
                f"c check   d remove   ⏎ chat   Tab→sidebar ")
    try:
        win.addstr(max_y - 1, 0, keys[:max_x - 1], _cp(_C_FOOTER) | curses.A_BOLD)
    except curses.error:
        pass


# ── full render ────────────────────────────────────────────────────────────────

def _render(win, snap: Snapshot, cfg: TuiConfig, ctx_items: list[str],
            focus: int, sidebar_sel: int, sidebar_scroll: int,
            srv_scroll: int, ctx_idx: int, ctx_scroll: int, prev_scroll: int,
            doc_sel: int, doc_scroll: int,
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
        if focus == FOCUS_DOCS:
            _draw_docs(win, True, doc_sel, doc_scroll, prev_scroll, row, cx, cw)
        else:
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
        doc_sel        = 0
        doc_scroll     = 0

        next_refresh = time.time() + interval

        while True:
            max_y, _ = win.getmaxyx()
            vis_sidebar = max_y - 4
            vis_ctx     = max(1, max_y - 14)

            sidebar_scroll = _sidebar_scroll_for(sidebar_sel, sidebar_scroll, vis_sidebar)

            _render(win, snap, cfg, ctx_items,
                    focus, sidebar_sel, sidebar_scroll,
                    srv_scroll, ctx_idx, ctx_scroll, prev_scroll,
                    doc_sel, doc_scroll,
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
                    # Cycle: sidebar → contexts → docs → sidebar
                    focus = {FOCUS_SIDEBAR: FOCUS_CONTEXTS,
                             FOCUS_CONTEXTS: FOCUS_DOCS,
                             FOCUS_DOCS: FOCUS_SIDEBAR}.get(focus, FOCUS_SIDEBAR)
                    break

                if ch == ord("?"):
                    _show_help_overlay(win, focus)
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
                        # Modes that don't need argv: docs-mode / help-mode.
                        if mode == "docs-mode":
                            focus = FOCUS_DOCS
                            break
                        if mode == "help-mode":
                            _show_help_overlay(win, focus)
                            break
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

                # ── docs browser ───────────────────────────────────────────
                elif focus == FOCUS_DOCS:
                    docs_list = _list_docs_files()
                    if docs_list:
                        if ch in (curses.KEY_UP, ord("k")):
                            doc_sel = max(0, doc_sel - 1)
                            prev_scroll = 0
                            break
                        if ch in (curses.KEY_DOWN, ord("j")):
                            doc_sel = min(len(docs_list) - 1, doc_sel + 1)
                            prev_scroll = 0
                            break
                        if ch == curses.KEY_PPAGE:
                            prev_scroll = max(0, prev_scroll - 5)
                            break
                        if ch == curses.KEY_NPAGE:
                            prev_scroll += 5
                            break
                        if ch in (curses.KEY_ENTER, ord("\n"), ord("\r")):
                            prev_scroll = 0
                            break

                # ── contexts (stack editor) ────────────────────────────────
                else:
                    from mlx_mtp.context import get_stack
                    # Re-derive nav list each tick — stack file is authoritative.
                    _stack_now = get_stack()
                    _items_now = _ctx_nav_items(ctx_items, _stack_now)
                    _selectables = _ctx_selectables(_items_now)
                    if not _selectables:
                        continue

                    def _move_sel(direction: int) -> int:
                        try:
                            pos = _selectables.index(ctx_idx)
                        except ValueError:
                            pos = 0
                        new_pos = max(0, min(len(_selectables) - 1, pos + direction))
                        return _selectables[new_pos]

                    cur_kind = _items_now[ctx_idx][0] if 0 <= ctx_idx < len(_items_now) else ""
                    cur_name = _ctx_name_at(_items_now, ctx_idx)

                    # ↑/↓ — pure navigation across both sections
                    if ch == curses.KEY_UP:
                        ctx_idx = _move_sel(-1)
                        prev_scroll = 0
                        break
                    if ch == curses.KEY_DOWN:
                        ctx_idx = _move_sel(+1)
                        prev_scroll = 0
                        break

                    # j/k — reorder WITHIN stack; fall back to nav when on available
                    if ch == ord("k"):
                        if cur_kind == "stack" and cur_name:
                            cfg.reorder(cur_name, -1)
                        else:
                            ctx_idx = _move_sel(-1)
                        break
                    if ch == ord("j"):
                        if cur_kind == "stack" and cur_name:
                            cfg.reorder(cur_name, +1)
                        else:
                            ctx_idx = _move_sel(+1)
                        break

                    # space — toggle in/out of stack
                    if ch == ord(" "):
                        if cur_name:
                            cfg.toggle(cur_name)
                        break

                    # d — remove from stack (only if on stack row)
                    if ch in (ord("d"), ord("D"), curses.KEY_DC):
                        if cur_kind == "stack" and cur_name:
                            cfg.toggle(cur_name)  # same as remove for stack entries
                        break

                    # p — cycle preview mode (lowercase)
                    if ch == ord("p"):
                        cfg.preview_mode = "single" if cfg.preview_mode == "composed" else "composed"
                        cfg.save()
                        prev_scroll = 0
                        break

                    # P — cycle scope: global → each project alphabetically → global
                    if ch == ord("P"):
                        cfg.cycle_project(+1)
                        # Reset cursor since the stack section contents may have shifted
                        prev_scroll = 0
                        break

                    # c — cycle cross-check detail focus
                    if ch in (ord("c"), ord("C")):
                        cfg.check_view = (cfg.check_view + 1) % len(_CROSS_CHECKS)
                        cfg.save()
                        prev_scroll = 0
                        break

                    # R — reset stack (shifted 'r' would refresh globally; use caps R here via x)
                    if ch in (ord("x"), ord("X")):
                        cfg.clear_stack()
                        break

                    if ch in (curses.KEY_ENTER, ord("\n"), ord("\r")):
                        names = _stack_now if _stack_now else ([cur_name] if cur_name else [])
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
