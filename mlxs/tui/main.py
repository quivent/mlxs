"""Live status dashboard for mlxs — everything stays inside the TUI.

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
# SIDEBAR_W now lives in mlxs.tui.sidebar and is re-imported below.
# Focus constants live in mlxs.tui.core now. Re-imported here so existing
# call-sites inside this module resolve unchanged.
from mlxs.tui.core import (  # noqa: E402
    FOCUS_SIDEBAR, FOCUS_CONTEXTS, FOCUS_DOCS,
)

# Sidebar lives in mlxs.tui.sidebar now.
from mlxs.tui.sidebar import (  # noqa: E402, F401
    _SIDEBAR, _SELECTABLES, SIDEBAR_W,
    _sidebar_move, _sidebar_scroll_for,
)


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
        # Inline capture buffer for sidebar-run commands (Enter on a
        # "capture" item). Session-only, not persisted. When set, the
        # right pane of the contexts panel shows this instead of the
        # composed-stack / cross-check view.
        #   {"title": str, "text": str, "scroll": int}
        self.capture_buffer: dict | None = None
        self._load()

    @property
    def selected_contexts(self) -> set[str]:
        """Backwards-compat: set of names currently in the stack."""
        return set(self.stack)

    @property
    def stack(self) -> list[str]:
        """Return the stack in the current scope (project or global)."""
        if self.project:
            from mlxs import projects as _prj
            cfg = _prj.read_config(self.project) or {}
            return list(cfg.get("stack", []) or [])
        from mlxs.context import get_stack
        return get_stack()

    def _save_stack(self, new_stack: list[str]) -> None:
        """Persist the stack to the current scope's backing store."""
        if self.project:
            from mlxs import projects as _prj
            cfg = _prj.read_config(self.project) or {}
            cfg["stack"] = list(new_stack)
            _prj.write_config(self.project, cfg)
            return
        from mlxs.context import set_stack
        set_stack(list(new_stack))

    def cycle_project(self, direction: int = 1) -> None:
        """Cycle scope: None (global) → each project alphabetically → None."""
        from mlxs import projects as _prj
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
    from mlxs.context import list_contexts
    return [p.stem for p in list_contexts()]


def _read_context_content(name: str) -> list[str]:
    from mlxs.context import read_context
    body = read_context(name)
    if body is not None:
        return body.splitlines()
    return [f"(context '{name}' not found)"]


from mlxs.tui.core import _wrap_lines  # noqa: E402, F401


def _build_system_prompt(names: list[str]) -> str:
    """Composed stack body, frontmatter stripped, in order."""
    from mlxs.context import read_body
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


def _parse_token_count(v) -> int:
    """Tolerant parse of context-meta `tokens` — strings may carry "~2130",
    "≈4k", "5,200", or arbitrary garbage; we want a clean int or 0.
    """
    if v is None:
        return 0
    if isinstance(v, int):
        return v
    s = str(v).strip().lstrip("~≈≃≅≂≄≜→⩰<>").strip().replace(",", "")
    # Trailing 'k' / 'K' multipliers (e.g. "4k")
    mult = 1
    if s and s[-1] in ("k", "K"):
        mult = 1000
        s = s[:-1]
    elif s and s[-1] in ("m", "M"):
        mult = 1_000_000
        s = s[:-1]
    try:
        return int(float(s) * mult)
    except (ValueError, TypeError):
        return 0


def _cc_budget(stack: list[str]) -> dict:
    from mlxs.context import read_meta
    total = 0
    rows: list[str] = []
    for n in stack:
        m = read_meta(n)
        t = _parse_token_count(m.get("tokens", 0))
        total += t
        rows.append(f"{n:36s}  {t:>7,} tok")
    pct = total / _BUDGET_WINDOW
    color = "green" if pct < 0.10 else ("green" if pct < 0.25 else ("yellow" if pct < 0.50 else "red"))
    summary = f"{total:,} tok  /  {_BUDGET_WINDOW:,}  ({pct * 100:.1f}% of window)"
    rows.append(f"{'TOTAL':36s}  {total:>7,} tok   [{summary}]")
    return {"ok": pct < 0.50, "summary": summary, "color": color, "details": rows}


def _cc_frontmatter(stack: list[str]) -> dict:
    from mlxs.context import read_meta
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
    from mlxs.context import read_meta, resolve_context_source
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
    from mlxs.context import read_meta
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
    from mlxs.context import read_meta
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
    from mlxs.context import read_body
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
    from mlxs.context import read_meta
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
        "mlxs": 4,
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
        "  [↑↓/jk] list  [PgUp/Dn] scroll  [Enter] jump-to-top  [Tab] back")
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
        body_text = sel_path.read_text()
    except OSError as e:
        body_text = f"(could not read: {e})"

    title = f" {sel_name}.md "
    _safe_addstr(win, body_start, prev_x, title[:prev_w], _cp(_C_CYAN) | curses.A_BOLD)

    # Glow-rendered segments (with fallback to the old line-prefix heuristic
    # when glow is missing). Caching inside _render_markdown avoids re-shelling
    # on every redraw.
    wrapped = _render_markdown(body_text, prev_w)
    r = body_start + 1
    for segments in wrapped[prev_scroll:]:
        if r >= max_y - 1:
            break
        _draw_md_segments(win, r, prev_x, prev_w, segments)
        r += 1

    total = len(wrapped)
    vis_h = max_y - 1 - body_start - 1
    if total > vis_h:
        pct = f" {prev_scroll + 1}/{total} ↕ "
        _safe_addstr(win, max_y - 2, prev_x + prev_w - len(pct), pct, _cp(_C_DIM))

    return max_y - 1


# ── server data ────────────────────────────────────────────────────────────────

_SERVER_RE = re.compile(
    r"mlx_lm\.server|mlxs.*serve|mlxs.*server|llama-server"
)


def _gather_servers() -> list[dict]:
    """Live serves for the TUI. Delegates to cli._find_servers with
    listener verification so mid-startup / mid-stop / no-port transients
    are dropped — this is the reason the SERVERS panel used to flash a
    red "?" row with 0 GB on every refresh tick."""
    try:
        from mlxs.cli import _find_servers
        rows = _find_servers(verify_listening=True)
    except Exception:
        return []
    out: list[dict] = []
    for s in rows:
        if s.get("kind") == "proxy":
            continue
        out.append({
            "pid": int(s.get("pid") or 0),
            "port": str(s.get("port", "?")),
            "model": s.get("model", "?"),
        })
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
        page_size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
    except Exception:
        # 16 KB on Apple Silicon (4 KB on x86). The old code hard-coded 4096
        # which made the free number report 1/4 of reality on M-series —
        # that's why the SYSTEM bar sat at ~96%.
        page_size = 16384
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        pages: dict[str, int] = {}
        for line in out.splitlines():
            m = re.match(r"([^:]+):\s+(\d+)", line.strip())
            if m:
                pages[m.group(1).strip()] = int(m.group(2))
        # Match Activity Monitor's "available" definition: free pages plus
        # everything macOS can reclaim on demand (inactive = file cache,
        # speculative = read-ahead, purgeable = app-declared droppable).
        available_pages = (
            pages.get("Pages free", 0)
            + pages.get("Pages speculative", 0)
            + pages.get("Pages inactive", 0)
            + pages.get("Pages purgeable", 0)
        )
        free = available_pages * page_size / 1024**3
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

# Primitives (colors, _cp, _safe_addstr, _hline, _bar, _init_colors) live in
# mlxs.tui.core. Markdown rendering lives in mlxs.tui.markdown. Re-import so
# call-sites inside this module resolve unchanged during the split.
from mlxs.tui.core import (  # noqa: E402, F401
    _C_HEADER, _C_FOOTER, _C_GREEN, _C_RED, _C_YELLOW, _C_DIM, _C_CYAN,
    _C_BAR_ON, _C_BAR_OFF, _C_SIDEBAR, _C_SEL, _C_UNFOCUS, _C_HDR_SEC, _C_CHECK,
    _init_colors, _cp, _bar, _safe_addstr, _hline,
)
from mlxs.tui.markdown import (  # noqa: E402, F401
    _render_markdown, _draw_md_segments, _reset_dynamic_pairs,
)


# Capture + overlay live in mlxs.tui.capture now.
from mlxs.tui.capture import (  # noqa: E402, F401
    _output_overlay, _run_capture, _run_capture_inline, _draw_capture_output,
)


# Chat + serve live in mlxs.tui.chat / mlxs.tui.serve now.
from mlxs.tui.chat import (  # noqa: E402, F401
    _get_line_input, _chat_api, _tui_chat, _draw_ctx_bar,
)
from mlxs.tui.serve import _serve_bg  # noqa: E402, F401




# _draw_sidebar lives in mlxs.tui.sidebar now.
from mlxs.tui.sidebar import _draw_sidebar  # noqa: E402, F401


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
        # Color the filled portion by how much is USED. Bars stay green
        # while there's healthy headroom, shift yellow once the machine
        # crosses 70% utilization, and go red past 85% — matches the
        # severity thresholds used by `mlx health`.
        if frac < 0.70:
            fill_attr = _cp(_C_GREEN) | curses.A_BOLD
        elif frac < 0.85:
            fill_attr = _cp(_C_YELLOW) | curses.A_BOLD
        else:
            fill_attr = _cp(_C_RED) | curses.A_BOLD
        _safe_addstr(win, row, cx + 2, label.ljust(8), _cp(_C_DIM))
        x = cx + 12
        _safe_addstr(win, row, x, filled, fill_attr); x += len(filled)
        _safe_addstr(win, row, x, empty,  _cp(_C_DIM)); x += len(empty) + 1
        _safe_addstr(win, row, x, pct,    _cp(_C_DIM)); x += len(pct) + 2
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
    from mlxs.context import get_stack, read_meta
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

    # ── right column: capture output > preview > cross-checks ───────────────
    # When the user hit Enter on a sidebar "capture" item, that command's
    # output lives in cfg.capture_buffer and takes precedence over the
    # context views until cleared (ESC / q).
    if cfg.capture_buffer is not None:
        _draw_capture_output(win, cfg.capture_buffer, body_start, right_x,
                              right_w, max_y)
    elif cfg.preview_mode == "composed":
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
    from mlxs.context import read_meta
    cur_kind, cur_payload = items[ctx_idx] if 0 <= ctx_idx < len(items) else ("", None)

    if cur_kind == "avail":
        title = f" preview: {cur_payload} "
        body_text = "\n".join(_read_context_content(str(cur_payload)))
    else:
        if not stack:
            _safe_addstr(win, body_start, prev_x, " (stack empty — add entries to compose) ",
                         _cp(_C_DIM))
            return
        body_text = _build_system_prompt(stack)
        total_tok = sum(_parse_token_count(read_meta(n).get("tokens", 0)) for n in stack)
        title = f" composed stack  {total_tok:,} tok  {total_tok / _BUDGET_WINDOW * 100:.1f}% of 131K "

    wrapped = _render_markdown(body_text, prev_w)
    _safe_addstr(win, body_start, prev_x, title[:prev_w], _cp(_C_CYAN) | curses.A_BOLD)

    r = body_start + 1
    for segments in wrapped[prev_scroll:]:
        if r >= max_y - 1:
            break
        _draw_md_segments(win, r, prev_x, prev_w, segments)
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
    title     = " mlxs "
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
    if cfg.capture_buffer is not None:
        title = cfg.capture_buffer.get("title", "capture")
        keys = f" q quit   PgUp/Dn scroll   ESC dismiss {title}   ⏎ re-run "
    elif focus == FOCUS_SIDEBAR:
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

                if ch == curses.KEY_RESIZE:
                    curses.resizeterm(*win.getmaxyx())
                    break

                # ── inline capture buffer: scroll / dismiss ────────────────
                # Handled here so the capture pane can be driven from the
                # keyboard while the sidebar keeps focus. ESC dismisses it
                # (q quits the TUI outright — consistent with the rest of
                # the UI, caught by the global handler above).
                if cfg.capture_buffer is not None:
                    buf = cfg.capture_buffer
                    if ch == 27:
                        cfg.capture_buffer = None
                        break
                    if ch == curses.KEY_NPAGE:
                        buf["scroll"] = buf.get("scroll", 0) + 10
                        break
                    if ch == curses.KEY_PPAGE:
                        buf["scroll"] = max(0, buf.get("scroll", 0) - 10)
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
                        # Mode that doesn't need argv: docs-mode.
                        if mode == "docs-mode":
                            focus = FOCUS_DOCS
                            break
                        if not argv:
                            break
                        if mode == "chat":
                            _tui_chat(win, snap)
                        elif mode == "serve":
                            _serve_bg(win)
                            snap.refresh()
                        else:
                            # capture mode → inline, not overlay. The output
                            # lands in cfg.capture_buffer and the right pane
                            # of the contexts panel renders it in place of
                            # the composed-stack preview until dismissed.
                            label = _SIDEBAR[sidebar_sel][0]
                            _run_capture_inline(cfg, _mlx(*argv), label)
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
                    from mlxs.context import get_stack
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
