"""Self-development toolkit for `mlx develop`.

A SEPARATE registry from `fn_tools/__init__.py`. Exposes six
self-development tools (explore, explain, suggest, debug, commit, tasks)
that are specific to iterating on the mlx_mtp codebase itself.

Design notes:
- All filesystem operations are restricted to the project root
  (resolved via Path(__file__).resolve().parents[2]).
- Session state (safety branch, tasks) lives in ~/.mlx/develop/.
- Git operations use subprocess; commits are restricted to the project
  root. Never force-push, never --amend, never skip hooks.
- Tools return JSON-serializable dicts for the OpenAI tool-call format.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# ─────────────────────────────── paths ──────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # .../mlx-fork
DEVELOP_STATE_DIR = Path(os.path.expanduser("~/.mlx/develop"))
TASKS_PATH = DEVELOP_STATE_DIR / "tasks.json"
SESSION_PATH = DEVELOP_STATE_DIR / "session.json"


def _ensure_state_dir() -> None:
    DEVELOP_STATE_DIR.mkdir(parents=True, exist_ok=True)


def _inside_project(p: Path) -> bool:
    try:
        p.resolve().relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


def _resolve_in_project(path: str) -> Path | None:
    """Resolve a path against the project root. Returns None if outside."""
    pth = Path(path)
    if not pth.is_absolute():
        pth = PROJECT_ROOT / pth
    pth = pth.resolve()
    return pth if _inside_project(pth) else None


# ─────────────────────────────── git helpers ────────────────────────────────

def _git(*args: str, cwd: Path = PROJECT_ROOT, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=check,
    )


def _git_out(*args: str) -> str:
    r = _git(*args)
    return r.stdout.strip()


# ─────────────────────────────── explore ────────────────────────────────────

def tool_explore() -> dict[str, Any]:
    """Return a concise structured summary of the project."""
    out: dict[str, Any] = {"root": str(PROJECT_ROOT)}

    # Top-level dirs + notable files
    try:
        out["top_level"] = [
            {"name": c.name, "type": "dir" if c.is_dir() else "file"}
            for c in sorted(PROJECT_ROOT.iterdir())
            if not c.name.startswith(".")
        ]
    except OSError as e:
        out["top_level_error"] = str(e)

    # File counts by extension (capped walk to avoid giant trees)
    counts: dict[str, int] = {}
    walked = 0
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__", "target")]
        for f in filenames:
            ext = Path(f).suffix.lower() or "<none>"
            counts[ext] = counts.get(ext, 0) + 1
            walked += 1
            if walked >= 20000:
                break
        if walked >= 20000:
            break
    out["file_counts"] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:20])

    # README head
    readme = PROJECT_ROOT / "README.md"
    if readme.exists():
        try:
            head = "".join(readme.open(encoding="utf-8", errors="replace").readlines()[:40])
            out["readme_head"] = head
        except OSError:
            pass

    # CLAUDE.md if present
    claude = PROJECT_ROOT / "CLAUDE.md"
    if claude.exists():
        try:
            head = "".join(claude.open(encoding="utf-8", errors="replace").readlines()[:40])
            out["claude_md_head"] = head
        except OSError:
            pass

    # Recent git log
    log = _git("log", "--oneline", "-n", "15")
    if log.returncode == 0:
        out["recent_commits"] = [ln for ln in log.stdout.splitlines() if ln]

    # Current branch
    br = _git("rev-parse", "--abbrev-ref", "HEAD")
    if br.returncode == 0:
        out["branch"] = br.stdout.strip()

    return out


# ─────────────────────────────── explain ────────────────────────────────────

_LINES_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


def _parse_lines(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    m = _LINES_RE.match(spec)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if a < 1 or b < a:
        return None
    return a, b


def tool_explain(path: str, lines: str | None = None, context: int = 5) -> dict[str, Any]:
    """Return code from `path` (optionally lines A-B) with surrounding context."""
    p = _resolve_in_project(path)
    if p is None:
        return {"error": f"path outside project root: {path}"}
    if not p.is_file():
        return {"error": f"not a file: {path}"}
    try:
        all_lines = p.open(encoding="utf-8", errors="replace").readlines()
    except OSError as e:
        return {"error": str(e)}

    total = len(all_lines)
    rng = _parse_lines(lines)
    if rng is None:
        start, end = 1, total
        ctx_start, ctx_end = start, end
    else:
        a, b = rng
        start = max(1, a)
        end = min(total, b)
        ctx_start = max(1, start - context)
        ctx_end = min(total, end + context)

    body = "".join(all_lines[start - 1:end])
    ctx = "".join(all_lines[ctx_start - 1:ctx_end])
    return {
        "path": str(p),
        "total_lines": total,
        "range": {"start": start, "end": end},
        "context_range": {"start": ctx_start, "end": ctx_end},
        "body": body,
        "context": ctx,
    }


# ─────────────────────────────── suggest ────────────────────────────────────

def tool_suggest(path: str, focus: str | None = None) -> dict[str, Any]:
    """Return file contents + a recent git blame summary for improvement hints."""
    p = _resolve_in_project(path)
    if p is None:
        return {"error": f"path outside project root: {path}"}
    if not p.is_file():
        return {"error": f"not a file: {path}"}
    try:
        content = p.open(encoding="utf-8", errors="replace").read()
    except OSError as e:
        return {"error": str(e)}

    rel = str(p.relative_to(PROJECT_ROOT))

    # Recent git log for this file
    log = _git("log", "--oneline", "-n", "10", "--", rel)
    recent = [ln for ln in log.stdout.splitlines() if ln] if log.returncode == 0 else []

    # Blame summary: distinct authors + line counts
    blame = _git("blame", "--line-porcelain", rel)
    authors: dict[str, int] = {}
    if blame.returncode == 0:
        for ln in blame.stdout.splitlines():
            if ln.startswith("author "):
                a = ln[len("author "):]
                authors[a] = authors.get(a, 0) + 1

    return {
        "path": str(p),
        "bytes": len(content.encode("utf-8")),
        "focus": focus,
        "content": content,
        "recent_commits_for_file": recent,
        "blame_authors": dict(sorted(authors.items(), key=lambda kv: -kv[1])[:10]),
    }


# ─────────────────────────────── debug ──────────────────────────────────────

def _extract_symbols(text: str) -> list[str]:
    """Pull candidate identifiers out of a symptom string."""
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)
    seen: list[str] = []
    for s in raw:
        if s.lower() in {"the", "and", "for", "not", "with", "from", "into", "error", "when", "then"}:
            continue
        if s not in seen:
            seen.append(s)
    return seen[:10]


def tool_debug(symptom: str, path: str | None = None) -> dict[str, Any]:
    """Collect evidence for a bug symptom: greps + file hits."""
    if not symptom or not symptom.strip():
        return {"error": "symptom required"}

    # Optional scoping
    if path:
        scope = _resolve_in_project(path)
        if scope is None:
            return {"error": f"path outside project root: {path}"}
    else:
        scope = PROJECT_ROOT

    symbols = _extract_symbols(symptom)
    hits: list[dict[str, Any]] = []
    for sym in symbols:
        r = _git("grep", "-nI", "--max-count=5", sym, "--", str(scope))
        if r.returncode != 0 or not r.stdout.strip():
            continue
        found: list[dict[str, str]] = []
        for ln in r.stdout.splitlines()[:10]:
            parts = ln.split(":", 2)
            if len(parts) == 3:
                found.append({"file": parts[0], "line": parts[1], "text": parts[2][:240]})
            else:
                found.append({"raw": ln[:240]})
        hits.append({"symbol": sym, "matches": found})

    # Literal phrase search as well
    literal = _git("grep", "-nI", "--max-count=5", "-F", symptom.strip(), "--", str(scope))
    literal_hits: list[dict[str, str]] = []
    if literal.returncode == 0:
        for ln in literal.stdout.splitlines()[:10]:
            parts = ln.split(":", 2)
            if len(parts) == 3:
                literal_hits.append({"file": parts[0], "line": parts[1], "text": parts[2][:240]})

    return {
        "symptom": symptom,
        "scope": str(scope),
        "extracted_symbols": symbols,
        "symbol_hits": hits,
        "literal_hits": literal_hits,
        "advice": "iterate: narrow symbols, re-call debug with a more specific symptom or path.",
    }


# ─────────────────────────────── session / safety ───────────────────────────

def load_session() -> dict[str, Any]:
    _ensure_state_dir()
    if not SESSION_PATH.exists():
        return {}
    try:
        return json.loads(SESSION_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_session(data: dict[str, Any]) -> None:
    _ensure_state_dir()
    SESSION_PATH.write_text(json.dumps(data, indent=2))


def clear_session() -> None:
    if SESSION_PATH.exists():
        try:
            SESSION_PATH.unlink()
        except OSError:
            pass


def git_is_dirty() -> tuple[bool, str]:
    """Return (dirty, status_text)."""
    r = _git("status", "--porcelain")
    if r.returncode != 0:
        return False, r.stderr.strip()
    return bool(r.stdout.strip()), r.stdout


def git_current_branch() -> str:
    return _git_out("rev-parse", "--abbrev-ref", "HEAD")


def ensure_safety_branch() -> dict[str, Any]:
    """Create/resume a mlx-develop/<ts> branch. Returns session dict."""
    from datetime import datetime, timezone

    sess = load_session()
    branch_name = sess.get("branch")
    current = git_current_branch()

    if branch_name and current == branch_name:
        return sess

    if not branch_name:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        branch_name = f"mlx-develop/{ts}"
        original = current
        r = _git("checkout", "-b", branch_name)
        if r.returncode != 0:
            return {"error": f"could not create safety branch: {r.stderr.strip()}"}
        sess = {"branch": branch_name, "original_branch": original}
        save_session(sess)
        return sess

    # Branch exists; switch to it
    r = _git("checkout", branch_name)
    if r.returncode != 0:
        return {"error": f"could not switch to {branch_name}: {r.stderr.strip()}"}
    return sess


# ─────────────────────────────── commit ─────────────────────────────────────

_FORBIDDEN_COMMIT_FLAGS = {"--amend", "--no-verify", "-n", "--no-gpg-sign"}


def tool_commit(message: str, paths: list[str] | None = None) -> dict[str, Any]:
    """git add + git commit on the safety branch. Never push, never amend, never --no-verify."""
    if not message or not message.strip():
        return {"error": "message required"}

    # Resolve / validate paths — must all be inside project root
    if paths:
        resolved: list[str] = []
        for p in paths:
            r = _resolve_in_project(p)
            if r is None:
                return {"error": f"path outside project root: {p}"}
            resolved.append(str(r.relative_to(PROJECT_ROOT)))
    else:
        resolved = []

    # Must be on a safety branch
    cur = git_current_branch()
    if not cur.startswith("mlx-develop/"):
        return {"error": f"refusing to commit from {cur!r}: not a mlx-develop/* safety branch"}

    if resolved:
        r = _git("add", "--", *resolved)
    else:
        r = _git("add", "-A")
    if r.returncode != 0:
        return {"error": f"git add failed: {r.stderr.strip()}"}

    # Commit
    r = _git("commit", "-m", message)
    if r.returncode != 0:
        # Nothing to commit, surface cleanly
        return {"error": f"git commit failed: {r.stderr.strip() or r.stdout.strip()}"}

    sha = _git_out("rev-parse", "HEAD")
    short = _git_out("rev-parse", "--short", "HEAD")
    diffstat = _git("show", "--stat", "--oneline", "HEAD")
    return {
        "sha": sha,
        "short_sha": short,
        "branch": cur,
        "paths": resolved,
        "diffstat": diffstat.stdout if diffstat.returncode == 0 else "",
    }


# ─────────────────────────────── tasks ──────────────────────────────────────

def _load_tasks() -> list[dict[str, Any]]:
    _ensure_state_dir()
    if not TASKS_PATH.exists():
        return []
    try:
        data = json.loads(TASKS_PATH.read_text())
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _save_tasks(tasks: list[dict[str, Any]]) -> None:
    _ensure_state_dir()
    TASKS_PATH.write_text(json.dumps(tasks, indent=2))


def _next_id(tasks: list[dict[str, Any]]) -> int:
    return (max((int(t.get("id", 0)) for t in tasks), default=0) + 1)


def tool_tasks(op: str = "list", **kwargs: Any) -> dict[str, Any]:
    """Task list stored at ~/.mlx/develop/tasks.json.

    Ops: list, add, update, done, delete, next.
    """
    tasks = _load_tasks()

    if op == "list":
        status = kwargs.get("status")
        out = [t for t in tasks if (status is None or t.get("status") == status)]
        return {"count": len(out), "tasks": out}

    if op == "add":
        subject = kwargs.get("subject")
        if not subject:
            return {"error": "subject required"}
        t = {
            "id": _next_id(tasks),
            "subject": subject,
            "status": "pending",
            "notes": kwargs.get("notes", ""),
        }
        tasks.append(t)
        _save_tasks(tasks)
        return {"added": t, "count": len(tasks)}

    if op == "update":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        for t in tasks:
            if int(t.get("id", 0)) == int(tid):
                for field in ("subject", "status", "notes"):
                    if field in kwargs and kwargs[field] is not None:
                        t[field] = kwargs[field]
                if t.get("status") not in (None, "pending", "in_progress", "done"):
                    return {"error": f"bad status: {t['status']}"}
                _save_tasks(tasks)
                return {"updated": t}
        return {"error": f"no task id={tid}"}

    if op == "done":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        for t in tasks:
            if int(t.get("id", 0)) == int(tid):
                t["status"] = "done"
                _save_tasks(tasks)
                return {"done": t}
        return {"error": f"no task id={tid}"}

    if op == "delete":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        remaining = [t for t in tasks if int(t.get("id", 0)) != int(tid)]
        if len(remaining) == len(tasks):
            return {"error": f"no task id={tid}"}
        _save_tasks(remaining)
        return {"deleted": int(tid), "count": len(remaining)}

    if op == "next":
        for t in tasks:
            if t.get("status") == "in_progress":
                return {"next": t, "reason": "in_progress"}
        for t in tasks:
            if t.get("status") == "pending":
                return {"next": t, "reason": "pending"}
        return {"next": None, "reason": "nothing queued"}

    return {"error": f"unknown op: {op}"}


# ─────────────────────────────── registry ───────────────────────────────────

@dataclass(frozen=True)
class DevelopTool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., dict]

    def openai_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_DEVELOP_TOOLS: list[DevelopTool] = [
    DevelopTool(
        name="explore",
        description=(
            "Give the model project context — top-level dirs, file counts by "
            "extension, README/CLAUDE.md head, recent git log. Concise, no long dumps."
        ),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=lambda **_: tool_explore(),
    ),
    DevelopTool(
        name="explain",
        description=(
            "Return code at `path` with surrounding context so the model can "
            "describe it. `lines` is an inclusive range like '100-150'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "File path (relative to project root or absolute inside it)."},
                "lines":   {"type": "string", "description": "Range, e.g. '100-150'. Omit for whole file."},
                "context": {"type": "integer", "description": "Lines of surrounding context.", "default": 5},
            },
            "required": ["path"],
        },
        handler=tool_explain,
    ),
    DevelopTool(
        name="suggest",
        description=(
            "Return the file plus a recent git blame summary so the model can "
            "propose improvements. Optional `focus` narrows the discussion."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path":  {"type": "string", "description": "File path."},
                "focus": {"type": "string", "description": "What to focus on (optional)."},
            },
            "required": ["path"],
        },
        handler=tool_suggest,
    ),
    DevelopTool(
        name="debug",
        description=(
            "Collect evidence for a bug symptom — extracts candidate symbols "
            "and runs git grep for them. Iterate with a narrower symptom/path."
        ),
        parameters={
            "type": "object",
            "properties": {
                "symptom": {"type": "string", "description": "Symptom / error text."},
                "path":    {"type": "string", "description": "Optional path to scope the search."},
            },
            "required": ["symptom"],
        },
        handler=tool_debug,
    ),
    DevelopTool(
        name="commit",
        description=(
            "Commit work on the current safety branch. Refuses if the branch is "
            "not mlx-develop/*, or if any path is outside the project root. "
            "Never pushes, never amends, never skips hooks."
        ),
        parameters={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Commit message."},
                "paths":   {
                    "type": "array", "items": {"type": "string"},
                    "description": "Paths to stage. If empty, stages all changes.",
                },
            },
            "required": ["message"],
        },
        handler=tool_commit,
    ),
    DevelopTool(
        name="tasks",
        description=(
            "Task list backed by ~/.mlx/develop/tasks.json. Ops: list, add, "
            "update, done, delete, next. Schema: {id, subject, status, notes}."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":      {"type": "string", "enum": ["list", "add", "update", "done", "delete", "next"], "default": "list"},
                "id":      {"type": "integer", "description": "Task id (for update/done/delete)."},
                "subject": {"type": "string", "description": "Subject (for add/update)."},
                "status":  {"type": "string", "enum": ["pending", "in_progress", "done"], "description": "Status (for update or list filter)."},
                "notes":   {"type": "string", "description": "Notes (for add/update)."},
            },
            "required": [],
        },
        handler=tool_tasks,
    ),
]


def develop_tools() -> list[DevelopTool]:
    return list(_DEVELOP_TOOLS)


def develop_by_name(name: str) -> DevelopTool | None:
    for t in _DEVELOP_TOOLS:
        if t.name == name:
            return t
    return None


def develop_openai_specs() -> list[dict]:
    return [t.openai_spec() for t in _DEVELOP_TOOLS]


def call_develop_tool(name: str, arguments: dict[str, Any]) -> dict:
    """Dispatch a develop tool call."""
    t = develop_by_name(name)
    if t is None:
        return {"error": f"unknown develop tool: {name}"}
    try:
        return t.handler(**(arguments or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
