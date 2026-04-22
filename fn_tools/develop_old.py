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

import ast
import json
import math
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
JOURNAL_PATH = DEVELOP_STATE_DIR / "journal.jsonl"
BRILLIANT_MINDS_ROOT = Path(os.path.expanduser("~/benchmarks/Work/brilliant_minds"))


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


# ─────────────────────────────── reflect ────────────────────────────────────

def tool_reflect(aspect: str | None = None) -> dict[str, Any]:
    """Self-portrait: tool registry, session, pending tasks, optionally this source file."""
    tools_summary = [
        {"name": t.name, "description": (t.description or "").split(".")[0]}
        for t in _DEVELOP_TOOLS
    ]
    sess = load_session()
    tasks_data = _load_tasks()
    pending = [t for t in tasks_data if t.get("status") != "done"]

    result: dict[str, Any] = {
        "tool_count": len(_DEVELOP_TOOLS),
        "tools": tools_summary,
        "session": sess,
        "pending_task_count": len(pending),
    }

    if aspect == "source":
        # The tool that reads itself — the strange loop closes here
        result["source"] = Path(__file__).read_text(encoding="utf-8", errors="replace")
    elif aspect == "tasks":
        result["tasks"] = tasks_data

    return result


# ─────────────────────────────── ask_claude ─────────────────────────────────

def tool_ask_claude(question: str, context: str | None = None) -> dict[str, Any]:
    """Consult Claude (frontier model) for analysis too complex for the local model."""
    try:
        import anthropic
    except ImportError:
        return {"error": "anthropic package not installed; pip install anthropic"}

    prompt = question if not context else f"Context:\n{context}\n\nQuestion: {question}"

    try:
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text if resp.content else ""
        return {
            "response": text,
            "model": resp.model,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ─────────────────────────────── journal ────────────────────────────────────

def tool_journal(op: str = "read", entry: str | None = None,
                 tag: str | None = None, n: int = 20) -> dict[str, Any]:
    """Persistent insight journal at ~/.mlx/develop/journal.jsonl.

    Ops: add (write entry+tag), read (latest N), search (by term in entry or tag).
    """
    from datetime import datetime, timezone
    _ensure_state_dir()

    def _load() -> list[dict]:
        if not JOURNAL_PATH.exists():
            return []
        out: list[dict] = []
        for line in JOURNAL_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    if op == "add":
        if not entry:
            return {"error": "entry required"}
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "entry": entry,
        }
        if tag:
            record["tag"] = tag
        with JOURNAL_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return {"added": record}

    if op == "read":
        records = _load()
        return {"count": len(records), "entries": records[-n:]}

    if op == "search":
        if not entry:
            return {"error": "entry (search term) required for search"}
        records = _load()
        term = entry.lower()
        hits = [r for r in records
                if term in r.get("entry", "").lower() or term in r.get("tag", "").lower()]
        return {"count": len(hits), "entries": hits[-n:]}

    return {"error": f"unknown op: {op}. Use add, read, or search"}


# ─────────────────────────────── test ───────────────────────────────────────

def tool_test(pattern: str | None = None, path: str | None = None,
              timeout: int = 60) -> dict[str, Any]:
    """Run pytest against the project and return results. Close the evaluation loop."""
    cmd = ["python", "-m", "pytest", "-x", "--tb=short", "-q"]
    if pattern:
        cmd.extend(["-k", pattern])
    if path:
        p = _resolve_in_project(path)
        if p is None:
            return {"error": f"path outside project root: {path}"}
        cmd.append(str(p))
    try:
        r = subprocess.run(
            cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout,
        )
        return {
            "exit_code": r.returncode,
            "passed": r.returncode == 0,
            "stdout": r.stdout[-4000:],
            "stderr": r.stderr[-2000:],
            "command": " ".join(cmd),
        }
    except subprocess.TimeoutExpired:
        return {"error": f"tests timed out after {timeout}s"}
    except FileNotFoundError:
        return {"error": "pytest not found; pip install pytest"}


# ─────────────────────────────── write_tool ─────────────────────────────────

def tool_write_tool(name: str, description: str, parameters: dict,
                    python_def: str, persist: bool = False) -> dict[str, Any]:
    """Define a new develop tool at runtime — the toolkit that extends itself.

    `python_def` must be a complete Python function definition named `tool_<name>`.
    With persist=True the function is also appended to develop.py permanently.
    """
    import ast

    if not name or not re.match(r"^[a-z][a-z0-9_]{1,39}$", name):
        return {"error": f"invalid tool name {name!r}: must be lowercase alphanumeric/underscore"}
    if develop_by_name(name):
        return {"error": f"tool {name!r} already exists"}

    expected_fn = f"tool_{name}"
    try:
        tree = ast.parse(python_def, mode="exec")
    except SyntaxError as e:
        return {"error": f"syntax error in python_def: {e}"}

    func_defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return {"error": "python_def must contain at least one def statement"}
    if func_defs[0].name != expected_fn:
        return {"error": f"function must be named {expected_fn!r}, got {func_defs[0].name!r}"}

    # Execute into module globals so the handler has full module access
    try:
        exec(compile(tree, "<write_tool>", "exec"), globals())
    except Exception as e:
        return {"error": f"execution error: {type(e).__name__}: {e}"}

    handler = globals().get(expected_fn)
    if not callable(handler):
        return {"error": f"{expected_fn} did not resolve to a callable after exec"}

    new_tool = DevelopTool(
        name=name, description=description, parameters=parameters, handler=handler,
    )
    _DEVELOP_TOOLS.append(new_tool)

    result: dict[str, Any] = {
        "registered": name,
        "tool_count": len(_DEVELOP_TOOLS),
        "persisted": False,
    }

    if persist:
        src_path = Path(__file__)
        try:
            existing = src_path.read_text(encoding="utf-8")
            marker = "# ─────────────────────────────── registry ───────────────────────────────────"
            if marker in existing:
                header = f"\n\n# ─────────────────────────────── {name} (generated) ──────────────────────\n\n"
                new_src = existing.replace(marker, header + python_def + "\n\n\n" + marker, 1)
                src_path.write_text(new_src, encoding="utf-8")
                result["persisted"] = True
                result["persisted_to"] = str(src_path)
            else:
                result["persist_error"] = "registry marker not found in source file"
        except OSError as e:
            result["persist_error"] = str(e)

    return result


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
    DevelopTool(
        name="reflect",
        description=(
            "Self-portrait of the develop system: tool registry, session state, "
            "pending task count. Pass aspect='source' to read this very file; "
            "aspect='tasks' for the full task list."
        ),
        parameters={
            "type": "object",
            "properties": {
                "aspect": {
                    "type": "string",
                    "enum": ["source", "tasks"],
                    "description": "Optional deep-dive: 'source' returns develop.py itself; 'tasks' returns full task list.",
                },
            },
            "required": [],
        },
        handler=tool_reflect,
    ),
    DevelopTool(
        name="ask_claude",
        description=(
            "Consult Claude (claude-sonnet-4-6, a frontier model) for analysis, "
            "design judgment, code review, or any question too complex for the local model. "
            "A level crossing: the tool calls the mind that wrote the context in which this tool runs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "What to ask Claude."},
                "context":  {"type": "string", "description": "Optional context — code snippet, error trace, etc."},
            },
            "required": ["question"],
        },
        handler=tool_ask_claude,
    ),
    DevelopTool(
        name="journal",
        description=(
            "Persistent insight journal at ~/.mlx/develop/journal.jsonl. "
            "Record learnings, decisions, and hypotheses that outlast a session. "
            "Ops: add (write entry+optional tag), read (latest N), search (by term)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":    {"type": "string", "enum": ["add", "read", "search"], "default": "read"},
                "entry": {"type": "string", "description": "Entry text (for add) or search term (for search)."},
                "tag":   {"type": "string", "description": "Optional tag/category (for add)."},
                "n":     {"type": "integer", "description": "Max entries to return (for read/search).", "default": 20},
            },
            "required": [],
        },
        handler=tool_journal,
    ),
    DevelopTool(
        name="test",
        description=(
            "Run pytest against the project and return results. "
            "Closes the evaluation loop: modify code, then verify correctness. "
            "Use pattern to filter by test name, path to scope to a file."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "pytest -k expression to filter tests."},
                "path":    {"type": "string", "description": "Specific test file or directory."},
                "timeout": {"type": "integer", "description": "Timeout in seconds.", "default": 60},
            },
            "required": [],
        },
        handler=tool_test,
    ),
    DevelopTool(
        name="write_tool",
        description=(
            "Define a new develop tool at runtime — the toolkit that extends itself. "
            "Provide name, description, parameters (JSON Schema object), and a complete "
            "Python function definition named tool_<name>. "
            "With persist=True the new tool is appended to develop.py permanently, "
            "closing the loop: the system that writes its own tools."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name":        {"type": "string", "description": "Tool name, lowercase alphanumeric/underscore, e.g. 'scan_imports'."},
                "description": {"type": "string", "description": "Human-readable description for the tool registry."},
                "parameters":  {"type": "object", "description": "JSON Schema describing the tool's parameters."},
                "python_def":  {"type": "string", "description": "Complete Python function (def tool_<name>(...) -> dict[str, Any]: ...)."},
                "persist":     {"type": "boolean", "description": "If true, appends the function to develop.py permanently.", "default": False},
            },
            "required": ["name", "description", "parameters", "python_def"],
        },
        handler=tool_write_tool,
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
