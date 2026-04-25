"""Self-development toolkit for `mlx develop`.

Each tool lives in its own module. This file is the thin registry:
it imports tool functions, declares the DevelopTool dataclass, and
exposes the public API used by cli.py.

Adding a tool: create develop/<name>.py with a tool_<name> function,
import it here, add a DevelopTool entry to _DEVELOP_TOOLS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .commit import tool_commit
from .context_sync import quick_staleness_check, tool_context_sync
from .debug import tool_debug
from .discourse import tool_converse, tool_discourse
from .explain import tool_explain
from .explore import tool_explore
from .mind import tool_mind
from .minds import tool_minds
from .session import (
    clear_session,
    ensure_safety_branch,
    git_current_branch,
    git_is_dirty,
    load_session,
    save_session,
)
from .hofstadter import tool_hofstadter
from .hofstadter_forge import tool_hofstadter_forge
from .shannon import tool_shannon
from .suggest import tool_suggest
from .tasks import tool_tasks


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
            "Return code at `path` with surrounding context. "
            "`lines` is an inclusive range like '100-150'."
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
            "Commit work on the current safety branch. Refuses if not on mlx-develop/*. "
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
            "Task list at ~/.mlx/develop/tasks.json. "
            "Ops: list, add, update, done, delete, next. Schema: {id, subject, status, notes}."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":      {"type": "string", "enum": ["list", "add", "update", "done", "delete", "next"], "default": "list"},
                "id":      {"type": "integer", "description": "Task id (for update/done/delete)."},
                "subject": {"type": "string", "description": "Task subject (for add/update)."},
                "status":  {"type": "string", "enum": ["pending", "in_progress", "done"]},
                "notes":   {"type": "string", "description": "Notes (for add/update)."},
            },
            "required": [],
        },
        handler=tool_tasks,
    ),
    DevelopTool(
        name="discourse",
        description=(
            "Send a prompt to any running local model server. Self-reliant oracle — "
            "no API key, no external service. Optionally inject a persona from the "
            "brilliant minds corpus as the system prompt (persona='feynman', 'shannon', etc.). "
            "Returns response + updated messages array for continued multi-turn dialogue."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt":     {"type": "string", "description": "What to ask."},
                "model":      {"type": "string", "description": "Server alias (e.g. 'llama', 'qwen') or port number. Default: first healthy server."},
                "persona":    {"type": "string", "description": "Mind name for system prompt injection (e.g. 'feynman', 'turing', 'shannon'). Use minds tool to list options."},
                "messages":   {"type": "array",  "description": "Prior conversation history (role/content pairs) for multi-turn. Pass back the returned messages to continue.", "items": {"type": "object"}},
                "max_tokens": {"type": "integer", "description": "Token budget.", "default": 512},
            },
            "required": ["prompt"],
        },
        handler=tool_discourse,
    ),
    DevelopTool(
        name="converse",
        description=(
            "Run a structured multi-turn dialogue between two model/persona configurations. "
            "Both can be on the same physical server with different personas. "
            "Returns a full transcript. Use persona_a/persona_b from the minds corpus."
        ),
        parameters={
            "type": "object",
            "properties": {
                "topic":      {"type": "string", "description": "Opening topic or question for the dialogue."},
                "persona_a":  {"type": "string", "description": "First participant's mind persona (e.g. 'feynman')."},
                "persona_b":  {"type": "string", "description": "Second participant's mind persona (e.g. 'shannon')."},
                "model_a":    {"type": "string", "description": "First participant's server alias or port. Default: any."},
                "model_b":    {"type": "string", "description": "Second participant's server alias or port. Default: any."},
                "rounds":     {"type": "integer", "description": "Full A→B exchange count.", "default": 2},
                "max_tokens": {"type": "integer", "description": "Token budget per turn.", "default": 300},
            },
            "required": ["topic"],
        },
        handler=tool_converse,
    ),
    DevelopTool(
        name="shannon",
        description=(
            "Shannon-lens code analysis. mode=analyze: signal/noise ratio, per-function entropy, "
            "redundancy detection, MDL estimate, and actionable guidance. "
            "mode=propose: proposed future tools for model self-awareness."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory (relative to project root). Default: src/mlxs.", "default": "."},
                "mode": {"type": "string", "enum": ["analyze", "propose"], "default": "analyze"},
            },
            "required": [],
        },
        handler=tool_shannon,
    ),
    DevelopTool(
        name="hofstadter",
        description=(
            "Hofstadter-lens code analysis. Three angles on the strange-loop signature of mlxs. "
            "mode=loops: sites of self-reference (functions naming themselves, files pointing at "
            "themselves, contexts framing the reading system). Pass narrate=true for one playful "
            "line per finding. mode=mirror: drift between documented self and actual self — "
            "context frontmatter `tokens` claims vs. measured length, LLAMA.md command roster vs. "
            "live _COMMANDS table. mode=analogy: parallel structure across modules — same name in "
            "different files, or same parameter shape under different names."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory (relative to project root). Ignored for mode=mirror.", "default": "."},
                "mode": {"type": "string", "enum": ["loops", "mirror", "analogy"], "default": "loops"},
                "narrate": {"type": "boolean", "description": "For mode=loops: emit one playful line per finding instead of structured site list.", "default": False},
            },
            "required": [],
        },
        handler=tool_hofstadter,
    ),
    DevelopTool(
        name="hofstadter_forge",
        description=(
            "Forge — let Llama help write by hiding the boring filesystem and decision-of-code "
            "part. op=pattern: describe an existing convention by reading code. op=scaffold: "
            "create a stub file at the canonical path. op=wire: register a component (idempotent). "
            "op=add: scaffold + wire in one call. op=edit: surgical anchor-based edit on any "
            "project file (refused unless `old` appears exactly once). "
            "Kinds: develop_tool | contrib_tool | context."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":          {"type": "string", "enum": ["pattern", "scaffold", "wire", "add", "edit"], "default": "pattern"},
                "kind":        {"type": "string", "enum": ["develop_tool", "contrib_tool", "context"], "default": "develop_tool"},
                "name":        {"type": "string", "description": "Component name (required for scaffold/wire/add)."},
                "description": {"type": "string", "description": "One-line purpose; surfaces in registry and tool spec."},
                "title":       {"type": "string", "description": "Human title for context kind."},
                "body":        {"type": "string", "description": "Initial body text for context kind."},
                "path":        {"type": "string", "description": "For op=edit: file path (relative to project root or user contexts)."},
                "old":         {"type": "string", "description": "For op=edit: exact existing string to replace (must be unique)."},
                "new":         {"type": "string", "description": "For op=edit: replacement string."},
                "force":       {"type": "boolean", "description": "Overwrite existing file in scaffold/add.", "default": False},
            },
            "required": [],
        },
        handler=tool_hofstadter_forge,
    ),
    DevelopTool(
        name="minds",
        description=(
            "Brilliant minds corpus access (85 historical figures). "
            "op=list: list all minds. op=load: return a mind's IDENTITY.md for injection as system context. "
            "op=search: search by keyword. depth=full adds research_philosophy.md."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":    {"type": "string", "enum": ["list", "load", "search"], "default": "list"},
                "name":  {"type": "string", "description": "Mind name (e.g. 'shannon', 'linus', 'feynman') or search term."},
                "depth": {"type": "string", "enum": ["core", "full"], "default": "core"},
            },
            "required": [],
        },
        handler=tool_minds,
    ),
    DevelopTool(
        name="mind",
        description=(
            "Persistent memory database at ~/.mlx/mind/. "
            "Namespaces: chats, contexts, docs, protocols, doctrines, notes, minds. "
            "op=namespaces: list all namespaces with file counts. "
            "op=list: list files in a namespace. "
            "op=read: read a file (namespace + name). "
            "op=write: write a file, creating or overwriting (namespace + name + content). "
            "op=append: append to a file, auto-creating it (namespace + name + content). "
            "op=delete: delete a file (namespace + name). "
            "op=search: full-text search across all namespaces (query required). "
            "Docs support subtrees: name='shannon/note' stores at docs/shannon/note.md."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op":        {"type": "string", "enum": ["namespaces", "list", "read", "write", "append", "delete", "search"], "default": "list"},
                "namespace": {"type": "string", "description": "One of: chats, contexts, docs, protocols, doctrines, notes, minds, tools."},
                "name":      {"type": "string", "description": "Filename or path within namespace (extension optional; defaults to .md)."},
                "content":   {"type": "string", "description": "Text content for write/append."},
                "query":     {"type": "string", "description": "Search term for op=search."},
                "ext":       {"type": "string", "description": "File extension without dot (default: md).", "default": "md"},
            },
            "required": [],
        },
        handler=tool_mind,
    ),
    DevelopTool(
        name="context_sync",
        description=(
            "Synchronize a context or docs file with live codebase state. "
            "mode=diff: report stale sections without writing. "
            "mode=patch: apply safe table patches (commands, tools) with backup. "
            "mode=append: append a dated ## Context Updates section, never touch existing content. "
            "target: 'mlxs' (main docs), 'llama-develop', 'llama-local', or a file path."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Context/docs file to check: 'mlxs', 'llama-develop', 'llama-local', or a relative path.",
                    "default": "mlxs",
                },
                "mode": {
                    "type": "string",
                    "enum": ["diff", "patch", "append"],
                    "default": "diff",
                    "description": "diff=report only, patch=apply table patches with backup, append=append updates section.",
                },
            },
            "required": [],
        },
        handler=tool_context_sync,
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
    t = develop_by_name(name)
    if t is None:
        return {"error": f"unknown develop tool: {name}"}
    try:
        return t.handler(**(arguments or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
