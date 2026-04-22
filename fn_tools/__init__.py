"""LLM-callable function tools.

Each tool has a JSONSchema spec (OpenAI tools format) and a Python handler.
Tools are exposed to the model via the `tools` field on chat completions;
responses containing `tool_calls` can be dispatched through `call_tool()`.

Tool search order:
  1. Built-in tools (ls, find, grep, read, write) — defined in this file
  2. Repo contrib tools      — fn_tools/contrib/*.py          (committed, ships with repo)
  3. Bundled mind tools      — <pkg>/mind/tools/*.py           (from `mlx mind package`)
  4. User home tools         — ~/.mlx/mind/tools/*.py          (personal additions/overrides)

Later entries override earlier ones by name.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .fs import tool_find, tool_grep, tool_ls, tool_read, tool_write


CONTRIB_TOOL_DIR      = Path(__file__).parent / "contrib"
BUNDLED_MIND_TOOL_DIR = Path(__file__).parent.parent / "mind" / "tools"
USER_TOOL_DIR         = Path.home() / ".mlx" / "mind" / "tools"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSONSchema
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


_TOOLS: list[Tool] = [
    Tool(
        name="ls",
        description="List files and subdirectories in a directory.",
        parameters={
            "type": "object",
            "properties": {
                "path":   {"type": "string", "description": "Directory path.", "default": "."},
                "hidden": {"type": "boolean", "description": "Include dotfiles.", "default": False},
            },
            "required": [],
        },
        handler=tool_ls,
    ),
    Tool(
        name="find",
        description="Find files by name glob (e.g. '*.py', '**/test_*.ts') under a root directory.",
        parameters={
            "type": "object",
            "properties": {
                "pattern":     {"type": "string", "description": "Glob pattern."},
                "root":        {"type": "string", "description": "Root directory.", "default": "."},
                "max_results": {"type": "integer", "description": "Max matches to return.", "default": 100},
            },
            "required": ["pattern"],
        },
        handler=tool_find,
    ),
    Tool(
        name="grep",
        description="Search file contents for a regex pattern under a path.",
        parameters={
            "type": "object",
            "properties": {
                "pattern":          {"type": "string", "description": "Regex pattern."},
                "path":             {"type": "string", "description": "File or directory to search.", "default": "."},
                "case_insensitive": {"type": "boolean", "description": "Case-insensitive match.", "default": False},
                "max_matches":      {"type": "integer", "description": "Max matches to return.", "default": 50},
                "include":          {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
            },
            "required": ["pattern"],
        },
        handler=tool_grep,
    ),
    Tool(
        name="read",
        description="Read a text file. Returns up to `limit` lines from `offset`.",
        parameters={
            "type": "object",
            "properties": {
                "path":   {"type": "string", "description": "File path."},
                "offset": {"type": "integer", "description": "Start line (0-indexed).", "default": 0},
                "limit":  {"type": "integer", "description": "Max lines to return.", "default": 200},
            },
            "required": ["path"],
        },
        handler=tool_read,
    ),
    Tool(
        name="write",
        description="Write text to a file. Overwrites by default; pass append=true to append.",
        parameters={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "File path."},
                "content": {"type": "string", "description": "Text content to write."},
                "append":  {"type": "boolean", "description": "Append instead of overwriting.", "default": False},
            },
            "required": ["path", "content"],
        },
        handler=tool_write,
    ),
]


def _load_tools_from(directory: Path, prefix: str) -> dict[str, Tool]:
    """Load Tool objects from all non-underscore .py files in directory."""
    result: dict[str, Tool] = {}
    if not directory.exists():
        return result
    for f in sorted(directory.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"{prefix}_{f.stem}", f)
            mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            t = getattr(mod, "TOOL", None)
            if isinstance(t, Tool):
                result[t.name] = t
        except Exception as e:
            print(f"[fn_tools] skip {f.name}: {e}")
    return result


def _load_user_tools() -> list[Tool]:
    """Load tools in precedence order: contrib → bundled-mind → user (later wins)."""
    contrib = _load_tools_from(CONTRIB_TOOL_DIR, "mlx_contrib_tool")
    bundled = _load_tools_from(BUNDLED_MIND_TOOL_DIR, "mlx_bundled_tool")
    user    = _load_tools_from(USER_TOOL_DIR, "mlx_user_tool")
    return list({**contrib, **bundled, **user}.values())


def all_tools() -> list[Tool]:
    return list(_TOOLS) + _load_user_tools()


def by_name(name: str) -> Tool | None:
    for t in all_tools():
        if t.name == name:
            return t
    return None


def user_tool_path(name: str) -> Path:
    """Location of a user tool file (may or may not exist)."""
    return USER_TOOL_DIR / f"{name}.py"


def is_builtin(name: str) -> bool:
    return any(t.name == name for t in _TOOLS)


def openai_specs() -> list[dict]:
    """Return the tools array to pass as the `tools` field on chat completions."""
    return [t.openai_spec() for t in _TOOLS]


def call_tool(name: str, arguments: dict[str, Any]) -> dict:
    """Dispatch a tool call. `arguments` is the parsed JSON from tool_call.function.arguments."""
    t = by_name(name)
    if t is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return t.handler(**arguments)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
