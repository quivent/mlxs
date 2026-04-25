"""Hofstadter forge — boring filesystem decisions, factored out.

Llama's bottleneck when extending mlxs is not creativity. It is the *boring*
part: where the file goes, what imports look like, how registration is
shaped, what naming convention this codebase uses for things-of-this-kind.
Those decisions are encoded in the existing code — but extracting them
requires reading three or four files first. forge reads them once and
returns the pattern as data, or applies it directly.

Operations
  pattern   — describe an existing convention by reading code.
              Returns directory, filename pattern, registry shape, examples.

  scaffold  — create a stub file at the canonical path.
              Llama fills in the body afterward.

  wire      — add the registration entry that makes a component callable.
              Idempotent: calling twice does nothing the second time.

  add       — scaffold + wire in one call. Highest-level entry point.

  edit      — surgical anchor-based edit (old → new) on any project file.
              Refused unless `old` appears EXACTLY ONCE — forces uniqueness
              and prevents accidental multi-site rewrites.

Supported kinds
  develop_tool   mlxs/fn_tools/develop/<name>.py    + DevelopTool registration
  contrib_tool   mlxs/fn_tools/contrib/<name>.py    (auto-discovered, no wire)
  context        ~/.mlx/mind/contexts/<name>.md     (loaded by /context, no wire)

Safety
  - Refuses to overwrite an existing file unless force=true.
  - wire is idempotent.
  - edit refuses ambiguous matches.
  - All paths are constrained to PROJECT_ROOT or the user contexts dir.

This is the writing primitive. With it, Llama's contributions are
conventional by construction — the existing code is the spec, and the spec
is enforced by the tool, not by the model's memory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ._shared import PROJECT_ROOT


USER_CONTEXT_DIR = Path.home() / ".mlx" / "mind" / "contexts"
DEVELOP_DIR = PROJECT_ROOT / "mlxs" / "fn_tools" / "develop"
CONTRIB_DIR = PROJECT_ROOT / "mlxs" / "fn_tools" / "contrib"


_DEVELOP_TOOL_TEMPLATE = '''"""TODO: one-line purpose for {name}."""

from __future__ import annotations

from typing import Any


def tool_{name}(arg1: str = "") -> dict[str, Any]:
    """{description}

    TODO: replace this body with the actual implementation.
    """
    return {{"ok": True, "tool": "{name}", "echo": arg1}}
'''


_CONTRIB_TOOL_TEMPLATE = '''"""TODO: one-line purpose for {name}."""

from __future__ import annotations

from mlxs.fn_tools import Tool


def _handler(arg1: str = "") -> dict:
    """The tool's actual work."""
    return {{"ok": True, "tool": "{name}", "echo": arg1}}


TOOL = Tool(
    name="{name}",
    description="{description}",
    parameters={{
        "type": "object",
        "properties": {{
            "arg1": {{"type": "string", "description": "TODO.", "default": ""}},
        }},
        "required": [],
    }},
    handler=_handler,
)
'''


_CONTEXT_TEMPLATE = '''---
name: {name}
title: "{title}"
source: "forged via hofstadter_forge"
tokens: 100
richness: medium
description: "{description}"
tags: ["forged"]
---
# {title}

{body}
'''


_KINDS: dict[str, dict[str, Any]] = {
    "develop_tool": {
        "dir": DEVELOP_DIR,
        "filename": "{name}.py",
        "name_pattern": r"^[a-z][a-z0-9_]*$",
        "template": _DEVELOP_TOOL_TEMPLATE,
        "registers": True,
        "registry_file": DEVELOP_DIR / "__init__.py",
    },
    "contrib_tool": {
        "dir": CONTRIB_DIR,
        "filename": "{name}.py",
        "name_pattern": r"^[a-z][a-z0-9_]*$",
        "template": _CONTRIB_TOOL_TEMPLATE,
        "registers": False,
        "registry_file": None,
    },
    "context": {
        "dir": USER_CONTEXT_DIR,
        "filename": "{name}.md",
        "name_pattern": r"^[a-z][a-z0-9-]*$",
        "template": _CONTEXT_TEMPLATE,
        "registers": False,
        "registry_file": None,
    },
}


def _kind_err(kind: str) -> dict | None:
    if kind not in _KINDS:
        return {"error": f"unknown kind: {kind!r}. Valid: {list(_KINDS)}"}
    return None


def _name_err(kind: str, name: str) -> dict | None:
    if not name:
        return {"error": "name required"}
    if not re.match(_KINDS[kind]["name_pattern"], name):
        return {"error": f"invalid name {name!r} for kind {kind}: must match {_KINDS[kind]['name_pattern']}"}
    return None


def _target(kind: str, name: str) -> Path:
    cfg = _KINDS[kind]
    return cfg["dir"] / cfg["filename"].format(name=name)


# ─────────────────────────── pattern ────────────────────────────────────────

def _op_pattern(kind: str) -> dict[str, Any]:
    err = _kind_err(kind)
    if err:
        return err
    cfg = _KINDS[kind]
    examples: list[str] = []
    if cfg["dir"].exists():
        examples = [
            f.name for f in sorted(cfg["dir"].iterdir())
            if f.is_file() and not f.name.startswith("_") and not f.name.startswith(".")
        ][:8]
    return {
        "kind": kind,
        "directory": str(cfg["dir"]),
        "filename_template": cfg["filename"],
        "name_pattern": cfg["name_pattern"],
        "registers": cfg["registers"],
        "registry_file": str(cfg["registry_file"]) if cfg["registry_file"] else None,
        "scaffold_lines": cfg["template"].count("\n"),
        "examples": examples,
        "next_step": (
            f"call hofstadter_forge(op='add', kind='{kind}', name='<your_name>', description='...')"
        ),
    }


# ─────────────────────────── scaffold ───────────────────────────────────────

def _op_scaffold(
    kind: str,
    name: str,
    description: str = "",
    title: str = "",
    body: str = "",
    force: bool = False,
) -> dict[str, Any]:
    err = _kind_err(kind) or _name_err(kind, name)
    if err:
        return err
    cfg = _KINDS[kind]
    cfg["dir"].mkdir(parents=True, exist_ok=True)
    target = _target(kind, name)
    if target.exists() and not force:
        return {
            "error": f"already exists: {target}",
            "hint": "pass force=true to overwrite",
            "path": str(target),
        }
    rendered = cfg["template"].format(
        name=name,
        description=description or f"TODO: describe {name}",
        title=title or name.replace("-", " ").replace("_", " ").title(),
        body=body or "TODO: write the body of this context.",
    )
    target.write_text(rendered, encoding="utf-8")
    return {
        "scaffolded": True,
        "path": str(target),
        "kind": kind,
        "name": name,
        "lines_written": rendered.count("\n"),
        "next_step": (
            f"call hofstadter_forge(op='wire', kind='{kind}', name='{name}', description='...')"
            if cfg["registers"]
            else f"already callable — no wiring needed for kind={kind}"
        ),
    }


# ─────────────────────────── wire (develop_tool only) ───────────────────────

def _wire_develop_tool(name: str, description: str) -> dict[str, Any]:
    init_file = DEVELOP_DIR / "__init__.py"
    if not init_file.exists():
        return {"error": f"registry file missing: {init_file}"}
    src = init_file.read_text(encoding="utf-8")
    import_line = f"from .{name} import tool_{name}"
    if import_line in src:
        return {"already_wired": True, "name": name, "registry_file": str(init_file)}

    imports = re.findall(r"^from \.(\w+) import tool_\w+$", src, re.MULTILINE)
    if not imports:
        return {"error": "no existing tool imports detected; wire manually"}

    insert_after: str | None = None
    for m in sorted(imports):
        if m < name:
            insert_after = m
        else:
            break
    if insert_after is not None:
        anchor = f"from .{insert_after} import tool_{insert_after}"
        new_src = src.replace(anchor, f"{anchor}\n{import_line}", 1)
    else:
        first = sorted(imports)[0]
        anchor = f"from .{first} import tool_{first}"
        new_src = src.replace(anchor, f"{import_line}\n{anchor}", 1)

    desc_clean = description.replace('"', "'").strip() or f"TODO: describe {name}"
    entry = (
        f'    DevelopTool(\n'
        f'        name="{name}",\n'
        f'        description=(\n'
        f'            "{desc_clean}"\n'
        f'        ),\n'
        f'        parameters={{\n'
        f'            "type": "object",\n'
        f'            "properties": {{\n'
        f'                "arg1": {{"type": "string", "description": "TODO.", "default": ""}},\n'
        f'            }},\n'
        f'            "required": [],\n'
        f'        }},\n'
        f'        handler=tool_{name},\n'
        f'    ),\n'
    )
    closing_re = re.compile(r"(\]\s*\n+\s*def develop_tools)")
    new_src, n = closing_re.subn(entry + r"\1", new_src, count=1)
    if n != 1:
        return {"error": "could not locate _DEVELOP_TOOLS list closing; wire manually"}

    init_file.write_text(new_src, encoding="utf-8")
    return {
        "wired": True,
        "name": name,
        "registry_file": str(init_file),
        "next_step": "fill in the body of the tool, then test via develop_by_name + call_develop_tool.",
    }


def _op_wire(kind: str, name: str, description: str = "") -> dict[str, Any]:
    err = _kind_err(kind) or _name_err(kind, name)
    if err:
        return err
    if not _KINDS[kind]["registers"]:
        return {
            "already_callable": True,
            "kind": kind,
            "note": f"no registration needed for kind={kind}",
        }
    if kind == "develop_tool":
        return _wire_develop_tool(name, description or f"TODO: describe {name}")
    return {"error": f"wire not implemented for kind={kind}"}


# ─────────────────────────── add (scaffold + wire) ──────────────────────────

def _op_add(
    kind: str,
    name: str,
    description: str = "",
    title: str = "",
    body: str = "",
    force: bool = False,
) -> dict[str, Any]:
    s = _op_scaffold(kind, name, description=description, title=title, body=body, force=force)
    if "error" in s:
        return s
    if not _KINDS[kind]["registers"]:
        return {"added": True, "kind": kind, "name": name, "scaffold": s}
    w = _op_wire(kind, name, description=description)
    return {"added": "error" not in w, "kind": kind, "name": name, "scaffold": s, "wire": w}


# ─────────────────────────── edit (surgical) ────────────────────────────────

def _within_allowed(p: Path) -> bool:
    p = p.resolve()
    try:
        p.relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        pass
    try:
        p.relative_to(USER_CONTEXT_DIR.resolve())
        return True
    except ValueError:
        return False


def _op_edit(path: str, old: str, new: str) -> dict[str, Any]:
    if not path:
        return {"error": "path required"}
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    if not _within_allowed(p):
        return {"error": f"path outside allowed roots: {p}"}
    if not p.exists():
        return {"error": f"file not found: {p}"}
    src = p.read_text(encoding="utf-8")
    count = src.count(old)
    if count == 0:
        return {"error": "`old` not found in file — refused.", "path": str(p)}
    if count > 1:
        return {
            "error": f"`old` appears {count} times — must be unique. Add surrounding context.",
            "path": str(p),
            "occurrences": count,
        }
    p.write_text(src.replace(old, new, 1), encoding="utf-8")
    return {
        "edited": True,
        "path": str(p),
        "delta_chars": len(new) - len(old),
    }


# ─────────────────────────── public entry ──────────────────────────────────

def tool_hofstadter_forge(
    op: str = "pattern",
    kind: str = "develop_tool",
    name: str = "",
    description: str = "",
    title: str = "",
    body: str = "",
    path: str = "",
    old: str = "",
    new: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Hofstadter forge — let Llama help write by hiding the boring decisions.

    op=pattern   describe an existing convention. Required: kind.
    op=scaffold  create a stub file at the canonical path. Required: kind, name.
    op=wire      register a component (idempotent). Required: kind, name.
    op=add       scaffold + wire in one call. Required: kind, name.
    op=edit      surgical anchor-based edit. Required: path, old, new.
                 Refused unless `old` appears EXACTLY ONCE in the file.

    Kinds: develop_tool | contrib_tool | context.
    """
    if op == "pattern":
        return _op_pattern(kind)
    if op == "scaffold":
        return _op_scaffold(kind, name, description=description, title=title, body=body, force=force)
    if op == "wire":
        return _op_wire(kind, name, description=description)
    if op == "add":
        return _op_add(kind, name, description=description, title=title, body=body, force=force)
    if op == "edit":
        return _op_edit(path, old, new)
    return {"error": f"unknown op: {op!r}. Valid: pattern, scaffold, wire, add, edit."}
