"""Context synchronization — keep model self-context accurate as the codebase evolves.

Probes live codebase state, diffs against what context/docs files claim, and
applies safe patches. Table rows (commands, tools, files) are patched
automatically; narrative sections require manual review.

mode=diff    — report staleness, no changes written
mode=patch   — apply safe patches (table rows only), backup first
mode=append  — append a dated ## Context Updates section, never touch existing
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._shared import (
    BRILLIANT_MINDS_ROOT,
    DEVELOP_STATE_DIR,
    PROJECT_ROOT,
    _ensure_state_dir,
    _git,
)

# ─── Probe: live codebase state ─────────────────────────────────────────────

def _probe_commands() -> dict[str, str]:
    """Parse _COMMANDS dict from cli.py. Returns {command: handler_hint}."""
    cli = PROJECT_ROOT / "mlxs" / "cli.py"
    if not cli.exists():
        return {}
    text = cli.read_text(encoding="utf-8", errors="replace")
    start = text.find("_COMMANDS = {")
    end = text.find("\n}", start) + 2
    if start == -1 or end < start:
        return {}
    block = text[start:end]
    # Match "name": _cmd_something  (with optional comment)
    pattern = re.compile(r'"([a-z_]+)"\s*:\s*(\w+)', re.MULTILINE)
    out: dict[str, str] = {}
    for m in pattern.finditer(block):
        name = m.group(1)
        handler = m.group(2)
        # Skip aliases (handler already seen)
        if name not in out:
            out[name] = handler
    return out


def _probe_develop_tools() -> list[dict[str, str]]:
    """Parse _DEVELOP_TOOLS from fn_tools/develop/__init__.py.
    Returns list of {name, description}."""
    init = PROJECT_ROOT / "mlxs" / "fn_tools" / "develop" / "__init__.py"
    if not init.exists():
        return []
    text = init.read_text(encoding="utf-8", errors="replace")
    start = text.find("_DEVELOP_TOOLS")
    if start == -1:
        return []
    block = text[start:]
    # Find DevelopTool( blocks; extract name= and first line of description=
    tool_re = re.compile(
        r'DevelopTool\(\s*name="([^"]+)".*?description=\(\s*"([^"]+)"',
        re.DOTALL,
    )
    results = []
    for m in tool_re.finditer(block):
        results.append({"name": m.group(1), "description": m.group(2).strip()})
    return results


def _probe_source_files() -> list[dict[str, Any]]:
    """Walk src/mlxs/ for .py files. Returns [{path, bytes}]."""
    pkg = PROJECT_ROOT / "mlxs"
    if not pkg.exists():
        return []
    files = []
    for f in sorted(pkg.rglob("*.py")):
        if "__pycache__" in str(f) or f.name.startswith("_"):
            continue
        try:
            rel = str(f.relative_to(pkg))
            files.append({"path": rel, "bytes": f.stat().st_size})
        except (OSError, ValueError):
            continue
    return files


def _probe_contexts() -> list[str]:
    """List available context names from bundled + user dirs."""
    bundled = PROJECT_ROOT / "mlxs" / "contexts"
    user = Path.home() / ".mlx" / "context"
    names: list[str] = []
    seen: set[str] = set()
    for d in (bundled, user):
        if not d.exists():
            continue
        for p in sorted(d.glob("*.md")):
            if not p.name.startswith(".") and p.stem not in seen:
                seen.add(p.stem)
                names.append(p.stem)
    return names


# ─── Resolve target file ────────────────────────────────────────────────────

def _resolve_target(target: str) -> Path | None:
    """Resolve a target name to a file path.

    Checks in order: special aliases, docs/, contexts/, user context dir,
    project root, relative path from project root, absolute path.
    """
    if Path(target).is_absolute():
        p = Path(target)
        return p if p.exists() else None

    # Special alias: 'mlxs' = the live agent guide LLAMA.md.
    aliases = {
        "mlxs":   PROJECT_ROOT / "mlxs" / "LLAMA.md",
        "llama":  PROJECT_ROOT / "mlxs" / "LLAMA.md",
        "agent":  PROJECT_ROOT / "mlxs" / "LLAMA.md",
        "manual": PROJECT_ROOT / "mlxs" / "MANUAL_USAGE.md",
        "shannon-doc": PROJECT_ROOT / "mlxs" / "SHANNON.md",
    }
    if target in aliases and aliases[target].exists():
        return aliases[target]

    candidates = [
        PROJECT_ROOT / "mlxs" / "docs" / f"{target}.md",
        PROJECT_ROOT / "mlxs" / "docs" / target,
        PROJECT_ROOT / "mlxs" / "contexts" / f"{target}.md",
        Path.home() / ".mlx" / "mind" / "contexts" / f"{target}.md",
        PROJECT_ROOT / "mlxs" / f"{target}.md",  # top-level repo docs (LLAMA, SHANNON, MANUAL_USAGE)
        PROJECT_ROOT / "mlxs" / target,
        PROJECT_ROOT / target,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


# ─── Markdown table parser ───────────────────────────────────────────────────

_TABLE_ROW = re.compile(r"^\|(.+)\|[ \t]*$")


def _parse_tables(content: str) -> list[dict[str, Any]]:
    """Extract all markdown tables. Each table: {start, end, headers, sep, rows, raw}."""
    lines = content.splitlines(keepends=True)
    tables: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        if not _TABLE_ROW.match(lines[i]):
            i += 1
            continue
        # Find contiguous block of | lines
        j = i
        while j < len(lines) and _TABLE_ROW.match(lines[j]):
            j += 1
        block_lines = lines[i:j]
        if len(block_lines) < 2:
            i = j
            continue
        # First line = header, second = separator
        headers = [c.strip() for c in block_lines[0].strip("|").split("|")]
        sep_raw = block_lines[1]
        data_rows: list[list[str]] = []
        for rl in block_lines[2:]:
            cells = [c.strip() for c in rl.strip().strip("|").split("|")]
            # Pad or trim to match header width
            while len(cells) < len(headers):
                cells.append("")
            data_rows.append(cells[:len(headers)])

        # Compute byte offsets
        char_start = sum(len(l) for l in lines[:i])
        char_end = sum(len(l) for l in lines[:j])
        raw = "".join(block_lines)
        tables.append({
            "line_start": i,
            "line_end": j,
            "char_start": char_start,
            "char_end": char_end,
            "headers": headers,
            "sep_raw": sep_raw,
            "rows": data_rows,
            "raw": raw,
        })
        i = j
    return tables


def _find_heading_before(content: str, char_pos: int, max_lookback: int = 2000) -> str:
    """Return the nearest heading text before char_pos."""
    search_in = content[max(0, char_pos - max_lookback): char_pos]
    matches = list(re.finditer(r"^#{1,3}\s+(.+)$", search_in, re.MULTILINE))
    if not matches:
        return ""
    return matches[-1].group(1).strip()


# ─── Table fingerprinting ────────────────────────────────────────────────────

def _table_kind(headers: list[str]) -> str | None:
    """Identify table type from its header row."""
    h = [c.lower() for c in headers]
    if h and "command" in h[0]:
        return "commands"
    if h and "tool" in h[0] and len(h) >= 2 and ("purpose" in h[1] or "what" in h[1] or "does" in h[1]):
        return "develop_tools"
    if h and "alias" in h[0]:
        return "models"
    if h and ("resource" in h[0] or "path" in h[0]) and "location" in (h[1] if len(h) > 1 else ""):
        return "paths"
    return None


# ─── Diffing ─────────────────────────────────────────────────────────────────

def _diff_commands(table: dict, live: dict[str, str]) -> dict[str, Any]:
    """Compare commands table to live _COMMANDS."""
    table_keys = {row[0].split()[0].strip("`") for row in table["rows"] if row}
    live_keys = set(live.keys())
    # Remove known aliases
    aliases = {"servers"}
    live_keys -= aliases
    table_keys -= aliases
    return {
        "added": sorted(live_keys - table_keys),
        "removed": sorted(table_keys - live_keys),
        "unchanged": sorted(table_keys & live_keys),
    }


def _diff_develop_tools(table: dict, live: list[dict]) -> dict[str, Any]:
    """Compare develop tools table to live _DEVELOP_TOOLS."""
    table_keys = {row[0].strip("`").strip() for row in table["rows"] if row}
    live_keys = {t["name"] for t in live}
    return {
        "added": sorted(live_keys - table_keys),
        "removed": sorted(table_keys - live_keys),
        "unchanged": sorted(table_keys & live_keys),
    }


# ─── Rebuilding tables ───────────────────────────────────────────────────────

def _rebuild_table(
    headers: list[str],
    sep_raw: str,
    rows: list[list[str]],
) -> str:
    """Rebuild a markdown table from headers, separator, and new rows."""
    col_widths = [max(len(h), max((len(r[i]) if i < len(r) else 0 for r in rows), default=0))
                  for i, h in enumerate(headers)]
    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "|" + "|".join("-" * (w + 2) for w in col_widths) + "|"
    data_lines = [
        "| " + " | ".join((row[i] if i < len(row) else "").ljust(col_widths[i])
                           for i in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + data_lines) + "\n"


def _merge_rows(
    existing_rows: list[list[str]],
    added_names: list[str],
    removed_names: list[str],
    new_row_fn: Any,
    key_col: int = 0,
) -> list[list[str]]:
    """Merge: remove stale rows, keep existing, append new."""
    kept = [r for r in existing_rows if r[key_col].strip("`").strip() not in removed_names]
    existing_names = {r[key_col].strip("`").strip() for r in kept}
    for name in added_names:
        if name not in existing_names:
            kept.append(new_row_fn(name))
    return kept


# ─── Patching ────────────────────────────────────────────────────────────────

def _backup_file(path: Path) -> Path:
    """Copy file to .mlx/develop/backups/ before patching."""
    _ensure_state_dir()
    backup_dir = DEVELOP_STATE_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = backup_dir / f"{path.stem}-{ts}{path.suffix}"
    backup_path.write_bytes(path.read_bytes())
    return backup_path


def _apply_table_patch(content: str, table: dict, new_rows: list[list[str]]) -> str:
    """Replace the data rows of a table in content. Header and separator preserved."""
    rebuilt = _rebuild_table(table["headers"], table["sep_raw"], new_rows)
    return content[: table["char_start"]] + rebuilt + content[table["char_end"]:]


# ─── Append mode ─────────────────────────────────────────────────────────────

def _build_append_section(diffs: list[dict[str, Any]]) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"\n\n## Context Updates ({ts})\n"]
    lines.append("*Auto-detected. Apply with `context_sync(mode='patch')` or review manually.*\n")
    for d in diffs:
        section = d["section"]
        added = d.get("added", [])
        removed = d.get("removed", [])
        if not added and not removed:
            continue
        lines.append(f"\n### {section}\n")
        if added:
            lines.append(f"**Added:** {', '.join(f'`{x}`' for x in added)}\n")
        if removed:
            lines.append(f"**Removed:** {', '.join(f'`{x}`' for x in removed)}\n")
    return "".join(lines)


# ─── Main tool ───────────────────────────────────────────────────────────────

def tool_context_sync(
    target: str = "mlxs",
    mode: str = "diff",
) -> dict[str, Any]:
    """Synchronize a context or docs file with live codebase state.

    target  — file to check: 'mlxs' (docs), 'llama-develop', 'llama-local',
              or a relative path inside the project root
    mode    — 'diff': report only | 'patch': apply safe table patches, backup first
              | 'append': append an Updates section, never touch existing content
    """
    path = _resolve_target(target)
    if path is None:
        return {"error": f"target not found: {target!r}"}

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return {"error": f"could not read {path}: {e}"}

    # --- Probe live state ---
    live_commands = _probe_commands()
    live_tools = _probe_develop_tools()

    # --- Parse tables ---
    tables = _parse_tables(content)

    # --- Diff each table we recognize ---
    diffs: list[dict[str, Any]] = []
    table_patches: list[dict[str, Any]] = []  # (table, new_rows) pairs for patch mode

    for table in tables:
        kind = _table_kind(table["headers"])
        heading = _find_heading_before(content, table["char_start"])
        if kind is None:
            continue

        if kind == "commands":
            d = _diff_commands(table, live_commands)
            section_diff = {
                "section": "Commands",
                "heading": heading,
                "kind": kind,
                "added": d["added"],
                "removed": d["removed"],
                "unchanged_count": len(d["unchanged"]),
                "safe_to_patch": True,
            }
            if d["added"] or d["removed"]:
                diffs.append(section_diff)
                # Build new rows: keep existing, add new, remove stale
                new_rows = _merge_rows(
                    table["rows"],
                    added_names=d["added"],
                    removed_names=d["removed"],
                    new_row_fn=lambda name: [f"`mlx {name}`", f"(added — fill in description)"],
                    key_col=0,
                )
                table_patches.append({"table": table, "new_rows": new_rows, "section": "Commands"})

        elif kind == "develop_tools":
            d = _diff_develop_tools(table, live_tools)
            # Build description lookup from live tools
            desc_lookup = {t["name"]: t["description"] for t in live_tools}
            section_diff = {
                "section": "Develop tools",
                "heading": heading,
                "kind": kind,
                "added": d["added"],
                "removed": d["removed"],
                "unchanged_count": len(d["unchanged"]),
                "safe_to_patch": True,
            }
            if d["added"] or d["removed"]:
                diffs.append(section_diff)
                new_rows = _merge_rows(
                    table["rows"],
                    added_names=d["added"],
                    removed_names=d["removed"],
                    new_row_fn=lambda name: [f"`{name}`", desc_lookup.get(name, "(see fn_tools/develop)")],
                    key_col=0,
                )
                table_patches.append({"table": table, "new_rows": new_rows, "section": "Develop tools"})

    # --- Mode: diff only ---
    if mode == "diff":
        stale = bool(diffs)
        return {
            "target": str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path),
            "stale": stale,
            "stale_sections": diffs,
            "tables_found": len(tables),
            "tables_recognized": len([t for t in tables if _table_kind(t["headers"])]),
            "live": {
                "commands": sorted(live_commands.keys()),
                "develop_tools": [t["name"] for t in live_tools],
            },
            "advice": (
                f"{len(diffs)} section(s) stale. Call with mode='patch' to apply "
                "table patches (backup created first), or mode='append' for append-only."
            ) if stale else "Context is current — no stale sections detected.",
        }

    # --- Mode: append ---
    if mode == "append":
        if not diffs:
            return {"target": str(path), "stale": False, "action": "none", "reason": "context is current"}
        section_text = _build_append_section(diffs)
        backup = _backup_file(path)
        new_content = content.rstrip() + section_text
        path.write_text(new_content, encoding="utf-8")
        return {
            "action": "appended",
            "target": str(path),
            "backup": str(backup),
            "sections_documented": [d["section"] for d in diffs],
            "advice": "Updates section appended. Review and incorporate into the main body, then delete the section.",
        }

    # --- Mode: patch ---
    if mode == "patch":
        if not table_patches:
            return {"target": str(path), "stale": False, "action": "none", "reason": "context is current"}

        backup = _backup_file(path)
        patched_content = content
        patched_sections: list[dict[str, Any]] = []

        # Apply patches in reverse order so char offsets stay valid
        for patch in sorted(table_patches, key=lambda p: p["table"]["char_start"], reverse=True):
            table = patch["table"]
            new_rows = patch["new_rows"]
            try:
                patched_content = _apply_table_patch(patched_content, table, new_rows)
                diff = next(d for d in diffs if d["section"] == patch["section"])
                patched_sections.append({
                    "section": patch["section"],
                    "rows_added": len(diff["added"]),
                    "rows_removed": len(diff["removed"]),
                })
            except Exception as e:
                # Restore from backup if anything goes wrong
                path.write_bytes(backup.read_bytes())
                return {
                    "error": f"patch failed on {patch['section']}: {e}",
                    "restored_from_backup": str(backup),
                }

        path.write_text(patched_content, encoding="utf-8")
        return {
            "action": "patched",
            "target": str(path),
            "backup": str(backup),
            "patched": patched_sections,
            "advice": "Verify with mode='diff' — should show no stale sections. "
                      "New rows have placeholder descriptions; fill them in.",
        }

    return {"error": f"unknown mode: {mode!r}. Valid: diff, patch, append"}


# ─── Lightweight probe for overview display ───────────────────────────────────

def quick_staleness_check(targets: list[str] | None = None) -> list[str]:
    """Return a list of human-readable staleness warnings for terminal display.

    Designed to be fast and non-crashing — used in _develop_overview().
    """
    if targets is None:
        targets = ["mlxs", "llama-develop"]
    warnings: list[str] = []
    try:
        live_commands = _probe_commands()
        live_tools = _probe_develop_tools()
    except Exception:
        return []

    for target in targets:
        path = _resolve_target(target)
        if not path or not path.exists():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        tables = _parse_tables(content)
        for table in tables:
            kind = _table_kind(table["headers"])
            if kind == "commands":
                d = _diff_commands(table, live_commands)
                if d["added"] or d["removed"]:
                    parts = []
                    if d["added"]:
                        parts.append(f"+{len(d['added'])}")
                    if d["removed"]:
                        parts.append(f"-{len(d['removed'])}")
                    warnings.append(f"{path.name}: Commands ({', '.join(parts)})")
            elif kind == "develop_tools":
                d = _diff_develop_tools(table, live_tools)
                if d["added"] or d["removed"]:
                    parts = []
                    if d["added"]:
                        parts.append(f"+{len(d['added'])}")
                    if d["removed"]:
                        parts.append(f"-{len(d['removed'])}")
                    warnings.append(f"{path.name}: Develop tools ({', '.join(parts)})")
    return warnings
