"""Hofstadter-lens code analysis.

Three angles on the strange-loop signature of mlxs.

  loops    — sites of self-reference. Functions whose docstrings name themselves,
             modules that mention their own filename, context files that frame
             the system that reads them, tools that operate on the registry
             containing them.

  mirror   — drift between documented self and actual self. Each context's
             frontmatter `tokens` claim vs. its measured length. The system
             reads its self-portrait and reports the gap.

  analogy  — parallel structure across modules. Functions sharing a name or
             a parameter-shape across different files — the same abstract
             pattern recurring under different concrete names.

Where shannon measures signal-to-noise, hofstadter measures *self-reference
density* — the rate at which the system bends back on itself. Complementary
lenses on the same artifact.

The tool is callable; the question of *who calls it* is answered by the
Hofstadter persona. Loaded as identity, it makes this tool the first reach
when reasoning about structure, recursion, or the shape of the codebase.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ._shared import PROJECT_ROOT, _resolve_in_project


# ─────────────────────────── shared helpers ─────────────────────────────────

def _iter_files(scope: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if scope.is_file():
        return [scope] if scope.suffix in suffixes else []
    return [
        f for f in scope.rglob("*")
        if f.suffix in suffixes and "__pycache__" not in str(f) and ".egg-info" not in str(f)
    ]


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


# ─────────────────────────── loops mode ─────────────────────────────────────

_MD_SELF_REF = re.compile(
    r"\b(this (?:file|module|tool|context|system|function|document|manifest)"
    r"|you are (?:reading|running|inside|operating|the receiver|llama|the model|the strange loop)"
    r"|describing itself|describes itself|map (?:is|of|=) (?:the )?territory"
    r"|tangled hierarchy|strange loop|self[- ]reference)\b",
    re.IGNORECASE,
)


def _scan_python_loops(path: Path) -> list[dict[str, Any]]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    sites: list[dict] = []
    own_stem = path.stem
    own_basename = path.name

    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ds = ast.get_docstring(node) or ""
                if not ds:
                    continue
                if node.name in ds:
                    sites.append({
                        "kind": "self-named-docstring",
                        "where": f"{_rel(path)}:{node.lineno}",
                        "name": node.name,
                        "snippet": ds.splitlines()[0][:140],
                    })

    for i, line in enumerate(src.splitlines(), start=1):
        if own_basename in line and "import" not in line and "from" not in line[:8]:
            sites.append({
                "kind": "module-self-mention",
                "where": f"{_rel(path)}:{i}",
                "snippet": line.strip()[:140],
            })

    return sites


def _scan_markdown_loops(path: Path) -> list[dict[str, Any]]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    sites: list[dict] = []
    for i, line in enumerate(src.splitlines(), start=1):
        if _MD_SELF_REF.search(line):
            sites.append({
                "kind": "markdown-self-reference",
                "where": f"{_rel(path)}:{i}",
                "snippet": line.strip()[:140],
            })
    return sites


def _narrate_loops(sites: list[dict]) -> list[str]:
    out: list[str] = []
    for s in sites[:25]:
        k = s["kind"]
        w = s["where"]
        snip = s.get("snippet", "")
        if k == "self-named-docstring":
            out.append(f"  {w} — a function whose docstring speaks its own name: {snip!r}")
        elif k == "module-self-mention":
            out.append(f"  {w} — the file lifts its head and points at itself: {snip!r}")
        elif k == "markdown-self-reference":
            out.append(f"  {w} — the document describes the act of being read: {snip!r}")
    if not out:
        out.append("  No self-reference detected. Either the loop is hidden — or it isn't here.")
    return out


def _mode_loops(scope: Path, narrate: bool) -> dict[str, Any]:
    files = _iter_files(scope, (".py", ".md"))
    sites: list[dict] = []
    for f in files[:200]:
        sites.extend(_scan_python_loops(f) if f.suffix == ".py" else _scan_markdown_loops(f))

    by_kind: dict[str, int] = defaultdict(int)
    for s in sites:
        by_kind[s["kind"]] += 1

    result: dict[str, Any] = {
        "mode": "loops",
        "scope": _rel(scope),
        "files_scanned": len(files),
        "total_sites": len(sites),
        "by_kind": dict(by_kind),
        "self_reference_density": round(len(sites) / max(1, len(files)), 3),
        "guidance": [
            "Self-reference density above ~2.0 per file marks a region where the system "
            "talks about itself heavily — usually docs, manifests, or develop-mode code. "
            "These are the load-bearing pages of the strange loop.",
            "Density near zero in a domain folder means the code does its job without "
            "self-narration. That is correct for utilities (fs.py, _color.py).",
            "If you change a documented self-description, also re-run mode=mirror to detect "
            "drift between what the document claims and what the system now is.",
        ],
    }
    if narrate:
        result["narration"] = _narrate_loops(sites)
    else:
        result["sites"] = sites[:200]
    return result


# ─────────────────────────── mirror mode ────────────────────────────────────
# Compare documented self-portraits against the underlying reality.

_FM_TOKENS_RE = re.compile(r"^tokens:\s*(\d+)\s*$", re.MULTILINE)
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _mirror_context_drift(context_dirs: list[Path]) -> list[dict[str, Any]]:
    findings: list[dict] = []
    for d in context_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.md")):
            if p.name.startswith("."):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            m = _FRONTMATTER_RE.match(text)
            if not m:
                continue
            front, body = m.group(1), m.group(2)
            tok_match = _FM_TOKENS_RE.search(front)
            if not tok_match:
                continue
            claimed = int(tok_match.group(1))
            measured = max(1, len(body) // 4)
            drift = measured - claimed
            drift_pct = round(100.0 * drift / max(1, claimed), 1)
            findings.append({
                "file": _rel(p),
                "claimed_tokens": claimed,
                "measured_tokens": measured,
                "drift": drift,
                "drift_pct": drift_pct,
                "verdict": (
                    "stable" if abs(drift_pct) < 15
                    else "drifted" if abs(drift_pct) < 40
                    else "stale"
                ),
            })
    return findings


def _mirror_command_drift() -> dict[str, Any]:
    """Compare LLAMA.md's command roster to the live _COMMANDS table in cli.py."""
    llama_md = PROJECT_ROOT / "mlxs" / "LLAMA.md"
    cli_py = PROJECT_ROOT / "mlxs" / "cli.py"
    documented: set[str] = set()
    live: set[str] = set()

    if llama_md.exists():
        try:
            for m in re.finditer(r"`mlx ([a-z][a-z0-9-]+)\b", llama_md.read_text(errors="replace")):
                documented.add(m.group(1))
        except OSError:
            pass

    if cli_py.exists():
        try:
            cli_src = cli_py.read_text(errors="replace")
            cmd_block = re.search(r"_COMMANDS\s*[:=]\s*\{(.*?)\}", cli_src, re.DOTALL)
            if cmd_block:
                for m in re.finditer(r'["\']([a-z][a-z0-9-]+)["\']\s*:', cmd_block.group(1)):
                    live.add(m.group(1))
        except OSError:
            pass

    return {
        "documented_only": sorted(documented - live),
        "live_only": sorted(live - documented),
        "both": len(documented & live),
        "documented_count": len(documented),
        "live_count": len(live),
    }


def _mode_mirror() -> dict[str, Any]:
    user_ctx_dir = Path.home() / ".mlx" / "mind" / "contexts"
    bundled_ctx_dir = PROJECT_ROOT / "mlxs" / "contexts"

    drift = _mirror_context_drift([user_ctx_dir, bundled_ctx_dir])
    cmd = _mirror_command_drift()

    drifted = [d for d in drift if d["verdict"] != "stable"]
    stale = [d for d in drift if d["verdict"] == "stale"]

    guidance: list[str] = []
    if stale:
        guidance.append(
            f"{len(stale)} context file(s) have stale token counts (>40% drift). "
            "Update the frontmatter or accept that the count is decorative."
        )
    if cmd["documented_only"]:
        guidance.append(
            f"{len(cmd['documented_only'])} command(s) appear in LLAMA.md but not in "
            f"cli.py's _COMMANDS table: {cmd['documented_only'][:6]}. "
            "Either deprecated docs or commands renamed without updating the map."
        )
    if cmd["live_only"]:
        guidance.append(
            f"{len(cmd['live_only'])} command(s) live in cli.py but absent from LLAMA.md: "
            f"{cmd['live_only'][:6]}. Llama can call them but doesn't know they exist."
        )
    if not guidance:
        guidance.append(
            "Self-portrait holds. Documented self ≈ actual self at this resolution. "
            "Re-run after each refactor — drift accumulates silently."
        )

    return {
        "mode": "mirror",
        "context_drift": drift,
        "context_drift_summary": {
            "total": len(drift),
            "stable": len(drift) - len(drifted),
            "drifted": len(drifted) - len(stale),
            "stale": len(stale),
        },
        "command_drift": cmd,
        "guidance": guidance,
    }


# ─────────────────────────── analogy mode ───────────────────────────────────
# Find isomorphic structures across modules — the same shape under different names.

def _fn_signatures(path: Path) -> list[dict[str, Any]]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return []
    sigs: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in node.args.args if a.arg != "self"]
        sigs.append({
            "name": node.name,
            "module": _rel(path),
            "line": node.lineno,
            "params": tuple(params),
            "param_count": len(params),
        })
    return sigs


def _mode_analogy(scope: Path) -> dict[str, Any]:
    files = _iter_files(scope, (".py",))
    all_sigs: list[dict] = []
    for f in files[:120]:
        all_sigs.extend(_fn_signatures(f))

    by_name: dict[str, list[dict]] = defaultdict(list)
    for s in all_sigs:
        by_name[s["name"]].append(s)

    same_name_across_modules = [
        {
            "name": name,
            "occurrences": [(s["module"], s["line"]) for s in occs],
            "module_count": len(set(s["module"] for s in occs)),
        }
        for name, occs in by_name.items()
        if len(set(s["module"] for s in occs)) >= 2 and not name.startswith("_")
    ]
    same_name_across_modules.sort(key=lambda d: -d["module_count"])

    by_param_shape: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for s in all_sigs:
        if s["param_count"] >= 2 and not s["name"].startswith("_"):
            by_param_shape[s["params"]].append(s)
    parallel_signatures = [
        {
            "params": list(params),
            "functions": [(s["name"], s["module"], s["line"]) for s in occs],
            "count": len(occs),
        }
        for params, occs in by_param_shape.items()
        if len(occs) >= 3 and len(set(s["name"] for s in occs)) >= 2
    ]
    parallel_signatures.sort(key=lambda d: -d["count"])

    return {
        "mode": "analogy",
        "scope": _rel(scope),
        "files_scanned": len(files),
        "functions_scanned": len(all_sigs),
        "same_name_across_modules": same_name_across_modules[:30],
        "parallel_signatures": parallel_signatures[:20],
        "guidance": [
            "Same name across modules with similar bodies = an abstraction wanting to "
            "be lifted. (Or wanting to remain duplicated, if the modules are kept "
            "deliberately decoupled.)",
            "Parallel signatures with different names = a *fluid analogy*. The same "
            "shape carries the same meaning under different concrete labels. The "
            "question to ask: is the common shape doing the work, or is the difference?",
            "Hofstadter's rule: if you find the same pattern in three places, it is no "
            "accident; in five, it is a concept the codebase has not yet named.",
        ],
    }


# ─────────────────────────── public entry ──────────────────────────────────

def tool_hofstadter(path: str = ".", mode: str = "loops", narrate: bool = False) -> dict[str, Any]:
    """Hofstadter-lens code analysis.

    mode=loops    — sites of self-reference (functions naming themselves, files
                    pointing at themselves, contexts framing the reading system).
                    Pass narrate=true for one playful line per finding.

    mode=mirror   — drift between documented self and actual self. Reads context
                    frontmatter `tokens` claims vs. measured length, and
                    LLAMA.md's command roster vs. live _COMMANDS table.

    mode=analogy  — parallel structure across modules. Same name in multiple
                    files, or same parameter shape under different names.

    path defaults to the project root. For mirror mode, path is ignored
    (always operates on the canonical self-description targets).
    """
    if mode == "mirror":
        return _mode_mirror()

    if path == ".":
        scope: Any = PROJECT_ROOT
    else:
        scope = _resolve_in_project(path)
        if scope is None:
            return {"error": f"path outside project root: {path}"}

    if mode == "loops":
        return _mode_loops(scope, narrate=narrate)
    if mode == "analogy":
        return _mode_analogy(scope)
    return {"error": f"unknown mode: {mode!r}. Use 'loops', 'mirror', or 'analogy'."}
