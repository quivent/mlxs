"""Shannon-lens code analysis.

Information-theoretic view of source files: signal ratio, per-function entropy,
structural redundancy, minimum description length estimate, and actionable guidance
in Shannon's voice. Also surfaces proposals for future self-awareness tools.
"""

from __future__ import annotations

import ast
import math
from typing import Any

from ._shared import PROJECT_ROOT, _inside_project, _resolve_in_project

_BRANCH_NODES = (
    ast.If, ast.IfExp, ast.For, ast.While,
    ast.Try, ast.ExceptHandler, ast.With, ast.Assert,
)


def _count_source_lines(source: str) -> dict[str, int]:
    lines = source.splitlines()
    return {
        "total": len(lines),
        "blank": sum(1 for ln in lines if not ln.strip()),
        "comment": sum(1 for ln in lines if ln.strip().startswith("#")),
    }


def _count_docstring_lines(source: str) -> int:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                ds = node.body[0]
                count += getattr(ds, "end_lineno", ds.lineno) - ds.lineno + 1
    return count


def _fn_metrics(source: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    results = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        lines = getattr(node, "end_lineno", node.lineno) - node.lineno + 1
        branches = sum(1 for n in ast.walk(node) if isinstance(n, _BRANCH_NODES))
        has_ds = (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        )
        results.append({
            "name": node.name,
            "line_start": node.lineno,
            "lines": lines,
            "complexity": branches + 1,
            "has_docstring": bool(has_ds),
        })
    return results


def _detect_redundancy(metrics: list[dict]) -> list[str]:
    findings: list[str] = []
    seen: list[dict] = []
    for m in metrics:
        for prev in seen:
            if (m["name"] != prev["name"]
                    and abs(m["lines"] - prev["lines"]) <= 2
                    and m["complexity"] == prev["complexity"]):
                findings.append(
                    f"{m['name']} (L{m['line_start']}) and "
                    f"{prev['name']} (L{prev['line_start']}): "
                    f"same shape ({m['lines']} lines, complexity {m['complexity']}) — possible redundancy"
                )
                break
        seen.append(m)
    return findings


def _guidance(signal_ratio: float, metrics: list[dict], redundancy: list[str]) -> list[str]:
    out: list[str] = []
    if signal_ratio < 0.5:
        out.append(
            f"signal ratio {signal_ratio:.0%}: more than half the file is blank, "
            "comment, or docstring. Strip what names already say."
        )
    elif signal_ratio < 0.65:
        out.append(
            f"signal ratio {signal_ratio:.0%}: moderate noise. "
            "Remove comments that restate the code; keep only non-obvious WHYs."
        )
    for m in metrics:
        if m["lines"] > 50:
            out.append(
                f"{m['name']} ({m['lines']} lines): local entropy high. "
                "Factor or simplify — what is the essential structure?"
            )
        if m["complexity"] > 10:
            out.append(
                f"{m['name']} (complexity {m['complexity']}): "
                "too many branches. Find the abstraction that eliminates branching."
            )
    out.extend(redundancy[:4])
    if not out:
        out.append(
            "No obvious noise or redundancy. "
            "Look for deeper structure: could the abstraction be simpler?"
        )
    return out


def _proposals() -> dict[str, Any]:
    return {
        "proposed_tools": [
            {
                "name": "profile",
                "description": (
                    "Runtime introspection: tokens/s, MTP draft acceptance rate, "
                    "memory footprint, rollback frequency per step."
                ),
                "shannon_motivation": "You cannot approach fundamental limits without measuring them.",
            },
            {
                "name": "entropy_map",
                "description": (
                    "Codebase complexity heatmap: cyclomatic complexity per function, "
                    "LOC distribution, import depth. Reveals where entropy concentrates."
                ),
                "shannon_motivation": "Identify where information is — not just where the code is.",
            },
            {
                "name": "diff_entropy",
                "description": (
                    "Compare two git revisions. Measure information gain: did the diff "
                    "add signal (new logic) or noise (reformatting, comment churn)?"
                ),
                "shannon_motivation": "A change with low information gain is expensive to communicate and cheap to drop.",
            },
            {
                "name": "trace",
                "description": (
                    "Capture a live inference trace: tokens/step, draft acceptance per position, "
                    "rollback count, per-layer timing. Structured data for self-analysis."
                ),
                "shannon_motivation": "The model as channel: observe the actual transmission rate vs. theoretical capacity.",
            },
            {
                "name": "verify",
                "description": (
                    "Structured self-test: generate a known prompt, compare output against "
                    "expected pattern. The model observes its own output channel for noise."
                ),
                "shannon_motivation": "Error correction requires redundancy. Verification is the model's parity check.",
            },
            {
                "name": "compress",
                "description": (
                    "Suggest line-level reductions: dead code, redundant docstrings, "
                    "inlinable one-liners. Output as a unified diff."
                ),
                "shannon_motivation": "Minimum description length: the irreducible form of any correct program.",
            },
        ],
    }


def tool_shannon(path: str = ".", mode: str = "analyze") -> dict[str, Any]:
    """Shannon-lens analysis of source code.

    mode=analyze  — signal/noise, per-function entropy, redundancy, MDL estimate, guidance
    mode=propose  — proposed future tools for model self-awareness
    """
    if mode == "propose":
        return _proposals()

    if path == ".":
        pkg = PROJECT_ROOT / "src" / "mlx_mtp"
        scope: Any = pkg if pkg.exists() else PROJECT_ROOT
    else:
        scope = _resolve_in_project(path)
        if scope is None:
            return {"error": f"path outside project root: {path}"}

    if scope.is_file():
        if scope.suffix != ".py":
            return {"error": "shannon expects a .py file or directory"}
        files = [scope]
    else:
        files = sorted(f for f in scope.rglob("*.py") if "__pycache__" not in str(f))

    if not files:
        return {"error": f"no .py files found under {path}"}

    file_reports: list[dict[str, Any]] = []
    total_lines = total_signal = total_functions = 0

    for fpath in files[:20]:
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        lc = _count_source_lines(source)
        ds_lines = _count_docstring_lines(source)
        metrics = _fn_metrics(source)

        noise = lc["blank"] + lc["comment"] + ds_lines
        logic = max(0, lc["total"] - noise)
        signal_ratio = logic / max(1, lc["total"])

        complexities = [m["complexity"] for m in metrics] or [1]
        entropy_bits = sum(math.log2(c + 1) for c in complexities) / len(complexities)

        redundancy = _detect_redundancy(metrics)
        compressible = max(0, lc["total"] - noise - int(logic * 0.85))

        try:
            rel = str(fpath.relative_to(PROJECT_ROOT))
        except ValueError:
            rel = str(fpath)

        file_reports.append({
            "file": rel,
            "lines": lc,
            "docstring_lines": ds_lines,
            "signal_lines": logic,
            "signal_ratio": round(signal_ratio, 3),
            "entropy_bits_avg": round(entropy_bits, 2),
            "function_count": len(metrics),
            "functions": metrics,
            "redundancy": redundancy,
            "mdl": {
                "total": lc["total"],
                "noise": noise,
                "signal": logic,
                "estimated_compressible": compressible,
            },
            "guidance": _guidance(signal_ratio, metrics, redundancy),
        })
        total_lines += lc["total"]
        total_signal += logic
        total_functions += len(metrics)

    try:
        scope_label = str(scope.relative_to(PROJECT_ROOT))
    except ValueError:
        scope_label = str(scope)

    return {
        "scope": scope_label,
        "files_analyzed": len(file_reports),
        "truncated": len(files) > 20,
        "total_lines": total_lines,
        "overall_signal_ratio": round(total_signal / max(1, total_lines), 3),
        "total_functions": total_functions,
        "files": file_reports,
    }
