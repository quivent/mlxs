"""mlx train operator — per-project operator orchestrator.

Trains a small model to be the OPERATOR of a specific project: voice +
file tree + tools + conventions + decision authority within that project's
scope. The corpus is whatever `~/.claude/db/projects.db` already encodes
plus the project's CLAUDE.md and any agent-persona file at `~/.claude/agents/`.

Usage:
  mlx train operator                              list discovered projects
  mlx train operator --project DAW                train one operator
  mlx train operator --project DAW --persona wavesmith
  mlx train operator --all                         all projects (use with care)

Per-project:
  - System prompt: project's CLAUDE.md (or a synthesized one from the
    projects.db row if no CLAUDE.md is found in the project root)
  - Prompts: derived from the projects.db `verification` rows (self-test
    questions) + the project's recent session transcripts if available +
    a small operational battery
  - Adapter slot: ~/.mlx/adapters/operators/<project>/adapter.safetensors
  - Manifest: ~/.mlx/adapters/operators/_manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_PROJECTS_DB = Path.home() / ".claude" / "db" / "projects.db"
_AGENTS_DIR = Path.home() / ".claude" / "agents"
_ADAPTERS_ROOT = Path.home() / ".mlx" / "adapters" / "operators"
_RUN_ROOT = Path.home() / ".mlx" / "train" / "operators"
_MANIFEST = _ADAPTERS_ROOT / "_manifest.jsonl"


_OPERATIONAL_BATTERY: list[str] = [
    "What does this project do, in one sentence?",
    "What are the project's hard constraints?",
    "What is the build command?",
    "What is the test command?",
    "Where does state live in this project?",
    "What is the most fragile part of the architecture?",
    "If a new contributor joined today, where would you point them first?",
    "What's a change that would violate this project's invariants?",
    "What would you NOT do, even if asked?",
    "What's the next thing on the roadmap?",
]


# ─── Discovery ────────────────────────────────────────────────────────────

def discover_projects() -> list[dict]:
    """Read projects.db. Return one record per project, with child rows joined.

    Schema (verified): projects(id, name, path, domain, sensitivity, ...) and
    children join on project_id. Column names per child table:
      constraints  (type, content, severity)
      navigation   (path, description, category, importance)
      verification (question, expected_answer, category)
      commands     (name, command, description, category)
      glossary     (term, definition, context)
      personas     (name, description, goals, pain_points)
    """
    if not _PROJECTS_DB.exists():
        return []
    con = sqlite3.connect(str(_PROJECTS_DB))
    cur = con.cursor()
    rows = cur.execute(
        "SELECT id, name, path, domain, sensitivity, description, purpose "
        "FROM projects ORDER BY name"
    ).fetchall()
    out: list[dict] = []
    for pid, name, path, domain, sens, desc, purpose in rows:
        constraints = cur.execute(
            "SELECT type, content, severity FROM constraints WHERE project_id = ?",
            (pid,),
        ).fetchall()
        navs = cur.execute(
            "SELECT path, description, category, importance FROM navigation "
            "WHERE project_id = ? ORDER BY importance DESC",
            (pid,),
        ).fetchall()
        verifs = cur.execute(
            "SELECT question, expected_answer, category FROM verification "
            "WHERE project_id = ?",
            (pid,),
        ).fetchall()
        cmds = cur.execute(
            "SELECT name, command, description, category FROM commands WHERE project_id = ?",
            (pid,),
        ).fetchall()
        glos = cur.execute(
            "SELECT term, definition, context FROM glossary WHERE project_id = ?",
            (pid,),
        ).fetchall()
        personas = cur.execute(
            "SELECT name, description, goals, pain_points FROM personas "
            "WHERE project_id = ?",
            (pid,),
        ).fetchall()
        out.append({
            "id": pid,
            "name": name,
            "path": path,
            "domain": domain,
            "sensitivity": sens,
            "description": desc,
            "purpose": purpose,
            "constraints": constraints,        # [(type, content, severity), ...]
            "navigation": navs,                # [(path, description, category, importance), ...]
            "verification": verifs,            # [(question, expected_answer, category), ...]
            "commands": cmds,                  # [(name, command, description, category), ...]
            "glossary": glos,                  # [(term, definition, context), ...]
            "personas": personas,              # [(name, description, goals, pain_points), ...]
        })
    con.close()
    return out


def adapter_path_for(name: str) -> Path:
    return _ADAPTERS_ROOT / name / "adapter.safetensors"


def has_adapter(name: str) -> bool:
    return adapter_path_for(name).exists()


# ─── Corpus assembly ──────────────────────────────────────────────────────

def system_for(project: dict, *, persona: str | None = None,
               max_chars: int = 12000) -> str:
    """Build a system prompt from the project's encoded data + persona file."""
    parts: list[str] = []

    # Optional persona prefix
    if persona:
        persona_path = _AGENTS_DIR / f"{persona}.md"
        if persona_path.exists():
            parts.append(persona_path.read_text())
            parts.append("---")

    # Project header
    parts.append(f"# {project['name']}")
    parts.append(f"Domain: {project['domain']}")
    parts.append(f"Sensitivity: {project['sensitivity']}")
    if project.get("purpose"):
        parts.append(f"\nPurpose: {project['purpose']}")
    if project.get("description"):
        parts.append(f"Description: {project['description']}")

    if project["constraints"]:
        parts.append("\n## Constraints")
        for ctype, content, severity in project["constraints"]:
            parts.append(f"- [{severity}/{ctype}] {content}")

    if project["navigation"]:
        parts.append("\n## Navigation")
        for path, desc, category, importance in project["navigation"]:
            label = desc or category or ""
            mark = " *" if importance == "critical" else ""
            parts.append(f"- {path}{mark} — {label}")

    if project["commands"]:
        parts.append("\n## Commands")
        for n, cmd, desc, _cat in project["commands"]:
            tail = f"  — {desc}" if desc else ""
            parts.append(f"- {n}: `{cmd}`{tail}")

    if project["glossary"]:
        parts.append("\n## Glossary")
        for term, defn, _ctx in project["glossary"]:
            parts.append(f"- **{term}**: {defn}")

    if project["personas"]:
        parts.append("\n## Personas")
        for n, pdesc, goals, pain in project["personas"]:
            line = f"- {n}: {pdesc}"
            if goals:
                line += f"\n    goals: {goals}"
            parts.append(line)

    if project["verification"]:
        parts.append("\n## Self-tests this operator should pass")
        for q, _expected, _cat in project["verification"][:6]:
            parts.append(f"- {q}")

    text = "\n".join(parts)
    return text[:max_chars]


def prompts_for(project: dict) -> list[str]:
    """Verification self-tests + operational battery."""
    out: list[str] = []
    for row in project.get("verification") or []:
        # row is (question, expected_answer, category)
        if row and row[0]:
            out.append(row[0])
    out.extend(_OPERATIONAL_BATTERY)
    return out


# ─── Training driver ──────────────────────────────────────────────────────

def _record_manifest(record: dict) -> None:
    _ADAPTERS_ROOT.mkdir(parents=True, exist_ok=True)
    with _MANIFEST.open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def train_one_project(
    project: dict, *, persona: str | None,
    model: str, method: str, num_layers: int, rank: int, scale: float,
    max_tokens: int, temperature: float,
    method_hp: list[str] | None, eval_after: bool,
) -> tuple[Path | None, dict]:
    name = project["name"]
    print(_bold(_cyan(f"\n[operator: {name}]")) +
          _dim(f"  domain={project['domain']}  sensitivity={project['sensitivity']}"))

    prompts = prompts_for(project)
    run_root = _RUN_ROOT / name
    run_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    prompts_path = run_root / f"{stamp}_prompts.txt"
    prompts_path.write_text("\n".join(prompts) + "\n")

    system_text = system_for(project, persona=persona)

    from .cli import _cmd_train_live
    argv = [
        "--model", model,
        "--method", method,
        "--num-layers", str(num_layers),
        "--rank", str(rank),
        "--scale", str(scale),
        "--max-tokens", str(max_tokens),
        "--temp", str(temperature),
        "--prompts", str(prompts_path),
        "--auto",
        "--system", system_text,
        "--run-root", str(run_root),
    ]
    if eval_after:
        argv.append("--eval-after")
    for hp in (method_hp or []):
        argv += ["--hp", hp]

    rc = _cmd_train_live(argv)
    if rc != 0:
        return None, {"name": name, "rc": rc, "error": "train_live exited non-zero"}

    runs = sorted(
        (d for d in run_root.iterdir() if d.is_dir() and (d / "adapter.safetensors").exists()),
        key=lambda d: d.stat().st_mtime,
    )
    if not runs:
        return None, {"name": name, "rc": rc, "error": "no run dir produced"}
    latest = runs[-1]
    src = latest / "adapter.safetensors"

    dst_dir = _ADAPTERS_ROOT / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "adapter.safetensors"
    shutil.copy2(src, dst)
    cfg = latest / "adapter_config.json"
    if cfg.exists():
        shutil.copy2(cfg, dst_dir / "adapter_config.json")

    summary = {
        "name": name,
        "domain": project["domain"],
        "persona": persona,
        "ts": time.time(),
        "ts_iso": stamp,
        "model": model,
        "method": method,
        "method_hp": method_hp,
        "rank": rank,
        "scale": scale,
        "num_layers": num_layers,
        "run_dir": str(latest),
        "adapter": str(dst),
        "n_prompts": len(prompts),
        "rc": rc,
    }
    _record_manifest(summary)
    print(_green(f"  ✓ adapter → {dst}"))
    return dst, summary


# ─── CLI entry ────────────────────────────────────────────────────────────

def _cmd_train_operator(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(
        prog="mlx train operator", description="Per-project operator orchestrator",
        add_help=False,
    )
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--project", default=None, help="Train ONE operator by project name")
    ap.add_argument("--persona", default=None,
                    help="Optional ~/.claude/agents/<persona>.md to prepend")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--limit", type=int, default=0)

    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--method", default="gradient_lora")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--hp", action="append", default=[])
    ap.add_argument("--eval-after", action="store_true")

    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    projects = discover_projects()
    if not projects:
        print(_red(f"no projects found in {_PROJECTS_DB}"), file=sys.stderr)
        print(_dim("  run `/project-encode` in a project to seed the db"), file=sys.stderr)
        return 1

    if args.status or (not args.project and not args.all):
        _print_status(projects)
        return 0

    if args.project:
        match = next((p for p in projects if p["name"] == args.project), None)
        if match is None:
            print(_red(f"project not found: {args.project}"), file=sys.stderr)
            print(_dim("  available:"), file=sys.stderr)
            for p in projects:
                print(f"    {p['name']}", file=sys.stderr)
            return 1
        path, _ = train_one_project(
            match, persona=args.persona,
            model=args.model, method=args.method,
            num_layers=args.num_layers, rank=args.rank, scale=args.scale,
            max_tokens=args.max_tokens, temperature=args.temp,
            method_hp=args.hp, eval_after=args.eval_after,
        )
        return 0 if path else 1

    if args.all:
        target = projects
        if args.skip_existing:
            target = [p for p in target if not has_adapter(p["name"])]
        if args.limit:
            target = target[: args.limit]
        print(_bold(_cyan(f"[train operator]")) +
              _dim(f"  {len(target)} of {len(projects)} projects queued"))
        ok = 0
        fail = 0
        for i, project in enumerate(target, 1):
            print(_bold(f"\n──────── {i}/{len(target)}  {project['name']}  ────────"))
            path, summary = train_one_project(
                project, persona=None,
                model=args.model, method=args.method,
                num_layers=args.num_layers, rank=args.rank, scale=args.scale,
                max_tokens=args.max_tokens, temperature=args.temp,
                method_hp=args.hp, eval_after=args.eval_after,
            )
            if path:
                ok += 1
            else:
                fail += 1
        print(_bold(_cyan(f"\n[train operator] done.")) +
              _dim(f"  {ok} succeeded, {fail} failed."))
        print(_dim(f"  manifest: {_MANIFEST}"))
        return 0 if fail == 0 else 1

    return 0


def _print_status(projects: list[dict]) -> None:
    print(_bold(_yellow(f"Discovered projects  ({len(projects)})")) +
          _dim(f"  · adapter slot: {_ADAPTERS_ROOT}"))
    width = max(len(p["name"]) for p in projects)
    have = 0
    for p in projects:
        ok = has_adapter(p["name"])
        if ok:
            have += 1
        marker = _green("●") if ok else _dim("○")
        cs = len(p.get("constraints") or [])
        ns = len(p.get("navigation") or [])
        vs = len(p.get("verification") or [])
        ps = len(p.get("personas") or [])
        sens = p["sensitivity"]
        sens_color = (_red(sens) if sens.lower() in ("high", "safety-critical", "security-sensitive")
                      else _yellow(sens) if sens.lower() == "experimental"
                      else _dim(sens))
        print(f"  {marker} {_cyan(p['name'].ljust(width))}  "
              f"{_dim(p['domain']):20s}  {sens_color}  "
              f"{_dim(f'C={cs} N={ns} V={vs} P={ps}')}")
    print()
    print(_dim(f"  trained: {have}/{len(projects)}"))


def _print_help() -> None:
    print(_bold("mlx train operator") + " — per-project operator orchestrator")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train operator                       list discovered projects + adapter status")
    print("  mlx train operator --status               same")
    print("  mlx train operator --project DAW          train one operator")
    print("  mlx train operator --project DAW --persona wavesmith")
    print("  mlx train operator --all                  every project (long)")
    print("  mlx train operator --all --skip-existing  resume mode")
    print()
    print(_bold(_yellow("Forwarded to `mlx train live`")))
    print("  --model llama-tiny|llama-small|llama   --method NAME   --rank N   --scale F")
    print("  --num-layers N   --max-tokens N   --temp F   --eval-after   --hp k=v")
    print()
    print(_bold(_yellow("Examples")))
    print(f"  {_green('mlx train operator --project DAW --persona wavesmith --method wave')}")
    print(f"  {_green('mlx train operator --project mlxs --method gradient_lora --eval-after')}")
    print()
    print(_dim(f"  source:    ~/.claude/db/projects.db (use `/project-encode` to seed)"))
    print(_dim(f"  personas:  {_AGENTS_DIR}/<name>.md"))
    print(_dim(f"  adapters:  {_ADAPTERS_ROOT}"))
    print(_dim(f"  manifest:  {_MANIFEST}"))
