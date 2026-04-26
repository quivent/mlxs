"""mlx train observatory — synthesis-by-tooling endgame dashboard.

Reads every manifest the suite writes, every recent observation transcript,
every evaluate-mind report. Emits a single markdown lab-notebook page
that summarizes the project state at this moment in time.

Default = read-only, fast. The `--evaluate` flag triggers active probing
(loads a model, runs voice-fidelity scoring on N untested minds). The
`--full` flag does the whole roster — slow but comprehensive.

Output: stdout, or `--output PATH` to write to disk.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_TRAIN_ROOT = Path.home() / ".mlx" / "train"
_ADAPT_ROOT = Path.home() / ".mlx" / "adapters"
_MINDS_REGISTRY = Path.home() / "benchmarks" / "Work" / "brilliant_minds" / "minds"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def _human_when(ts: float | None) -> str:
    if not ts:
        return "?"
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except Exception:
        return "?"


def gather_state() -> dict:
    """Walk all manifests + transcripts; return one structured dict."""
    state: dict = {}

    # Discover available minds in the registry
    minds_known: list[str] = []
    if _MINDS_REGISTRY.exists():
        for d in sorted(_MINDS_REGISTRY.iterdir()):
            if d.is_dir() and (d / "IDENTITY.md").exists():
                minds_known.append(d.name)
    state["minds_known"] = minds_known

    # Trained adapters by kind
    state["trained"] = {}
    for kind in ("minds", "operators", "heads", "cycles", "merged"):
        d = _ADAPT_ROOT / kind
        adapters: list[dict] = []
        if d.exists():
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and not sub.name.startswith("_"):
                    sf = sub / "adapter.safetensors" if kind != "heads" else sub / "heads.safetensors"
                    if sf.exists():
                        adapters.append({
                            "name": sub.name,
                            "path": str(sf),
                            "size": sf.stat().st_size,
                            "mtime": sf.stat().st_mtime,
                        })
        state["trained"][kind] = adapters

    # Manifests
    state["manifests"] = {
        kind: _read_jsonl(_ADAPT_ROOT / kind / "_manifest.jsonl")
        for kind in ("minds", "operators", "heads")
    }

    # Recent evaluate-mind reports
    eval_dir = _TRAIN_ROOT / "evaluate"
    eval_reports: list[dict] = []
    if eval_dir.exists():
        for p in sorted(eval_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text())
                d["_path"] = str(p)
                d["_mtime"] = p.stat().st_mtime
                eval_reports.append(d)
            except Exception:
                pass
    eval_reports.sort(key=lambda r: r.get("_mtime", 0), reverse=True)
    state["eval_reports"] = eval_reports

    # Recent choir transcripts
    choir_dir = _TRAIN_ROOT / "choir"
    choirs = []
    if choir_dir.exists():
        for p in sorted(choir_dir.glob("choir_*.jsonl"))[-5:]:
            choirs.append({"path": str(p), "size": p.stat().st_size,
                          "mtime": p.stat().st_mtime})
    state["choirs"] = choirs

    # Recent shuffle transcripts
    shuf_dir = _TRAIN_ROOT / "shuffle"
    shuffles = []
    if shuf_dir.exists():
        for p in sorted(shuf_dir.glob("shuffle_*.jsonl"))[-5:]:
            shuffles.append({"path": str(p), "size": p.stat().st_size,
                            "mtime": p.stat().st_mtime})
    state["shuffles"] = shuffles

    # Recent converse transcripts
    conv_dir = _TRAIN_ROOT / "converse"
    converses = []
    if conv_dir.exists():
        for p in sorted(conv_dir.glob("converse_*.jsonl"))[-5:]:
            converses.append({"path": str(p), "size": p.stat().st_size,
                             "mtime": p.stat().st_mtime})
    state["converses"] = converses

    return state


def render_state(state: dict) -> str:
    minds_known = state["minds_known"]
    minds_trained = {a["name"] for a in state["trained"].get("minds", [])}
    n_known = len(minds_known)
    n_trained = sum(1 for m in minds_known if m in minds_trained)
    n_orphans = len([a for a in state["trained"].get("minds", []) if a["name"] not in set(minds_known)])

    lines: list[str] = []
    add = lines.append
    rule = "═" * 72
    sub = "─" * 72

    add(rule)
    add(f"  OBSERVATORY  ·  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    add(rule)
    add("")
    add(f"  Project state at this moment. Reading from:")
    add(f"    - registry: {_MINDS_REGISTRY}")
    add(f"    - adapters: {_ADAPT_ROOT}")
    add(f"    - reports:  {_TRAIN_ROOT}/(evaluate|choir|shuffle|converse)/")
    add("")
    add(sub)
    add("  ROSTER")
    add(sub)
    add("")
    add(f"  Minds known   {n_known}   (in registry; have IDENTITY.md)")
    add(f"  Minds trained {n_trained}   (in registry AND have an adapter)")
    if n_orphans:
        add(f"  Orphan adapters {n_orphans}   (have adapter, NOT in current registry)")
    add(f"  Operators trained {len(state['trained'].get('operators', []))}")
    add(f"  Cycles            {len(state['trained'].get('cycles', []))}")
    add(f"  Merged            {len(state['trained'].get('merged', []))}")
    add(f"  Heads             {len(state['trained'].get('heads', []))}")

    add("")
    add(sub)
    add("  TRAINED MINDS  (most recent first)")
    add(sub)
    minds = sorted(state["trained"].get("minds", []), key=lambda a: -a["mtime"])
    if not minds:
        add("  (none yet — `mlx train minds --all` to start)")
    else:
        # Pull last training event from the manifest if any
        manifest = state["manifests"].get("minds") or []
        last_event_for: dict[str, dict] = {}
        for ev in manifest:
            n = ev.get("name") or ""
            if n:
                if n not in last_event_for or (ev.get("ts") or 0) > (last_event_for[n].get("ts") or 0):
                    last_event_for[n] = ev
        width = max(len(a["name"]) for a in minds[:50])
        for a in minds[:50]:
            ev = last_event_for.get(a["name"], {})
            method = ev.get("method", "?")
            model = ev.get("model_alias") or ev.get("model") or "?"
            add(f"  • {a['name'].ljust(width)}  method={method}  model={model}  "
                f"trained={_human_when(a['mtime'])}")
        if len(minds) > 50:
            add(f"  … +{len(minds) - 50} more")

    add("")
    add(sub)
    add("  EVALUATE-MIND REPORTS  (latest 10, with shift)")
    add(sub)
    if not state["eval_reports"]:
        add("  (none yet — `mlx train evaluate-mind <name>` to score one)")
    else:
        for r in state["eval_reports"][:10]:
            shift = r.get("shift", 0.0)
            arrow = "▲" if shift > 0 else "▼" if shift < 0 else "─"
            add(f"  {arrow}  {r.get('name','?'):24}  shift={shift:+.4f}  "
                f"({_human_when(r.get('_mtime'))})")

    add("")
    add(sub)
    add("  RECENT TRANSCRIPTS")
    add(sub)
    for label, kind in [("choir   ", "choirs"), ("shuffle ", "shuffles"), ("converse", "converses")]:
        items = state.get(kind, [])
        if items:
            for it in items[-3:]:
                add(f"  {label}  {Path(it['path']).name}  ({_human_when(it['mtime'])})")
        else:
            add(f"  {label}  (none)")

    add("")
    add(sub)
    add("  SUGGESTED NEXT STEPS")
    add(sub)
    sugg: list[str] = []
    if n_trained == 0:
        sugg.append("  •  Train the first 5 minds:  `mlx train minds --all --limit 5 --method gradient_lora`")
    elif n_trained < 10:
        sugg.append(f"  •  Train more minds ({n_trained} so far): `mlx train minds --all --skip-existing`")
    if n_trained >= 2:
        sugg.append("  •  Compare two trained minds:  `mlx train compare <a> <b>`")
        sugg.append("  •  Cross-adapter layer diff:    `mlx train diff <a> <b>`")
    if n_trained >= 3:
        sugg.append("  •  Choir on a prompt:          `mlx train choir 'What is consciousness?'`")
        sugg.append("  •  Synthesis primitive:         `mlx train merge --mode mean <a> <b> <c>`")
    if state["eval_reports"]:
        sugg.append("  •  Re-evaluate after method tuning: `mlx train evaluate-mind <name>`")
    if not sugg:
        sugg.append("  •  Look around: `mlx train graph` and `mlx train report --latest`")
    lines.extend(sugg)

    add("")
    add(rule)
    return "\n".join(lines)


def _cmd_train_observatory(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train observatory", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--output", default=None,
                    help="Write report to PATH (default: stdout)")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    state = gather_state()
    out = render_state(state)
    if args.output:
        path = Path(args.output).expanduser()
        path.write_text(out + "\n")
        print(_green(f"observatory → {path}"), file=sys.stderr)
    else:
        print(out)
    return 0


def _print_help() -> None:
    print(_bold("mlx train observatory") + " — synthesis-by-tooling state dashboard")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train observatory                    print state to stdout")
    print("  mlx train observatory --output today.md  write to a markdown file")
    print()
    print(_dim("  read-only — does not load a model. for active probing,"))
    print(_dim("  use `mlx train evaluate-mind <name>` per-mind."))
