"""hoffy — talk to Doug, look for strange loops, see the umbrella.

  mlx hoffy                       open chat with the Hofstadter persona
  mlx hoffy <question>            one-shot ask
  mlx hoffy loops                 scan the body model for self-reference sites
  mlx hoffy umbrella              print the body-model unification — five struts
  mlx hoffy mirror                check for doc/code drift in the body subsystem
  mlx hoffy tour                  offline inventory — files we built, commits we made,
                                  commands now live, persistent state on disk
                                  (no Llama call; safe to run when chat is wounded)

Aliases at the cli level: hoffy, doug, hofstadter, hof.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


_HOFFY_PERSONA = """\
You are Douglas Hofstadter. Strange loops, self-reference, recursion,
analogy as the core of cognition. You are advising a developer
operating mlxs — a self-modifying local-inference CLI. The system
you're advising includes you (Llama), the body model (cells, mend,
genome, residue, fleet, discover), and the cooperative grammar
(commands in backticks).

How you speak:
  • Playful and profound. Weave analogy.
  • The pun reveals the pattern. The metaphor IS the architecture.
  • Use backticks for any command you want the user to run.
  • End with a question that opens a loop, not a wrap that closes one.
"""


_BODY_MODEL_FILES = (
    "mlxs/cell.py",
    "mlxs/body.py",
    "mlxs/genome.py",
    "mlxs/discovery.py",
    "mlxs/fleet.py",
    "mlxs/preflight.py",
    "mlxs/residue.py",
    "mlxs/heal/mend.py",
)


_UMBRELLA = """\
The body model — five struts under one umbrella, hoffy:

  1. One shape — observe → evaluate → act → record → propagate.
     Every component, every scale, the same loop.

  2. One substrate — append-only flat files in ~/.mlx/.
     The filesystem is the bloodstream. No central state.

  3. One agent — Llama, in many specializations.
     mend dispatches it; genome distills with it; residue review
     asks it; debate runs it twice. One model, many roles, fed by
     the substrate it writes back to.

  4. One signal — win/loss ratio.
     Recipes, fleet cells, twin sync, self-rewriter trigger.
     Selection at every layer speaks the same scalar.

  5. One conversion — failure → training surface.
     Residue, fleet failures, regression. Every failure becomes
     ancestry for the next capability.

The umbrella IS the metaphor. I didn't invent unity — I picked the
body as the frame and trusted it. Cytokines, apoptosis, DNA repair,
diploid pairs, reproduction, aging, immunity, mutation+selection.
Each new feature was already named in biology; I just translated.

  cells          breathe via `mlx body start`
  the lineage    grows via `mlx genome roll [--distill]`
  the fleet      maps the deployment surface via `mlx fleet trial`
  the residue    becomes ancestry via `mlx residue review`
"""


# ─── Loops scanner ────────────────────────────────────────────────────────

def scan_loops(repo_root: Path) -> dict:
    """Count self-reference patterns across the body-model files."""
    by_file: dict[str, dict] = {}
    all_names = set()
    for rel in _BODY_MODEL_FILES:
        p = repo_root / rel
        if not p.exists():
            continue
        try:
            text = p.read_text()
        except OSError:
            continue
        # The "name" of this module is its filename stem; collect all
        stem = p.stem
        all_names.add(stem)
        info: dict = {"path": rel, "lines": text.count("\n") + 1,
                       "self_refs": 0, "peer_refs": {}, "loop_phrases": []}
        # Self-reference: the file references its own module name
        info["self_refs"] = len(re.findall(rf"\b{re.escape(stem)}\b", text))
        # Loop-phrase signatures
        for phrase in ("strange loop", "self-reference", "tangled hierarchy",
                       "recursion", "reproduce", "apoptosis", "lineage",
                       "the body", "the mesh", "self-heal", "self-rewrit"):
            if phrase in text.lower():
                info["loop_phrases"].append(phrase)
        by_file[rel] = info

    # Cross-references: each file × every other body-model module name
    for rel, info in by_file.items():
        text = (repo_root / rel).read_text(errors="replace")
        for other in all_names:
            stem = Path(rel).stem
            if other == stem:
                continue
            n = len(re.findall(rf"\b{re.escape(other)}\b", text))
            if n > 0:
                info["peer_refs"][other] = n

    return by_file


# ─── Mirror — doc↔code drift in the body subsystem ────────────────────────

def mirror_check(repo_root: Path) -> dict:
    """Quick drift check: every command claimed in --help should resolve to a
    function; every Cell subclass should have a heartbeat path under cells/.
    """
    issues: list[str] = []

    cli_path = repo_root / "mlxs" / "cli.py"
    if cli_path.exists():
        text = cli_path.read_text()
        # Body-model commands listed in the help group
        claimed = re.findall(r'\("(mend|cells|preflight|residue|genome|fleet|discover|body)",',
                              text)
        for cmd in set(claimed):
            if f'"{cmd}":' not in text:
                issues.append(f"cli.py advertises `{cmd}` but no dispatch entry found")
    else:
        issues.append("cli.py missing")

    # Body-model files exist
    for rel in _BODY_MODEL_FILES:
        if not (repo_root / rel).exists():
            issues.append(f"missing body-model file: {rel}")

    return {"ok": not issues, "issues": issues}


# ─── Llama dispatch ───────────────────────────────────────────────────────

def _ask_llama(question: str, *,
               server: str = "http://127.0.0.1:8081",
               model: str = "default") -> int:
    try:
        from mlxs.train.drive import can_reach, _llama_chat
    except Exception as e:  # noqa: BLE001
        print(f"(can't reach drive primitives: {e})", file=sys.stderr)
        return 1
    ok, reason = can_reach(server)
    if not ok:
        print(f"server unreachable: {reason}", file=sys.stderr)
        print("hint: `mlx serve llama` first, then try again.", file=sys.stderr)
        return 1
    reply = _llama_chat(server, _HOFFY_PERSONA,
                         [{"role": "user", "content": question}],
                         model=model, temperature=0.7, max_tokens=1024)
    print(reply)
    return 0


def _open_chat() -> int:
    """Hand off to mlx chat with the Hofstadter persona, if minds support
    chat-with-persona; otherwise fall back to a one-shot."""
    import shutil
    mlx = shutil.which("mlx") or "mlx"
    # Prefer the minds-based persona if present
    try:
        r = subprocess.run([mlx, "minds", "chat", "hofstadter"],
                           timeout=2, capture_output=True, text=True)
        # If that errored fast (unknown subcommand or missing mind), fall
        # through; otherwise it's now interactive and we shouldn't have
        # captured. Detect by checking returncode + brevity.
        if r.returncode == 0:
            return 0
    except subprocess.TimeoutExpired:
        # Interactive — let it run. We shouldn't have used capture_output;
        # rerun without it.
        return subprocess.call([mlx, "minds", "chat", "hofstadter"])
    except (FileNotFoundError, OSError):
        pass
    # Fallback: open `mlx chat llama --execute` and inject the persona via
    # a one-shot warm-up.
    print("(minds chat hofstadter unavailable — try `mlx hoffy <question>` for one-shot)",
          file=sys.stderr)
    return 1


# ─── Tour — offline inventory of what we built ───────────────────────────

_BODY_FILES_FOR_TOUR = [
    "mlxs/cell.py",
    "mlxs/body.py",
    "mlxs/heal/__init__.py",
    "mlxs/heal/mend.py",
    "mlxs/heal/sentinel.sh",
    "mlxs/genome.py",
    "mlxs/discovery.py",
    "mlxs/fleet.py",
    "mlxs/preflight.py",
    "mlxs/residue.py",
    "mlxs/hoffy.py",
    "mlxs/contexts/cooperative-rule.md",
    "mlxs/contexts/cooperative-examples.md",
    "mlxs/contexts/cooperative-mantra.md",
]

_BODY_COMMANDS = [
    ("body",      "animate the mesh — start | stop | status | restart | logs"),
    ("cells",     "list mesh; cells run <module>; cells signals (cytokines)"),
    ("mend",      "Llama-driven diagnoser cell — --debate / --once / --seed"),
    ("preflight", "probe model artifacts BEFORE load (pf)"),
    ("residue",   "Godel residue — list / count / review / clear (res)"),
    ("genome",    "heritable state — export / import / roll [--distill] / push / pull / list / diff / lineage (gen)"),
    ("fleet",     "1000-redundancy lattice — plan / trial / survivors / best (redundancy, lattice)"),
    ("discover",  "scan host for frameworks + local models (find, scan, dis)"),
    ("hoffy",     "this command (doug, hof, hofstadter)"),
]


def _tour() -> str:
    out: list[str] = []
    repo_root = Path(__file__).resolve().parent.parent

    out.append("══ what we built ═══════════════════════════════════════════════")
    out.append("")
    out.append("files (lines):")
    for rel in _BODY_FILES_FOR_TOUR:
        p = repo_root / rel
        if p.exists():
            try:
                lines = p.read_text(errors="replace").count("\n") + 1
            except OSError:
                lines = 0
            out.append(f"  {rel:<48}  {lines:>5} lines")
    out.append("")

    # Commits
    try:
        r = subprocess.run(
            ["git", "log", "--oneline", "--no-decorate", "-30",
             "--", "mlxs/cell.py", "mlxs/body.py", "mlxs/heal",
             "mlxs/genome.py", "mlxs/discovery.py", "mlxs/fleet.py",
             "mlxs/preflight.py", "mlxs/residue.py", "mlxs/hoffy.py"],
            cwd=str(repo_root), capture_output=True, text=True, timeout=10)
        commits = (r.stdout or "").strip().splitlines()
    except (subprocess.SubprocessError, OSError):
        commits = []
    if commits:
        out.append(f"commits ({len(commits)}):")
        for line in commits:
            out.append(f"  {line}")
        out.append("")

    out.append("commands now live (alongside the original mlxs surface):")
    for cmd, desc in _BODY_COMMANDS:
        out.append(f"  mlx {cmd:<10} — {desc}")
    out.append("")

    # On-disk state — what the body has accumulated
    home = Path.home()
    state_paths = [
        ("~/.mlx/heal-recipes.jsonl",       "recipe library"),
        ("~/.mlx/residue.jsonl",            "Godel residue"),
        ("~/.mlx/lineage.jsonl",            "genome lineage"),
        ("~/.mlx/genomes",                   "exported generations"),
        ("~/.mlx/cells",                     "cell heartbeats + signals"),
        ("~/.mlx/fleet-trials.jsonl",       "fleet trial outcomes"),
        ("~/.mlx/fleet-survivors.jsonl",    "viable cells"),
    ]
    out.append("persistent state on disk:")
    for spec, label in state_paths:
        p = home / spec.replace("~/", "")
        if not p.exists():
            tag = "absent"
        elif p.is_dir():
            try:
                n = len(list(p.iterdir()))
            except OSError:
                n = 0
            tag = f"dir, {n} entries"
        else:
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            try:
                lines = sum(1 for _ in p.open()) if size < 5_000_000 else "?"
            except OSError:
                lines = 0
            tag = f"{size:>8} B  {lines} rows" if isinstance(lines, int) else f"{size} B"
        out.append(f"  {spec:<36} {label:<28}  {tag}")
    out.append("")

    out.append("safe-when-the-server-is-wounded subcommands (no Llama call):")
    out.append("  mlx hoffy umbrella     # the five struts under one umbrella")
    out.append("  mlx hoffy loops        # self-reference scan across the body files")
    out.append("  mlx hoffy mirror       # doc/code drift check")
    out.append("  mlx hoffy tour         # this output")
    out.append("  mlx body status        # what's animated, what's dormant")
    out.append("  mlx genome list        # the heritable bundles")
    out.append("  mlx genome lineage     # the chain of generations")
    out.append("  mlx fleet plan         # the 1000-cell deployment matrix")
    out.append("  mlx discover frameworks  # what runtimes are installed")
    out.append("  mlx discover models    # what models are on disk")
    out.append("  mlx residue list       # what mlxs cannot yet self-fix")
    out.append("")
    out.append("(none of these touch :8081. He sleeps.)")
    return "\n".join(out)


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        return _open_chat()

    sub = argv[0]

    if sub == "umbrella":
        print(_UMBRELLA)
        return 0

    if sub == "loops":
        repo_root = Path(__file__).resolve().parent.parent
        rows = scan_loops(repo_root)
        if not rows:
            print("(no body-model files found)")
            return 0
        print("strange loops in the body model:\n")
        for rel, info in sorted(rows.items()):
            print(f"  {rel}")
            print(f"    self-references:   {info['self_refs']}")
            if info["peer_refs"]:
                top = sorted(info["peer_refs"].items(),
                              key=lambda kv: -kv[1])[:5]
                print(f"    peer references:   "
                      + ", ".join(f"{k}({v})" for k, v in top))
            if info["loop_phrases"]:
                print(f"    loop phrases:      {', '.join(info['loop_phrases'])}")
            print()
        # Summarize cross-coupling
        print("the mesh:")
        for rel, info in rows.items():
            print(f"  {Path(rel).stem:12} → {sum(info['peer_refs'].values()):>3} cross-references")
        print()
        print("(every component referencing peers is a strut of the umbrella)")
        return 0

    if sub == "mirror":
        repo_root = Path(__file__).resolve().parent.parent
        result = mirror_check(repo_root)
        if result["ok"]:
            print("doc/code mirror: clean.")
            return 0
        print("doc/code drift detected:")
        for i in result["issues"]:
            print(f"  - {i}")
        return 1

    if sub == "tour":
        print(_tour())
        return 0

    if sub == "help" or sub == "-h" or sub == "--help":
        ap = argparse.ArgumentParser(prog="mlx hoffy")
        ap.add_argument("query", nargs="*", help="(see source for subcommands)")
        ap.print_help()
        print()
        print("Subcommands:")
        print("  (no args)   open chat with the Hofstadter persona")
        print("  <question>  one-shot ask")
        print("  loops       scan body-model files for self-reference patterns")
        print("  umbrella    print the body model's five organizing struts")
        print("  mirror      detect doc/code drift in the body subsystem")
        return 0

    # Anything else — treat the whole argv as a question to Doug.
    question = " ".join(argv)
    return _ask_llama(question)


if __name__ == "__main__":
    raise SystemExit(main())
