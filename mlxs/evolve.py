"""evolve — Darwinian evolution at the codebase level.

The fleet evolves configurations (10×10×10 spawn variants).
The genome evolves operational knowledge (recipes, contexts, mind logs).
This module evolves the *code* — small mutant copies of mlxs itself, each
in its own git worktree, mutated by Llama, scored by tests, selected by
fitness.

Lifecycle:

  mlx evolve init [--n N]        Create N variants (git worktrees of HEAD)
  mlx evolve mutate [--prompt P] Apply a Llama-driven mutation to each variant
  mlx evolve fitness             Run pytest in each variant; record score
  mlx evolve select [--keep K]   Prune to top K by fitness; rest get archived
  mlx evolve generation          One full cycle: mutate → fitness → select
  mlx evolve list                Show population + scores + lineage
  mlx evolve clean               Remove all variant worktrees + branches

Each variant is a (id, branch, worktree, parent, generation, fitness)
tuple persisted to ~/.mlx/evolve/lineage.jsonl. Worktrees live at
~/.mlx/evolve/<id>/. Branches are mlx-evolve/<id>. Nothing touches main.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path


EVOLVE_ROOT = Path.home() / ".mlx" / "evolve"
LINEAGE_PATH = EVOLVE_ROOT / "lineage.jsonl"
ARCHIVE_DIR = EVOLVE_ROOT / "_archive"


# ─── Variant ──────────────────────────────────────────────────────────────

@dataclass
class Variant:
    id: str
    branch: str
    worktree: str
    parent: str | None
    generation: int
    created_at: float
    fitness: float | None = None
    test_pass: bool | None = None
    last_run: float | None = None
    last_mutation: str | None = None
    archived: bool = False


# ─── Repo helpers ─────────────────────────────────────────────────────────

def _mlxs_repo() -> Path:
    """Find the mlxs editable-install repo root — the dir containing the package."""
    return Path(__file__).resolve().parent.parent


def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args],
                          cwd=str(cwd) if cwd else None,
                          capture_output=True, text=True)


def _current_branch(repo: Path) -> str:
    r = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=repo)
    return r.stdout.strip() or "HEAD"


# ─── Lineage persistence ──────────────────────────────────────────────────

def _read_lineage() -> list[Variant]:
    if not LINEAGE_PATH.exists():
        return []
    out: list[Variant] = []
    try:
        with LINEAGE_PATH.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    out.append(Variant(**d))
                except (json.JSONDecodeError, TypeError):
                    continue
    except OSError:
        pass
    return out


def _write_lineage(variants: list[Variant]) -> None:
    EVOLVE_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        with LINEAGE_PATH.open("w") as f:
            for v in variants:
                f.write(json.dumps(asdict(v)) + "\n")
    except OSError:
        pass


# ─── Population ───────────────────────────────────────────────────────────

def init_population(n: int = 5) -> list[Variant]:
    """Create N variants from the current HEAD as git worktrees."""
    EVOLVE_ROOT.mkdir(parents=True, exist_ok=True)
    repo = _mlxs_repo()
    parent_branch = _current_branch(repo)
    base = int(time.time())

    pop = _read_lineage()
    new: list[Variant] = []
    for i in range(n):
        vid = f"v{base}_{i:02d}"
        branch = f"mlx-evolve/{vid}"
        worktree = EVOLVE_ROOT / vid
        if worktree.exists():
            print(f"  skip {vid} (worktree already exists)", file=sys.stderr)
            continue
        r = _git("worktree", "add", str(worktree), "-b", branch,
                 parent_branch, cwd=repo)
        if r.returncode != 0:
            print(f"  variant {vid} init failed: {r.stderr.strip()[:200]}",
                  file=sys.stderr)
            continue
        v = Variant(
            id=vid, branch=branch, worktree=str(worktree),
            parent=parent_branch, generation=0, created_at=time.time(),
        )
        new.append(v)
        pop.append(v)
        print(f"  + {vid}  branch={branch}  path={worktree}")
    _write_lineage(pop)
    return new


def list_variants(*, include_archived: bool = False) -> list[Variant]:
    pop = _read_lineage()
    if not include_archived:
        pop = [v for v in pop if not v.archived]
    return pop


# ─── Mutation ─────────────────────────────────────────────────────────────

# Default mutation prompts — small, safe directions that improve code quality
# without semantic changes. Picked round-robin per variant so the population
# explores the local fitness landscape from different angles.
_DEFAULT_MUTATIONS = [
    "Read three Python files in mlxs/. Find one place where a comment "
    "explains the WHAT instead of the WHY, and rewrite it (or delete it). "
    "Run <test/> after.",
    "Read mlxs/cli.py near the top and find one redundant import or one "
    "import that isn't used. Remove it. Run <test/>.",
    "Read mlxs/heal/mend.py. Find one log message that doesn't carry useful "
    "context, and either delete it or enrich it. Run <test/>.",
    "Read mlxs/cell.py. If a docstring duplicates the function's signature "
    "or body trivially, tighten it. Run <test/>.",
    "Find any TODO comment in mlxs/. If it's stale (>30 days from git "
    "blame, or refers to a now-implemented feature), remove it. Run <test/>.",
]


def mutate(variant: Variant, *, prompt: str | None = None,
            server: str = "http://127.0.0.1:8081",
            model: str = "default",
            max_steps: int = 8) -> tuple[bool, str]:
    """Run `mlx train code` against the variant's worktree."""
    if prompt is None:
        idx = hash(variant.id) % len(_DEFAULT_MUTATIONS)
        prompt = _DEFAULT_MUTATIONS[idx]

    cmd = [
        sys.executable, "-m", "mlxs", "train", "code",
        "--prompt", prompt,
        "--workspace", variant.worktree,
        "--max-steps", str(max_steps),
        "--server", server,
        "--model", model,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False, "train code timed out (15 min)"
    out = (r.stdout or "") + (r.stderr or "")
    success = r.returncode == 0
    variant.last_mutation = prompt[:200]
    return success, out[-1500:]


# ─── Fitness ──────────────────────────────────────────────────────────────

def measure_fitness(variant: Variant, *, test_command: list[str] | None = None,
                    timeout_s: int = 300) -> float:
    """Run pytest (or a custom command) in the variant's worktree.

    Returns a fitness score in [0.0, 1.0]. 0.0 = total failure, 1.0 = all
    tests pass. Future versions could add benchmark deltas to push scores
    above 1.0.
    """
    cmd = test_command or [sys.executable, "-m", "pytest", "-x", "--no-header",
                            "-q", "mlxs/", "--tb=no"]
    try:
        r = subprocess.run(cmd, cwd=variant.worktree,
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        variant.test_pass = False
        variant.fitness = 0.0
        variant.last_run = time.time()
        return 0.0
    variant.test_pass = (r.returncode == 0)
    variant.fitness = 1.0 if variant.test_pass else 0.0
    variant.last_run = time.time()
    return variant.fitness


# ─── Selection ────────────────────────────────────────────────────────────

def archive_variant(v: Variant) -> None:
    """Move worktree to archive (preserves the work but cleans the active set)."""
    repo = _mlxs_repo()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(v.worktree)
    if src.exists():
        # `git worktree remove --force` cleans the worktree registration
        _git("worktree", "remove", "--force", str(src), cwd=repo)
    v.archived = True


def select(*, keep: int = 3) -> tuple[list[Variant], list[Variant]]:
    """Keep top `keep` variants by fitness; archive the rest."""
    pop = list_variants()
    scored = sorted(pop, key=lambda v: (v.fitness or 0.0, -v.generation),
                     reverse=True)
    survivors = scored[:keep]
    losers = scored[keep:]
    for l in losers:
        archive_variant(l)
    full_pop = _read_lineage()
    by_id = {v.id: v for v in full_pop}
    for v in survivors + losers:
        by_id[v.id] = v
    _write_lineage(list(by_id.values()))
    return survivors, losers


# ─── Generation ───────────────────────────────────────────────────────────

def generation(*, server: str = "http://127.0.0.1:8081",
                model: str = "default",
                keep: int = 3) -> dict:
    """One full evolutionary cycle over the current population."""
    pop = list_variants()
    out: dict = {"mutated": [], "fitness": [], "kept": [], "pruned": []}
    if not pop:
        return out

    for v in pop:
        ok, _summary = mutate(v, server=server, model=model)
        out["mutated"].append({"id": v.id, "ok": ok})

    full = _read_lineage()
    by_id = {x.id: x for x in full}
    for v in pop:
        by_id[v.id] = v
    _write_lineage(list(by_id.values()))

    for v in pop:
        f = measure_fitness(v)
        out["fitness"].append({"id": v.id, "fitness": f})
        v.generation += 1

    for v in pop:
        by_id[v.id] = v
    _write_lineage(list(by_id.values()))

    survivors, losers = select(keep=keep)
    out["kept"] = [v.id for v in survivors]
    out["pruned"] = [v.id for v in losers]
    return out


# ─── Cleanup ──────────────────────────────────────────────────────────────

def clean(*, archived_only: bool = False) -> int:
    """Remove all variant worktrees + branches. Returns count removed."""
    repo = _mlxs_repo()
    pop = _read_lineage()
    n = 0
    for v in pop:
        if archived_only and not v.archived:
            continue
        wt = Path(v.worktree)
        if wt.exists():
            _git("worktree", "remove", "--force", str(wt), cwd=repo)
        _git("branch", "-D", v.branch, cwd=repo)
        n += 1
    if not archived_only:
        try:
            LINEAGE_PATH.unlink()
        except FileNotFoundError:
            pass
    return n


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx evolve",
                                  description="Darwinian evolution of the "
                                              "mlxs codebase. Variants in "
                                              "git worktrees, mutated by "
                                              "Llama, scored by tests.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create N variants from current HEAD")
    p_init.add_argument("--n", type=int, default=5)

    p_mutate = sub.add_parser("mutate", help="Apply a Llama-driven mutation to each variant")
    p_mutate.add_argument("--prompt", default=None,
                           help="Custom mutation prompt (default: rotated builtins)")
    p_mutate.add_argument("--server", default="http://127.0.0.1:8081")
    p_mutate.add_argument("--model", default="default")

    p_fit = sub.add_parser("fitness", help="Run tests; record per-variant fitness")
    p_fit.add_argument("--timeout", type=int, default=300)

    p_sel = sub.add_parser("select", help="Keep top K, archive the rest")
    p_sel.add_argument("--keep", type=int, default=3)

    p_gen = sub.add_parser("generation",
                            help="One full cycle: mutate → fitness → select")
    p_gen.add_argument("--keep", type=int, default=3)
    p_gen.add_argument("--server", default="http://127.0.0.1:8081")
    p_gen.add_argument("--model", default="default")

    sub.add_parser("list", help="Show population")

    p_clean = sub.add_parser("clean", help="Remove all (or archived) variants")
    p_clean.add_argument("--archived-only", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "init":
        new = init_population(args.n)
        print(f"  created {len(new)} variants")
        return 0 if new else 1

    if args.cmd == "mutate":
        pop = list_variants()
        if not pop:
            print("  (no population — `mlx evolve init` first)", file=sys.stderr)
            return 1
        for v in pop:
            print(f"  mutating {v.id}…")
            ok, summary = mutate(v, prompt=args.prompt,
                                  server=args.server, model=args.model)
            tag = "✓" if ok else "✗"
            print(f"    {tag} {summary[:200]}")
        full = _read_lineage()
        by_id = {x.id: x for x in full}
        for v in pop:
            by_id[v.id] = v
        _write_lineage(list(by_id.values()))
        return 0

    if args.cmd == "fitness":
        pop = list_variants()
        if not pop:
            print("  (no population)", file=sys.stderr)
            return 1
        for v in pop:
            f = measure_fitness(v, timeout_s=args.timeout)
            print(f"  {v.id}  fitness={f:.2f}  test_pass={v.test_pass}")
        full = _read_lineage()
        by_id = {x.id: x for x in full}
        for v in pop:
            by_id[v.id] = v
        _write_lineage(list(by_id.values()))
        return 0

    if args.cmd == "select":
        survivors, losers = select(keep=args.keep)
        print(f"  kept {len(survivors)}: {[v.id for v in survivors]}")
        print(f"  pruned {len(losers)}: {[v.id for v in losers]}")
        return 0

    if args.cmd == "generation":
        out = generation(server=args.server, model=args.model, keep=args.keep)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "list":
        pop = list_variants(include_archived=True)
        if not pop:
            print("  (no variants — `mlx evolve init` first)")
            return 0
        for v in pop:
            tag = "[archived]" if v.archived else ""
            fit = f"{v.fitness:.2f}" if v.fitness is not None else "-"
            print(f"  {v.id:<22}  gen={v.generation}  fit={fit}  "
                  f"branch={v.branch}  {tag}")
        return 0

    if args.cmd == "clean":
        n = clean(archived_only=args.archived_only)
        print(f"  removed {n} variants")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
